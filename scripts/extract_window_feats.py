"""Leak-free features for Synchformer-style heads: every window is encoded on its own (Synchformer's recipe).

Why (results/encoder_design/leak_test_5dec.md): heads trained on windows cut from whole-clip features found the
audio shift without matching lips. Shifted audio was a zero-padded waveform re-encoded by MMS (the padding is
visible to every frame through self-attention), and windows cut from whole-clip features carry where they sit
in the clip. Synchformer itself crops raw signals and encodes each crop alone. This script does the same:

  * a video window is frames [s, s+W) encoded alone (no frames outside the window reach the encoder);
  * an audio window for offset k is the raw waveform [s-k, s-k+W) frames encoded alone, always cut from the real
    signal, never padded, so the k = 0 window and every shifted window are made the same way.

Training clips (Split-A only): up to N_TR windows per clip with s in [MAX_K, T-W-MAX_K] so every offset in
-15..15 fits inside the clip; per clip 6 offsets drawn once (seeded by uid) plus 0. Clips too short are skipped.
Evaluation clips: windows at stride 25 with s in [5, T-W-5] (the evaluation shifts are 0, +-3, +-5); clips too
short for that use the full range and the few samples that fall outside are zero (counted as n_pad).

Encoders (--enc): ml = MultiVSR (768) + VTP front end (512) on lips, MMS layer 15 on audio, as ArticSync;
sf_as / sf_lrs3 = Synchformer's own frozen MotionFormer and AST from a released checkpoint (768 each).
Output articsync_v3/feats_win/<enc>/<set>/<uid>.npz:
  training: starts [n], v_clean, v_aug [n, W, dv], a_<k> [n, W, da] for k in {0} + the clip's offsets
  evaluation: starts [n], n_pad, v_<cond> [n, W, dv], a_<k> [n, W, da] for k in SHIFTS
"""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from articsync.data import assert_no_split_b2, assert_split_a_only
from articsync.features import (HOP, SHIFTS, MediaPipeBoxer, MMSWrapper, MVSRWrapper, atomic_save_npz,
                                low_evidence_pixel_aug, read_video_frames_224, read_wav_float32)

W = 50          # head window, frames (as scripts/train_sfhead.py)
MAX_K = 15      # training offsets -15..15 (MAX_LAG of articsync/sfhead.py)
N_TR = 3        # training windows per clip (RAM: about 3 MB per clip with ml features)
N_K = 6         # non-zero training offsets per clip
EVAL_K = max(abs(k) for k in SHIFTS)
STRIDE = 25


def clip_offsets(uid: str) -> list[int]:
    rng = np.random.default_rng(int(hashlib.sha256(("win" + uid).encode()).hexdigest()[:8], 16))
    cands = [k for k in range(-MAX_K, MAX_K + 1) if k != 0]
    return sorted(int(k) for k in rng.choice(cands, size=N_K, replace=False))


def train_starts(T: int) -> list[int]:
    lo, hi = MAX_K, T - W - MAX_K
    if hi < lo:
        return []
    n = min(N_TR, hi - lo + 1)
    return sorted({int(round(x)) for x in np.linspace(lo, hi, n)})


def eval_starts(T: int) -> list[int]:
    lo, hi = (EVAL_K, T - W - EVAL_K) if T - W - 2 * EVAL_K >= 0 else (0, max(0, T - W))
    if hi <= lo:
        return [lo]
    n = int(np.ceil((hi - lo) / STRIDE)) + 1
    return sorted({int(round(x)) for x in np.linspace(lo, hi, n)})


def crop_audio(wav: np.ndarray, start_frame: int) -> tuple[np.ndarray, int]:
    """Raw audio of frames [start, start+W); samples outside the signal are zero and counted."""
    a, b = start_frame * HOP, (start_frame + W) * HOP
    out = np.zeros(W * HOP, np.float32)
    lo, hi = max(a, 0), min(b, len(wav))
    if hi > lo:
        out[lo - a : hi - a] = wav[lo:hi]
    return out, (b - a) - max(0, hi - lo)


def crop_video(fr: np.ndarray, s: int) -> np.ndarray:
    w = fr[s : s + W]
    if len(w) < W:  # only clips shorter than W: repeat the last frame (as articsync/sfhead.py clip_probs)
        w = np.concatenate([w, np.repeat(w[-1:], W - len(w), 0)])
    return w


class MLEncoders:
    dim_v = 768 + 512

    def __init__(self, wdir: Path, dev: str):
        self.mvsr, self.mms = MVSRWrapper(wdir / "software", dev), MMSWrapper(dev)
        self.dev = dev

    def video(self, wins: list[np.ndarray]) -> np.ndarray:
        out = []
        for w in wins:  # one window at a time: MultiVSR's transformer sees only this window
            vtp, mem = self.mvsr(w)
            out.append(np.concatenate([mem, vtp], axis=1))  # same order as train_sfhead lip(): mvsr then vtp
        return np.stack(out).astype(np.float16)

    @torch.no_grad()
    def audio(self, crops: list[np.ndarray]) -> np.ndarray:
        x = torch.from_numpy(np.stack(crops)).to(self.dev)  # every crop has the same length: a batch is still one crop each
        res = []
        for i in range(0, len(x), 32):
            with torch.autocast("cuda", dtype=torch.float16, enabled=(self.dev == "cuda")):
                hs, _ = self.mms.model.extract_features(x[i : i + 32], num_layers=self.mms.layer)
            h = hs[-1].float()
            n = min(h.shape[1] // 2, W)
            z = h[:, : 2 * n].reshape(h.shape[0], n, 2, -1).mean(2)
            if n < W:
                z = torch.cat([z, z[:, -1:].expand(-1, W - n, -1)], dim=1)
            res.append(z.cpu().numpy().astype(np.float16))
        return np.concatenate(res)


class SFEncoders:
    dim_v = 768

    def __init__(self, wdir: Path, tag: str, dev: str):
        from extract_synchformer_feats import SynchformerEncoders
        self.e = SynchformerEncoders(wdir, tag, dev)

    def video(self, wins: list[np.ndarray]) -> np.ndarray:
        return np.stack([self.e.video(w, W) for w in wins]).astype(np.float16)

    def audio(self, crops: list[np.ndarray]) -> np.ndarray:
        return np.stack([self.e.audio(c, W) for c in crops]).astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--enc", default="ml", choices=["ml", "sf_as", "sf_lrs3"])
    ap.add_argument("--sets", default="vb2_train_a,mt,vb2_dev,talkvid,vb2_b1,zeroshot_6lang")
    ap.add_argument("--conds", default="v_null")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    Wd = Path(args.work)
    a3 = Wd / "articsync_v3"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = MLEncoders(Wd, dev) if args.enc == "ml" else SFEncoders(Wd, args.enc, dev)
    si, sk = (int(x) for x in args.shard.split("/"))
    conds = tuple(args.conds.split(","))
    sets = {
        "vb2_train_a": (a3 / "manifests/train_split_a.csv", "train"),
        "mt": (a3 / "manifests/train_split_a.csv", "train"),
        "talkvid": (Wd / "factorsync/manifests/eval_talkvid.csv", "dev"),
        "vb2_dev": (Wd / "factorsync/manifests/eval_vb2_dev.csv", "dev"),
        "vb2_b1": (a3 / "manifests/test_vb2_split_b1.csv", "test"),
        "zeroshot_6lang": (a3 / "manifests/test_zeroshot_6lang.csv", "test"),
        "bilingual_b1": (a3 / "manifests/test_bilingual_b1.csv", "test"),
    }
    mp_det = None
    # MultiTalk training tracks: real video and audio paths (factorsync/build_manifests.py build_mt_train)
    mt_paths = {}
    mt_man = Wd / "factorsync/manifests/train_mt.csv"
    if mt_man.exists():
        for r in pd.read_csv(mt_man, dtype=str).fillna("").itertuples():
            mt_paths[r.uid] = (Path(r.video_path), Path(r.wav_path) if r.wav_path else None)
    for name in args.sets.split(","):
        man, kind = sets[name]
        if not man.exists():
            print(f"[SKIP] {name}: no manifest {man}", flush=True)
            continue
        df = pd.read_csv(man, dtype=str)
        if kind == "train":
            assert_split_a_only(df["speaker_id"].unique(), name)
            df = df[df["cache_dir"] == name]
        elif "vb2" in name or "bil" in name:
            assert_no_split_b2(df["speaker_id"].unique(), name)
        df = df.iloc[si::sk].reset_index(drop=True)
        if args.limit:
            df = df.head(args.limit)
        if name == "zeroshot_6lang" and mp_det is None:
            mp_det = MediaPipeBoxer(Wd / "software")
        od = a3 / "feats_win" / args.enc / name
        t0, done, fail, short, npad = time.time(), 0, 0, 0, 0
        for r in df.itertuples():
            op = od / f"{r.uid}.npz"
            if op.exists():
                continue
            try:
                if kind == "train":
                    mp4, wav_p = Path(r.mp4_path), None
                    if name == "mt":  # face tracks: the manifest's mp4_path (clips/<uid>.mp4) does not exist
                        mp4, wav_p = mt_paths[r.uid]
                    fr = read_video_frames_224(mp4, max_t=10_000, face_crop_if_wide=False)
                    wav = read_wav_float32(wav_p or mp4, Wd)
                    T = min(len(fr), len(wav) // HOP)
                    st = train_starts(T)
                    if not st:
                        short += 1
                        continue
                    rng = np.random.default_rng(int(hashlib.sha256(r.uid.encode()).hexdigest()[:8], 16))
                    fr_aug = low_evidence_pixel_aug(fr[:T], rng)
                    ks = [0] + clip_offsets(r.uid)
                    crops = [crop_audio(wav, s - k)[0] for k in ks for s in st]  # always inside the signal here
                    A = enc.audio(crops).reshape(len(ks), len(st), W, -1)
                    atomic_save_npz(op, starts=np.array(st), v_clean=enc.video([crop_video(fr, s) for s in st]),
                                    v_aug=enc.video([crop_video(fr_aug, s) for s in st]),
                                    **{f"a_{k}": A[i] for i, k in enumerate(ks)})
                else:
                    if kind == "dev":  # pre-rendered condition videos (factorsync/articsync_extract.py resolve_clip_paths)
                        d = (Wd / ("bk_versions" if name == "talkvid" else "bk_versions_vb2dose") / r.uid)
                        vid_p = {c: (d if name != "talkvid" or c in ("v_null", "v_crf40") else Wd / "bk_versions_dose" / r.uid) / f"{c}.mp4"
                                 for c in conds}
                        wav = read_wav_float32(d / "v_null.wav", Wd)
                        frs = {c: read_video_frames_224(p, max_t=10_000, face_crop_if_wide=False) for c, p in vid_p.items()}
                    else:
                        from articsync.features import apply_eval_dose
                        wav = read_wav_float32(Path(r.mp4_path), Wd)
                        fr0 = read_video_frames_224(Path(r.mp4_path), max_t=10_000, face_crop_if_wide=(name == "zeroshot_6lang"),
                                                    mp_detector=mp_det)
                        frs = {c: apply_eval_dose(fr0, c, Wd) for c in conds}
                    T = min(min(len(f) for f in frs.values()), len(wav) // HOP)
                    st = eval_starts(T)
                    cr = [crop_audio(wav, s - k) for k in SHIFTS for s in st]
                    n_pad = sum(p for _, p in cr)
                    npad += n_pad > 0
                    A = enc.audio([c for c, _ in cr]).reshape(len(SHIFTS), len(st), W, -1)
                    atomic_save_npz(op, starts=np.array(st), n_pad=np.array(n_pad), T=np.array(T),
                                    **{f"v_{c}": enc.video([crop_video(f[:T], s) for s in st]) for c, f in frs.items()},
                                    **{f"a_{k}": A[i] for i, k in enumerate(SHIFTS)})
                done += 1
                if done % 100 == 0:
                    print(f"[{args.enc} {name} {si}/{sk}] done={done} fail={fail} ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                fail += 1
                if fail <= 10:  # not "warn": the part script drops lines containing it
                    print(f"[{name} FAIL] {r.uid}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        print(f"[{args.enc} {name} {si}/{sk}] FINISHED done={done} fail={fail} too_short={short} clips_with_padding={npad} "
              f"sec={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
