"""MMS features of shifted training audio, encoded after the shift (as evaluation candidates are made).

Slicing one feature sequence at two offsets leaves contextual-encoder cues of absolute position in both
windows, so a head trained that way can match positions instead of articulation (scripts/debug_sfhead.py:
a Synchformer-style head trained on slices finds 5-frame shifts on slices but not on re-encoded shifted
audio). Synchformer itself shifts the raw signals before its encoders. This script does the same for the
training clips: for each clip, 8 offsets drawn once from -15..-1, 1..15 (seeded by the clip id), the
waveform shifted by shift_audio_f32 and encoded by MMS layer 15, keeping the clip's frame count T.

The unshifted audio is encoded in the same batch and saved as mms_0. Training must take every audio window,
shifted or not, from this one encoding pass: the cached training features come from a separate pass, and a
head trained with k = 0 from the cache and k != 0 from here can tell the classes apart by encoding pass alone.

Output: articsync_v3/feats_shift/mms/<cache_dir>/<uid>.npz with keys mms_0 and mms_<k>.
"""

import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_split_a_only
from articsync.features import HOP, MMSWrapper, atomic_save_npz, read_wav_float32, shift_audio_f32

N_SHIFTS = 8


def clip_shifts(uid: str) -> list[int]:
    rng = np.random.default_rng(int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16))
    cands = [k for k in range(-15, 16) if k != 0]
    return sorted(int(k) for k in rng.choice(cands, size=N_SHIFTS, replace=False))


@torch.no_grad()
def encode_batch(mms: MMSWrapper, wavs: list[np.ndarray], T: int) -> np.ndarray:
    need = min(min(len(w) for w in wavs), T * HOP)
    w = torch.from_numpy(np.stack([x[:need] for x in wavs])).to(mms.dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=(mms.dev == "cuda")):
        hs, _ = mms.model.extract_features(w, num_layers=mms.layer)
    h = hs[-1].float()
    n = min(h.shape[1] // 2, T)
    z = h[:, : 2 * n].reshape(h.shape[0], n, 2, -1).mean(2)
    if n < T:
        z = torch.cat([z, z[:, -1:].expand(-1, T - n, -1)], dim=1)
    return z.cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    wdir = Path(args.work)
    a3 = wdir / "articsync_v3"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mms = MMSWrapper(dev)
    df = pd.read_csv(a3 / "manifests/train_split_a.csv", dtype=str)
    assert_split_a_only(df["speaker_id"].unique(), "train_split_a")
    si, sk = (int(x) for x in args.shard.split("/"))
    df = df.iloc[si::sk].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)

    def cache(r):
        return (wdir / "factorsync/articsync_feats/mt") if r.cache_dir == "mt" else (a3 / "feats" / r.cache_dir)

    # MultiTalk clips: the cached features were computed from the wav in factorsync/manifests/train_mt.csv
    mt_wav = pd.read_csv(wdir / "factorsync/manifests/train_mt.csv", dtype=str).set_index("uid")["wav_path"].to_dict()

    def audio_path(r):
        if r.cache_dir == "mt":
            return Path(mt_wav[r.uid])
        return Path(r.mp4_path)

    def done_already(r):
        p = a3 / "feats_shift/mms" / r.cache_dir / f"{r.uid}.npz"
        if not p.exists():
            return False
        try:
            return "mms_0" in np.load(p).files
        except Exception:
            return False

    todo = [r for r in df.itertuples() if (cache(r) / f"{r.uid}.npz").exists() and not done_already(r)]
    print(f"[shard {si}/{sk}] {len(df)} clips, {len(todo)} to do", flush=True)

    def load(r):
        try:
            return r, read_wav_float32(audio_path(r), wdir), np.load(cache(r) / f"{r.uid}.npz")["mms"], None
        except Exception as e:
            return r, None, None, f"{type(e).__name__}: {str(e)[:120]}"

    t0, done, fail, coss = time.time(), 0, 0, []
    with ThreadPoolExecutor(6) as pool:
        for r, wav, cached, err in pool.map(load, todo):
            if err:
                fail += 1
                if fail <= 10:
                    print(f"[WARN] {r.uid}: {err}", flush=True)
                continue
            T = len(cached)
            ks = clip_shifts(r.uid)
            z = encode_batch(mms, [wav] + [shift_audio_f32(wav, k) for k in ks], T)
            if len(coss) < 40 and (r.cache_dir == "mt" or len(coss) < 20):  # the unshifted encoding must match the cached training features
                a, b = z[0].astype(np.float32), cached.astype(np.float32)
                coss.append(float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6))))
            atomic_save_npz(a3 / "feats_shift/mms" / r.cache_dir / f"{r.uid}.npz", mms_0=z[0], **{f"mms_{k}": z[i + 1] for i, k in enumerate(ks)})
            done += 1
            if done % 250 == 0:
                print(f"[shard {si}/{sk}] done={done} fail={fail} ({time.time()-t0:.0f}s)", flush=True)
    if coss:
        print(f"[CHECK] cached vs recomputed unshifted MMS cosine: mean {np.mean(coss):.4f} min {np.min(coss):.4f}", flush=True)
    print(f"[shard {si}/{sk}] FINISHED done={done} fail={fail} sec={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
