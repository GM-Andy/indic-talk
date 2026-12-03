"""Extract English-only speech encoder features aligned to the cached MMS features.

The encoder-controlled comparison swaps MMS-300M (pretrained on 1,400+ languages, CTC fine-tuned on
1,130) for speech encoders of the same size trained on English only:
  w2v2en   wav2vec 2.0 Large, pretrained on Libri-Light 60k h, CTC fine-tuned on LibriSpeech 960 h
           (torchaudio WAV2VEC2_ASR_LARGE_LV60K_960H). Same architecture as MMS-300M.
  hubert_en  HuBERT Large, same data (torchaudio HUBERT_ASR_LARGE).
Both are read at layer 15 of 24, the depth ArticSync reads MMS at, and pooled 50 Hz -> 25 Hz the same way.

Each clip keeps the frame count T of its cached MMS features, so every feature set covers the same frames.
For the first clips of each set the script recomputes MMS from the same audio and logs the per-frame cosine
with the cached MMS features: a value near 1 confirms the audio decoding and alignment match the cache.

Outputs: articsync_v3/feats_speech/<enc>/<set>/<uid>.npz (training, key sp) and <uid>__aud.npz (evaluation,
keys sp_<shift>).
"""

import argparse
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

from articsync.data import assert_no_split_b2, assert_split_a_only
from articsync.features import HOP, SHIFTS, MMSWrapper, atomic_save_npz, read_wav_float32, shift_audio_f32

BUNDLES = {"w2v2en": "WAV2VEC2_ASR_LARGE_LV60K_960H", "hubert_en": "HUBERT_ASR_LARGE"}
N_CHECK = 20


class TorchaudioSpeech:
    """Frozen torchaudio wav2vec2-family encoder, layer L, 50 Hz -> 25 Hz by pairwise mean (as MMSWrapper)."""

    def __init__(self, bundle: str, dev: str, layer: int = 15):
        import torchaudio

        self.dev, self.layer = dev, layer
        self.model = getattr(torchaudio.pipelines, bundle).get_model().to(dev).eval()

    @torch.no_grad()
    def __call__(self, wav: np.ndarray, T: int) -> np.ndarray:
        need = min(len(wav), T * HOP)
        w = torch.from_numpy(np.ascontiguousarray(wav[:need])).to(self.dev)[None]
        with torch.autocast("cuda", dtype=torch.float16, enabled=(self.dev == "cuda")):
            hs, _ = self.model.extract_features(w, num_layers=self.layer)
        h = hs[-1][0].float()
        n = min(h.shape[0] // 2, T)
        z = h[: 2 * n].reshape(n, 2, -1).mean(1)
        if n < T:
            z = torch.cat([z, z[-1:].expand(T - n, -1)], dim=0)
        return z.cpu().numpy().astype(np.float16)


def frame_cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float32), b.astype(np.float32)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return float(np.mean((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-6)))


def sets(wdir: Path) -> dict:
    """name -> (manifest, cached-MMS dir, kind). kind 'train' has one unshifted array per clip."""
    a3 = wdir / "articsync_v3"
    return {
        "vb2_train_a": (a3 / "manifests/train_split_a.csv", a3 / "feats/vb2_train_a", "train"),
        "mt": (a3 / "manifests/train_split_a.csv", wdir / "factorsync/articsync_feats/mt", "train"),
        "talkvid": (wdir / "factorsync/manifests/eval_talkvid.csv", wdir / "factorsync/articsync_feats/talkvid", "eval"),
        "vb2_dev": (wdir / "factorsync/manifests/eval_vb2_dev.csv", wdir / "factorsync/articsync_feats/vb2_dev", "eval"),
        "vb2_b1": (a3 / "manifests/test_vb2_split_b1.csv", a3 / "feats/vb2_b1", "eval"),
        "zeroshot_6lang": (a3 / "manifests/test_zeroshot_6lang.csv", a3 / "feats/zeroshot_6lang", "eval"),
        "bilingual_b1": (a3 / "manifests/test_bilingual_b1.csv", a3 / "feats/bilingual_b1", "eval"),
        "bilingual_a": (a3 / "manifests/test_bilingual_a.csv", a3 / "feats/bilingual_a", "eval"),
        "lrs3_test": (a3 / "manifests/test_lrs3.csv", a3 / "feats/lrs3_test", "eval"),
        "lrs3_sf": (a3 / "manifests/test_lrs3sf.csv", a3 / "feats/lrs3_sf", "eval"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--sets", default="vb2_train_a,mt,talkvid,vb2_dev,vb2_b1,zeroshot_6lang")
    ap.add_argument("--encs", default="w2v2en,hubert_en")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0, help="clips per set (smoke test)")
    ap.add_argument("--io_threads", type=int, default=6)
    args = ap.parse_args()

    wdir = Path(args.work)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    encs = {e: TorchaudioSpeech(BUNDLES[e], dev) for e in args.encs.split(",") if e}
    mms = MMSWrapper(dev)
    si, sk = (int(x) for x in args.shard.split("/"))
    root = wdir / "articsync_v3/feats_speech"

    for name in args.sets.split(","):
        man_p, mms_dir, kind = sets(wdir)[name]
        df = pd.read_csv(man_p, dtype=str)
        if kind == "train":
            assert_split_a_only(df["speaker_id"].unique(), name)
            df = df[df["cache_dir"] == name]
        elif name in ("vb2_dev", "vb2_b1", "bilingual_b1", "bilingual_a"):
            assert_no_split_b2(df["speaker_id"].unique(), name)
        df = df.iloc[si::sk].reset_index(drop=True)
        if args.limit:
            df = df.head(args.limit)

        todo = []
        for r in df.itertuples():
            src = mms_dir / (f"{r.uid}.npz" if kind == "train" else f"{r.uid}__aud.npz")
            outs = {e: root / e / name / src.name for e in encs}
            if src.exists() and not all(p.exists() for p in outs.values()):
                todo.append((r, src, outs))
        print(f"[{name} {si}/{sk}] {len(df)} clips, {len(todo)} to do", flush=True)

        def audio_path(r) -> Path:
            # the same audio file the cached MMS features were computed from
            if name in ("talkvid", "vb2_dev"):  # factorsync/articsync_extract.py resolve_clip_paths
                sub = {"talkvid": "bk_versions", "vb2_dev": "bk_versions_vb2dose"}[name]
                return wdir / sub / r.uid / "v_null.wav"
            if name == "mt" and isinstance(getattr(r, "wav_path", None), str):
                return Path(r.wav_path)
            return Path(r.mp4_path)

        def load(item):
            r, src, outs = item
            try:
                z = np.load(src)
                cached = z["mms"] if kind == "train" else z["mms_0"]
                return item, read_wav_float32(audio_path(r), wdir), cached, None
            except Exception as e:  # missing mp4, bad stream
                return item, None, None, f"{type(e).__name__}: {str(e)[:120]}"

        t0, done, fail, coss = time.time(), 0, 0, []
        with ThreadPoolExecutor(args.io_threads) as pool:
            for (r, src, outs), wav, cached, err in pool.map(load, todo):
                if err:
                    fail += 1
                    if fail <= 10:
                        print(f"[{name} WARN] {r.uid}: {err}", flush=True)
                    continue
                T = len(cached)
                if name in ("talkvid", "vb2_dev"):
                    wav = wav[: T * HOP]  # factorsync shifted the truncated wave; scripts/extract_features.py the full one
                if len(coss) < N_CHECK:
                    coss.append(frame_cos(mms(wav, T), cached))
                for e, enc in encs.items():
                    if outs[e].exists():
                        continue
                    if kind == "train":
                        atomic_save_npz(outs[e], sp=enc(wav, T))
                    else:
                        atomic_save_npz(outs[e], **{f"sp_{sh}": enc(shift_audio_f32(wav, sh), T) for sh in SHIFTS})
                done += 1
                if done % 200 == 0:
                    print(f"[{name} {si}/{sk}] done={done} fail={fail} ({time.time()-t0:.0f}s)", flush=True)
        if coss:
            print(f"[{name} CHECK] cached-MMS vs recomputed-MMS frame cosine: mean {np.mean(coss):.4f} "
                  f"min {np.min(coss):.4f} over {len(coss)} clips", flush=True)
        print(f"[{name} {si}/{sk}] FINISHED done={done} fail={fail} sec={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
