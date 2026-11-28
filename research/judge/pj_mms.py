"""Frozen multilingual audio features for the predictive judge.

MMS forced-alignment model (torchaudio.pipelines.MMS_FA: wav2vec2, 24 layers, 1024 dims, trained on
1,100+ languages; weights already cached on the HPC by hpcq/login/torch_models.sh). For each wav:
layer LAYER hidden states (50 Hz) averaged in pairs to 25 Hz, so index t covers video frame t
(40 ms), plus CTC log-probs (28 romanised characters, same pooling).
Output: OUT/<key>.npz with m [T,1024] float16, e [T,28] float16, T.

Inputs (one of):
  --versions_dir DIR --manifest CSV(uid) --versions r100,swap   -> DIR/<uid>/<v>.wav, key uid__v
  --clips_dir DIR [--prefix mt_en_,mt_ja_]                       -> audio track of DIR/*.mp4, key = stem
Resumable (existing npz skipped). --shard i --nshards n.
"""
import argparse, os, subprocess, sys, tempfile, time

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile

SR, HOP = 16000, 640


def read_wav(path):
    sr, x = wavfile.read(path)
    if x.ndim > 1:
        x = x.mean(1)
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 or np.abs(x).max() > 2 else 1.0)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x


def mp4_audio(path, tmp):
    w = os.path.join(tmp, "a.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", path, "-vn", "-ac", "1",
                    "-ar", str(SR), "-acodec", "pcm_s16le", w], check=True, timeout=120)
    return read_wav(w)


@torch.no_grad()
def feats(model, x, layer, dev):
    T = len(x) // HOP
    w = torch.from_numpy(x[: T * HOP]).to(dev)[None]
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
        hs, _ = model.extract_features(w, num_layers=layer)
        em, _ = model(w)
    h = hs[-1][0].float(); e = em[0].float()
    def pool(z):
        n = min(z.shape[0] // 2, T)
        z = z[: 2 * n].reshape(n, 2, -1).mean(1)
        if n < T:
            z = torch.cat([z, z[-1:].expand(T - n, -1)])
        return z
    return pool(h).cpu().numpy().astype(np.float16), pool(e).cpu().numpy().astype(np.float16), T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--versions_dir", default=""); ap.add_argument("--manifest", default="")
    ap.add_argument("--versions", default="r100,swap")
    ap.add_argument("--clips_dir", default=""); ap.add_argument("--prefix", default="")
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    if a.versions_dir:
        import pandas as pd
        uids = pd.read_csv(a.manifest, dtype=str).uid.drop_duplicates().tolist()
        for u in uids:
            for v in a.versions.split(","):
                jobs.append((f"{u}__{v}", os.path.join(a.versions_dir, u, f"{v}.wav"), "wav"))
    else:
        pre = tuple(p for p in a.prefix.split(",") if p)
        for f in sorted(os.listdir(a.clips_dir)):
            if f.endswith(".mp4") and (not pre or f.startswith(pre)):
                jobs.append((f[:-4], os.path.join(a.clips_dir, f), "mp4"))
    jobs = jobs[a.shard::a.nshards]
    if a.limit:
        jobs = jobs[: a.limit]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchaudio.pipelines.MMS_FA.get_model(with_star=False).to(dev).eval()
    tmp = tempfile.mkdtemp(prefix="pjmms_")
    ok = skip = fail = 0; t0 = time.time()
    for k, src, kind in jobs:
        f = os.path.join(a.out, f"{k}.npz")
        if os.path.exists(f) or not os.path.exists(src):
            skip += 1; continue
        try:
            x = read_wav(src) if kind == "wav" else mp4_audio(src, tmp)
            if len(x) < 4 * HOP:
                raise RuntimeError(f"audio too short ({len(x)} samples)")
            m, e, T = feats(model, x, a.layer, dev)
            np.savez_compressed(f[:-4] + ".tmp.npz", m=m, e=e, T=T)
            os.replace(f[:-4] + ".tmp.npz", f); ok += 1
        except Exception as ex:                                  # noqa: BLE001
            fail += 1; print("failed:", k, type(ex).__name__, str(ex)[:150], flush=True)
            if dev == "cuda":
                torch.cuda.empty_cache()
        if (ok + fail) % 200 == 0 and ok + fail:
            print(f"mms {ok + fail}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"mms done: new {ok}, skipped {skip}, failed {fail}, files {len(os.listdir(a.out))}", flush=True)
    sys.exit(0 if fail <= max(5, 0.05 * len(jobs)) else 1)


if __name__ == "__main__":
    main()
