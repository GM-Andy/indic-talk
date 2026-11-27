"""Per-window StableSyncNet embeddings for every clip x version (prereg research/backlog/PREREG_EMBED.md).

Run by 25_embed.sbatch (judge code extracted from 08_judges.sbatch into JUDGE_LIB, so the
crop, resize, lower-half and mel steps are identical to judges.csv). For a clip with T frames:
  v[i] = visual embedding of frames i..i+15          (i = 0..T-16)
  a[i] = audio embedding of the mel window aligned to frame i (same i range)
Distance at offset d for window i is 1 - v[i].a[i+d], so the 08_judges confidence and any
other score (other pooling, window subsets, cross-clip pairs) can be rebuilt on CPU.
Output: EMB_OUT/<uid>__<version>.npz (float16 v, a; int T), resumable (existing files skipped).
Env: VERSIONS (default r076,r100,r132), SAMPLE, SHARD i/k, LIMIT per language.
"""
import os
from pathlib import Path

exec(open(os.environ["JUDGE_LIB"]).read())

import numpy as np, pandas as pd

OUT = Path(os.environ["EMB_OUT"]); OUT.mkdir(parents=True, exist_ok=True)
VERS = [v for v in os.environ.get("VERSIONS", "r076,r100,r132").split(",") if v]
LIMIT = int(os.environ.get("LIMIT", "0"))
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
s = (s if LIMIT <= 0 else s.groupby("group").head(LIMIT)).iloc[si::sk]


@torch.no_grad()
def dump(video, wav):
    import cv2
    frames = read_frames(video)
    rsz = [cv2.resize(fr, (RES, RES)) for fr in frames]
    pix = torch.from_numpy(np.stack(rsz)).permute(0, 3, 1, 2).float() / 127.5 - 1
    pix = pix[:, :, pix.shape[2] // 2:, :]
    T = pix.shape[0]
    idx = list(range(0, T - NF + 1))
    ve = torch.cat([emb(ssn.visual_encoder, torch.stack(
        [rearrange(pix[i:i + NF], "f c h w -> (f c) h w") for i in idx[c:c + 32]]).half().to(DEV))
        for c in range(0, len(idx), 32)])
    _, x = wavfile.read(wav)
    mel = melspectrogram(x.astype(np.float32) / 32768)
    Tm = mel.shape[1]
    if Tm < MELW:
        mel = np.pad(mel, ((0, 0), (0, MELW - Tm))); Tm = MELW
    starts = [max(0, min(int(MEL * i / FPS), Tm - MELW)) for i in idx]
    aw = np.stack([mel[:, q:q + MELW] for q in starts])
    ae = torch.cat([emb(ssn.audio_encoder, torch.from_numpy(aw[c:c + 64]).unsqueeze(1).half().to(DEV))
                    for c in range(0, len(aw), 64)])
    return ve.cpu().numpy().astype(np.float16), ae.cpu().numpy().astype(np.float16), T


n_ok = n_skip = n_fail = 0
for r in s.itertuples():
    for v in VERS:
        f = OUT / f"{r.uid}__{v}.npz"
        video, wav = VER / r.uid / f"{v}.mp4", VER / r.uid / f"{v}.wav"
        if f.exists() or not (video.exists() and wav.exists()):
            n_skip += 1
            continue
        try:
            ve, ae, T = dump(video, wav)
            np.savez_compressed(f.with_suffix(".tmp.npz"), v=ve, a=ae, T=T)
            os.replace(f.with_suffix(".tmp.npz"), f)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            print("failed:", r.uid, v, type(e).__name__, str(e)[:120], flush=True)
            torch.cuda.empty_cache()
print(f"stable_syncnet dumps: new {n_ok}, skipped {n_skip}, failed {n_fail}; files {len(list(OUT.glob('*.npz')))}", flush=True)
