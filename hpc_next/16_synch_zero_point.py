"""Is Synchformer's +0.2 s zero-point error our preprocessing, or the model?

Scores the LRS3 clip that ships with the Synchformer repo through the official example.py path
(A: video and AAC audio from the mp4, read by the repo's get_video_and_audio) and through our 08
input path (C: same frames, audio from a separately extracted 16 kHz PCM wav), at the true offset 0
for several crop starts. Also checks that synch_window.window_logits(S=14) equals the official
forward pass, and reports the zero point at every window length.

Usage: python 16_synch_zero_point.py SY_DIR OUT_MD [--device cpu] [--clip PATH]
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synch_window as SW  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sy_dir")
ap.add_argument("out_md")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--clip", default="data/lrs3/h264_uncropped_25fps_256side_16000hz_aac/pretrain/C8zY0oAdQrs/00018.mp4")
ap.add_argument("--starts", default="0,1,2,3,4")
a = ap.parse_args()
clip = a.clip if os.path.isabs(a.clip) else os.path.join(a.sy_dir, a.clip)
model, tf, grid, cfg = SW.load(a.sy_dir, device=a.device)
half = bool(cfg.training.use_half_precision)
sys.path.insert(0, a.sy_dir)
from dataset.dataset_utils import get_video_and_audio  # noqa: E402
from scipy.io import wavfile  # noqa: E402

rgb, aud, meta = get_video_and_audio(clip, get_meta=True)
wav = os.path.join(tempfile.mkdtemp(), "a.wav")
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", clip, "-ac", "1", "-ar", "16000",
                "-acodec", "pcm_s16le", wav], check=True)
sr, x = wavfile.read(wav)
aud_wav = torch.from_numpy(x.astype(np.float32) / 32768.0)
n = min(len(aud), len(aud_wav))
lag = int(np.argmax(np.correlate(aud[:n].numpy()[:48000], aud_wav[:n].numpy()[:48000 + 4000][:48000],
                                 mode="full"))) - 47999
sources = {"A official (mp4 AAC audio)": aud, "C ours (PCM wav)": aud_wav}
zero = int(np.argmin(np.abs(grid)))
lines = [f"# Synchformer zero point on the shipped LRS3 clip\n",
         f"Clip: `{a.clip}` ({rgb.shape[0]} frames). Device: {a.device}. True offset 0 in every row.",
         f"Lag between the two audio reads (samples, + means the AAC read is later): {lag}.\n",
         "| source | crop start (s) | window (s) | p(0) | p(+0.2) | p(-0.2) | predicted (s) |",
         "|---|---|---|---|---|---|---|"]
checked = False
for name, au in sources.items():
    for vs in [float(s) for s in a.starts.split(",")]:
        item = dict(video=rgb, audio=au, meta=meta, path="x", split="test",
                    targets={"v_start_i_sec": vs, "offset_sec": 0.0})
        b = torch.utils.data.default_collate([tf(item)])
        v, au_f = SW.features(model, b, a.device, half)
        if not checked:   # S=14 must reproduce the official forward pass
            with torch.no_grad(), torch.autocast("cuda", enabled=half and a.device != "cpu"):
                _, ref = model(b["video"].to(a.device), b["audio"].to(a.device))
            mine = SW.window_logits(model, v, au_f, 0, 14, "native", a.device, half)
            diff = float((ref.float() - mine).abs().max())
            lines.insert(3, f"Check: max |official logits - window_logits(S=14)| = {diff:.2e}.\n")
            assert diff < 1e-2, diff
            checked = True
        for s in SW.WINDOWS:
            ps = [torch.softmax(SW.window_logits(model, v, au_f, k, s, "native", a.device, half)[0], -1)
                  .cpu().numpy() for k in SW.tiles(s)]
            p = np.mean(ps, 0)
            preds = [float(grid[int(q.argmax())]) for q in ps]
            lines.append(f"| {name} | {vs:.0f} | {SW.window_sec(s):.2f} | {p[zero]:.2f} | {p[zero + 1]:.2f} | "
                         f"{p[zero - 1]:.2f} | {np.mean(preds):+.2f} |")
        print(lines[-len(SW.WINDOWS)], flush=True)
open(a.out_md, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
