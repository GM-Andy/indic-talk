"""Synchformer input check (HPC, 16 Nov 2026).

The Kaggle run fed Synchformer 224x224 S3FD face crops. The checkpoint we use
(23-12-23T18-33-57) was trained on LRS3 'Full Scene': uncropped frames, 25 fps,
256 px short side. Its offset accuracy on clean English was 0%, which suggests the
input, not the language, is the problem.

This script scores the same clips two ways, at known audio shifts, with the exact
model construction of 08_judges.sbatch:
  full : original frame, resized so the short side is 256
  crop : the 224x224 face crop used by 08 (from the SyncNet tracker bridge)
and writes results_hpc/synch_diag.csv plus a per-input accuracy summary.
A shift > 0 delays the audio, as in 08.

Usage: python 12_synch_diag.py --n 6   (n clips per language, en and ja)
"""
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from omegaconf import OmegaConf
from scipy.io import wavfile

sys.path.insert(0, os.environ["REPO_DIR"])
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--shifts", default="0,-5,5,-10,10")
args = ap.parse_args()
SHIFTS = [int(s) for s in args.shifts.split(",")]
FPS, DEV = 25.0, "cuda"
SY, EXP = os.environ["SY_DIR"], os.environ.get("SY_CKPT", "23-12-23T18-33-57")

sys.path.insert(0, SY)
os.chdir(SY)
from utils.utils import instantiate_from_config  # noqa: E402

cfg = OmegaConf.load(f"{SY}/logs/sync_models/{EXP}/cfg-{EXP}.yaml")
for k in ("afeat_extractor", "vfeat_extractor"):
    cfg.model.params[k].params.ckpt_path = None
cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
    ".modules.feature_selector.", ".sync_model.")
synch = instantiate_from_config(cfg.model).to(DEV).eval()
synch.load_state_dict(torch.load(f"{SY}/logs/sync_models/{EXP}/{EXP}.pt", map_location="cpu",
                                 weights_only=False)["model"])
tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
GRID = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls))
print("transforms:", [c.target for c in cfg.transform_sequence_test], flush=True)


def score(frames_bgr, audio, sr, shift):
    v = torch.from_numpy(np.asarray(frames_bgr)[..., ::-1].copy()).permute(0, 3, 1, 2)
    a = torch.from_numpy(audio)
    n = int(round(shift / FPS * sr))
    if n > 0:
        a = torch.cat([torch.zeros(n), a])[:len(a)]
    elif n < 0:
        a = torch.cat([a[-n:], torch.zeros(-n)])[:len(a)]
    item = dict(video=v, audio=a, meta={"video": {"fps": [FPS]}, "audio": {"framerate": [float(sr)]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.no_grad(), torch.autocast("cuda", enabled=bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV), b["audio"].to(DEV))
    p = torch.softmax(logits[0].float(), -1).cpu().numpy()
    k = int(p.argmax())
    return {f"p_{g:+.1f}": float(pp) for g, pp in zip(GRID, p)}, float(GRID[k]) * FPS


def full_frames(mp4, tmp):
    """Original clip at 25 fps, short side 256, plus 16 kHz mono audio."""
    v, w = f"{tmp}/full.mp4", f"{tmp}/full.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-r", "25",
                    "-vf", "scale='if(gt(iw,ih),-2,256)':'if(gt(iw,ih),256,-2)'", "-an", v], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-ac", "1", "-ar", "16000", w], check=True)
    cap, out = cv2.VideoCapture(v), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    sr, x = wavfile.read(w)
    return out, x.astype(np.float32) / 32768.0, sr


sys.path.insert(0, os.environ["REPO_DIR"])
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("bridge", os.environ["TRACKER_PY"])
bridge = importlib.util.module_from_spec(spec); spec.loader.exec_module(bridge)

sample = pd.read_csv(common.res_path("judge_sample"), dtype={"uid": str})
rows = []
for lang in ("en", "ja"):
    uids = [u for u in sample[sample.group == lang].uid if (common.clips_dir() / f"{u}.mp4").exists()][:args.n]
    for uid in uids:
        mp4 = str(common.clips_dir() / f"{uid}.mp4")
        with tempfile.TemporaryDirectory(dir=os.environ.get("BRIDGE_TMP")) as tmp:
            try:
                full, audio, sr = full_frames(mp4, tmp)
                res = bridge.track_and_crop(mp4)
                crops = res[0]
            except Exception as e:  # noqa: BLE001
                print("skip", uid, type(e).__name__, e, flush=True)
                continue
            for kind, fr in (("full", full), ("crop", list(crops))):
                for s in SHIFTS:
                    probs, pred = score(fr, audio, sr, s)
                    # truth: a +s frame audio delay should be read as offset -s (08's convention)
                    rows.append(dict(uid=uid, lang=lang, input=kind, shift=s, pred_frames=pred,
                                     err_neg=abs(pred + s), err_pos=abs(pred - s), **probs))
            print("done", uid, flush=True)

d = pd.DataFrame(rows)
out = common.res_path("synch_diag")
d.to_csv(out, index=False)
# accuracy within one 0.2 s class (5 frames), under both sign conventions
summ = d.groupby(["input", "lang"]).agg(n=("uid", "size"),
                                         acc_neg=("err_neg", lambda e: float((e <= 2.5).mean())),
                                         acc_pos=("err_pos", lambda e: float((e <= 2.5).mean())))
print(summ.to_string())
print(d.groupby(["input", "shift"]).pred_frames.describe()[["mean", "50%", "std"]].to_string())
print("wrote", out)
