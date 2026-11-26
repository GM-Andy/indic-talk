"""Manipulation check: what was generated vs what was fed in (21 Nov 2026 review item).

For each sampled clip, compares every edited version with the unedited r100 version:
  * time scale actually achieved: the factor s that best aligns the version's lip-aperture
    series with r100's (grid search, max Pearson r). Robust to smoothing, unlike mean
    lip speed. Target: s = r for r versions, 1.0 for r1null and all k versions.
  * the same for the audio loudness envelope (atempo should match the video's s).
  * motion amplitude: std of aperture relative to r100. Target: about k for k versions
    (deviation from the clip mean is scaled by k), 1.0 for r versions. RIFE smoothing
    shows up here as values below 1.
  * mean lip speed ratio (what 08 records), for comparison with the earlier quick check.
Writes results/manip_check.csv and prints medians per version and language.
CPU only. Usage: python 13_manip_check.py --n 12   (clips per language)
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.io import wavfile

sys.path.insert(0, os.environ.get("REPO_DIR", str(Path(__file__).resolve().parent)))
import common  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=12)
args = ap.parse_args()
FPS, GRID = 25.0, np.round(np.arange(0.60, 1.61, 0.01), 2)
TARGET_S = {"r076": 0.76, "r100": 1.0, "r132": 1.32, "r1null": 1.0,
            "k070": 1.0, "k100": 1.0, "k140": 1.0, "k1null": 1.0}
TARGET_AMP = {"k070": 0.70, "k140": 1.40}


def frames_of(p):
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def aperture(frames):
    lms = common.mp_landmarks(np.asarray(frames))
    a = np.array([np.nan if lm is None else common.aperture_mp(lm) for lm in lms], float)
    ok = np.isfinite(a)
    if ok.sum() < 10:
        return None
    a[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), a[ok])
    return a


def envelope(wav):
    sr, x = wavfile.read(str(wav))
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    hop = int(sr / FPS)
    n = len(x) // hop
    return np.log1p(np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1)))


def best_scale(ref, ver):
    """s such that ver(t) ~ ref(s * t): a version sped up by r plays ref at r times speed."""
    t_ref = np.arange(len(ref))
    best, best_r = np.nan, -2.0
    for s in GRID:
        t = np.arange(len(ver)) * s
        keep = t <= t_ref[-1]
        if keep.sum() < 0.5 * len(ver) or keep.sum() < 20:
            continue
        a, b = ver[keep], np.interp(t[keep], t_ref, ref)
        if a.std() == 0 or b.std() == 0:
            continue
        r = np.corrcoef(a, b)[0, 1]
        if r > best_r:
            best, best_r = s, r
    return best, best_r


sample = pd.read_csv(common.res_path("judge_sample"), dtype={"uid": str})
verdir = common.work_dir() / "versions"
rows = []
for lang, g in sample.groupby("group"):
    uids = [u for u in g.uid if (verdir / u / "r100.mp4").exists()][:args.n]
    for uid in uids:
        d = verdir / uid
        ref_a = aperture(frames_of(d / "r100.mp4"))
        ref_e = envelope(d / "r100.wav")
        if ref_a is None:
            continue
        ref_speed = np.abs(np.diff(ref_a)).mean()
        for v in common.VERSIONS:
            if v == "r100" or not (d / f"{v}.mp4").exists():
                continue
            a = aperture(frames_of(d / f"{v}.mp4"))
            if a is None:
                continue
            s_v, r_v = best_scale(ref_a, a)
            s_a, r_a = best_scale(ref_e, envelope(d / f"{v}.wav"))
            rows.append(dict(uid=uid, lang=lang, version=v, target_scale=TARGET_S.get(v),
                             video_scale=s_v, video_r=r_v, audio_scale=s_a, audio_r=r_a,
                             amp_ratio=(a - a.mean()).std() / (ref_a - ref_a.mean()).std(),
                             target_amp=TARGET_AMP.get(v, 1.0),
                             speed_ratio=np.abs(np.diff(a)).mean() / ref_speed,
                             n_frames=len(a), n_ref=len(ref_a)))
        print("done", uid, flush=True)

d = pd.DataFrame(rows)
out = common.res_path("manip_check")
d.to_csv(out, index=False)
cols = ["target_scale", "video_scale", "audio_scale", "video_r", "target_amp", "amp_ratio", "speed_ratio"]
print(d.groupby("version")[cols].median().round(3).to_string())
print(d.groupby(["version", "lang"])[["video_scale", "amp_ratio"]].median().unstack().round(3).to_string())
print("wrote", out)
