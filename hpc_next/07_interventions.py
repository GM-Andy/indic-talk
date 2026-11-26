"""Step 5: build every intervention version of every clip.

T1 playback rate r in {0.76, 0.87, 1.00, 1.15, 1.32}: audio `atempo=r` (pitch kept),
video re-timed with RIFE interpolation and sampled back to 25 fps. Null `r1null`:
r=1 through the same path (interpolate x2 then take every 2nd frame; atempo=2 then 0.5).
T2 mouth warp k in {0.7, 1.0, 1.4}: MediaPipe landmarks on the 224 crop, each frame's
aperture deviation from the clip mean scaled by k by moving the inner and outer lip
points vertically about the lip midline, piecewise affine warp of the lower face only
(scikit-image). Audio untouched. Null `k1null`: k=1 through the same warp.
Note: by construction k100 and k1null are the same warp. Both names are written because
the pre-registration names a null, and the analysis compares against it.

Every version is 224x224 crops at 25 fps plus a 16 kHz wav of equal duration:
  WORK/versions/<uid>/<version>.mp4 and .wav
Usage: python 07_interventions.py [--shard i --nshard n] [--qc N]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

RIFE_DIR = Path(os.environ.get("RIFE_DIR", str(common.work_dir() / "software/Practical-RIFE")))
VERS = common.VERSIONS
QC_VERSIONS = ("r076", "r1null", "r132", "k140")


def load_rife():
    sys.path.insert(0, str(RIFE_DIR))
    from train_log.RIFE_HDv3 import Model          # Practical-RIFE ships this module
    m = Model()
    m.load_model(str(RIFE_DIR / "train_log"), -1)  # reads train_log/flownet.pkl
    m.eval()
    m.device()
    if getattr(m, "version", 0) < 3.9:
        raise SystemExit("RIFE >= 4.x is needed for arbitrary timesteps")
    return m


def to_tensor(frames):
    import torch
    x = frames[..., ::-1].astype(np.float32) / 255.0          # BGR -> RGB
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().cuda()


def to_numpy(t):
    return (t[0].detach().permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)[..., ::-1]


def to_numpy_batch(t):
    return (t.detach().permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)[..., ::-1]


def retime(crops, model, r):
    """Resample the clip to playback rate r, back to 25 fps."""
    T = len(crops)
    n = max(2, int(round(T / r)))                  # output frame count at 25 fps
    out = [None] * n
    todo_j, idx0, idx1, fs = [], [], [], []
    for j in range(n):
        t = j * r                                  # source-frame time of output frame j
        i0 = min(int(np.floor(t)), T - 1)
        i1 = min(i0 + 1, T - 1)
        f = t - i0
        if f < 0.02 or i1 == i0:
            out[j] = crops[i0]
        else:
            todo_j.append(j); idx0.append(i0); idx1.append(i1); fs.append(float(f))
    if todo_j:
        x = to_tensor(crops)
        t_vec = torch.tensor(fs, dtype=x.dtype, device=x.device).view(-1, 1, 1, 1)
        pred = to_numpy_batch(rife_infer_batch(model, x[idx0], x[idx1], t_vec))
        for j, fr in zip(todo_j, pred):
            out[j] = fr
    return np.stack(out)


@torch.inference_mode()
def rife_infer(model, a, b, t):
    h, w = a.shape[-2:]
    ph, pw = (64 - h % 64) % 64, (64 - w % 64) % 64
    if ph or pw:
        a = torch.nn.functional.pad(a, (0, pw, 0, ph), mode="replicate")
        b = torch.nn.functional.pad(b, (0, pw, 0, ph), mode="replicate")
    t_arg = t if torch.is_tensor(t) else float(t)
    return model.inference(a, b, t_arg, 1.0)[:, :, :h, :w]


@torch.inference_mode()
def rife_infer_batch(model, a, b, t, bs=32):
    outs = []
    for s0 in range(0, len(a), bs):
        ti = t[s0:s0 + bs] if torch.is_tensor(t) else float(t)
        outs.append(rife_infer(model, a[s0:s0 + bs], b[s0:s0 + bs], ti))
    return torch.cat(outs, dim=0)


def retime_null(crops, model):
    """r=1 through the RIFE path: interpolate half-steps twice so interior frames match t=i."""
    x = to_tensor(crops)
    T = len(crops)
    if T < 3:
        return crops.copy()
    mids = rife_infer_batch(model, x[:-1], x[1:], 0.5)
    interior = to_numpy_batch(rife_infer_batch(model, mids[:-1], mids[1:], 0.5))
    return np.concatenate([crops[:1], interior, crops[-1:]], axis=0)


# MediaPipe lip contours (inner and outer) and four anchors that must not move.
LIP_IN = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 14, 87, 178, 88, 95]
LIP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17]
ANCHORS = [1, 152, 234, 454]                       # nose tip, chin, left and right cheek


def warp_mouth(crops, landmarks, k):
    """Scale each frame's lip-aperture deviation from the clip mean by k."""
    from skimage.transform import PiecewiseAffineTransform, warp

    ap = np.array([np.nan if lm is None else common.aperture_mp(lm) for lm in landmarks])
    if not np.isfinite(ap).any():
        return crops
    mean_ap = np.nanmean(ap)
    pts = LIP_IN + LIP_OUT
    out = []
    mask = None
    coords = y0 = y1 = x0 = x1 = m_sub = None
    for fr, lm, a in zip(crops, landmarks, ap):
        if lm is None or not np.isfinite(a):
            out.append(fr)
            continue
        if mask is None:                           # lower-face blend mask, once per clip
            poly = np.vstack([lm[LIP_OUT], lm[[152, 234, 454]]]).astype(np.int32)
            mask = np.zeros(fr.shape[:2], np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(poly), 255)
            mask = cv2.GaussianBlur(mask, (0, 0), fr.shape[0] * 0.06).astype(np.float32) / 255
            ys, xs = np.where(mask > 1e-4)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            gy, gx = np.mgrid[y0:y1, x0:x1]
            coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
            m_sub = mask[y0:y1, x0:x1, None]
        mw = np.linalg.norm(lm[61] - lm[291])
        shift = (k - 1.0) * (a - mean_ap) * mw      # total gap change in pixels
        midline = (lm[13][1] + lm[14][1]) / 2.0
        # Fixed points on the frame border so the mesh covers every pixel the blend mask
        # touches. Without them, pixels outside the lip/anchor hull got NaN from the inverse
        # transform, were remapped to -1 and came out black (the "triangle" artifact).
        hgt, wid = fr.shape[:2]
        border = np.array([[x, y] for x in (0, wid / 2, wid - 1) for y in (0, hgt / 2, hgt - 1)
                           if not (x == wid / 2 and y == hgt / 2)], np.float64)
        src = np.vstack([lm[pts], lm[ANCHORS], border]).astype(np.float64)
        dst = src.copy()
        for j, idx in enumerate(pts):
            w = 1.0 if idx in LIP_IN else 0.4      # outer lip follows less than inner
            dst[j, 1] += np.sign(lm[idx][1] - midline) * shift * 0.5 * w
        tf = PiecewiseAffineTransform()
        tf.estimate(src, dst)
        inv = tf.inverse(coords).reshape(y1 - y0, x1 - x0, 2)
        idy = coords.reshape(y1 - y0, x1 - x0, 2)  # any pixel still outside the mesh: no motion
        mx = np.where(np.isfinite(inv[..., 0]), inv[..., 0], idy[..., 0]).astype(np.float32)
        my = np.where(np.isfinite(inv[..., 1]), inv[..., 1], idy[..., 1]).astype(np.float32)
        wf_sub = cv2.remap(fr.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        res = fr.copy()
        res[y0:y1, x0:x1] = (fr[y0:y1, x0:x1].astype(np.float32) * (1.0 - m_sub)
                             + wf_sub * m_sub).clip(0, 255).round().astype(np.uint8)
        out.append(res)
    return np.stack(out)


def write_video(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()


def audio_for(src_wav, dst_wav, n_samples, r=None, null=False):
    af = "atempo=2.0,atempo=0.5" if null else f"atempo={r:g}"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(src_wav), "-filter:a", af,
           "-ar", "16000", "-ac", "1", str(dst_wav)]
    subprocess.run(cmd, check=True)
    from scipy.io import wavfile
    sr, x = wavfile.read(dst_wav)
    x = x.astype(np.float32)
    x = x[:n_samples] if len(x) >= n_samples else np.pad(x, (0, n_samples - len(x)))
    wavfile.write(dst_wav, sr, x.astype(np.int16))


def side_by_side(raw, ver, out_mp4, wav):
    w = min(len(raw), len(ver))
    both = [np.hstack([raw[i], ver[i]]) for i in range(w)]
    tmp = str(out_mp4)[:-4] + ".silent.mp4"
    write_video(tmp, both)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp, "-i", str(wav),
                    "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4)], check=True)
    os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    ap.add_argument("--qc", type=int, default=20)
    args = ap.parse_args()

    verses = common.work_dir() / "versions"
    out_csv = Path(os.environ["SHARD_OUT"]) if os.environ.get("SHARD_OUT") else common.res_path("interventions")
    qc_dir = common.results_dir() / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    sel = common.judge_sample(common.select_clips())
    mine = sel.iloc[args.shard::args.nshard]
    rng = np.random.default_rng(0)
    qc_uids = set(rng.choice(sel.uid.values, size=min(args.qc, len(sel)), replace=False))
    print(f"shard {args.shard}/{args.nshard}: {len(mine)} clips | QC clips {len(qc_uids)}", flush=True)

    # RIFE is only needed for the r (speed) versions; k-only runs can go on CPU nodes.
    model, rows = (load_rife() if any(v.startswith("r") for v in VERS) else None), []
    for n, r in enumerate(mine.itertuples(), 1):
        pre = common.work_dir() / "preprocessed"
        npy, wav = pre / f"{r.uid}.npy", pre / f"{r.uid}.wav"
        dest = verses / r.uid
        dest.mkdir(parents=True, exist_ok=True)
        try:
            crops = np.load(npy)
            ndone, lm = 0, None
            for v in VERS:
                mp4, vwav = dest / f"{v}.mp4", dest / f"{v}.wav"
                if mp4.exists() and vwav.exists() and mp4.stat().st_size > 1000:
                    ndone += 1
                    continue
                if v == "r1null":
                    frames = retime_null(crops, model)
                    audio_for(wav, vwav, int(round(len(frames) / 25 * 16000)), null=True)
                elif v.startswith("r"):
                    rate = 1.0 if v == "r100" else int(v[1:]) / 100
                    frames = retime(crops, model, rate)
                    audio_for(wav, vwav, int(round(len(frames) / 25 * 16000)), r=rate)
                else:
                    twin = dest / f"{'k100' if v == 'k1null' else 'k1null'}.mp4"
                    twin_w = dest / f"{'k100' if v == 'k1null' else 'k1null'}.wav"
                    if v in ("k100", "k1null") and twin.exists() and twin_w.exists():
                        shutil.copyfile(twin, mp4)
                        shutil.copyfile(twin_w, vwav)
                        ndone += 1
                        continue
                    k = 1.0 if v in ("k100", "k1null") else int(v[1:]) / 100
                    if lm is None:
                        lm = common.mp_landmarks(crops)  # once per clip, shared by k versions
                    frames = warp_mouth(crops, lm, k)
                    shutil.copyfile(wav, vwav)
                write_video(mp4, frames)
                ndone += 1
            rows.append(dict(uid=r.uid, language=r.group, versions=ndone))
            if r.uid in qc_uids:
                for v in QC_VERSIONS:
                    p = dest / f"{v}.mp4"
                    if p.exists():
                        side_by_side(read_frames(pre / f"{r.uid}.npy"), read_frames(p),
                                     qc_dir / f"{r.uid}_{v}.mp4", dest / f"{v}.wav")
        except Exception as e:
            rows.append(dict(uid=r.uid, language=r.group, versions=0,
                             error=f"{type(e).__name__}: {e}"[:150]))
        if n % 10 == 0:
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            rows = []
            print(f"{n}/{len(mine)}", flush=True)
    if rows:
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    print("interventions done", flush=True)


def read_frames(npy_or_mp4):
    p = Path(npy_or_mp4)
    if p.suffix == ".npy":
        return np.load(p)
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


if __name__ == "__main__":
    main()
