"""Shared helpers for research/modern (PREREG_MODERN.md): clip loading, video doses, lag curves.

Clips are SyncNet-style 224x224 face crops at 25 fps with 16 kHz mono wav (design_versions*/<uid>/r100.*
or course/mt/crops/<uid>.*). Frame t of the video pairs with audio samples [640 t, 640 (t+1)).
"""
import os, subprocess, tempfile

import cv2
import numpy as np
from scipy.io import wavfile

FPS, SR, HOP = 25, 16000, 640
MAXF = 250                      # 10 s, same cap as research/swarm/decision_judge/embed.py
LAGS = np.arange(-15, 16)       # frames
SEARCH = 3                      # offset-invariant rule from the methodology audit: best lag within +-3
DOSES = ["clean", "null18", "fps8", "crf40", "occ75", "occfh75"]
# Same boxes as hpc_next/stream_edits.py (dose ladders of the red-team verdict).
_MOUTH, _BROW = (0.28, 0.72, 0.60, 0.92), (0.28, 0.72, 0.04, 0.36)


def stem_of(vdir, uid, flat):
    return os.path.join(vdir, uid) if flat else os.path.join(vdir, uid, "r100")


def load_clip(stem, maxf=MAXF):
    """-> frames BGR uint8 [T,224,224,3], audio float32 [N] in [-1, 1] at 16 kHz, cut to a common length."""
    cap, fr = cv2.VideoCapture(stem + ".mp4"), []
    while len(fr) < maxf:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[:2] != (224, 224):
            f = cv2.resize(f, (224, 224))
        fr.append(f)
    cap.release()
    sr, a = wavfile.read(stem + ".wav")
    if a.ndim > 1:
        a = a.mean(1)
    a = a.astype(np.float32) / (32768.0 if a.dtype == np.int16 else 1.0)
    if sr != SR:
        import torch, torchaudio
        a = torchaudio.functional.resample(torch.from_numpy(a), sr, SR).numpy()
    T = min(len(fr), len(a) // HOP)
    return np.stack(fr[:T]), a[: T * HOP]


def _occ(fr, f, box):
    h, w = fr.shape[1:3]
    x0, x1, y0, y1 = int(box[0] * w), int(box[1] * w), int(box[2] * h), int(box[3] * h)
    out = fr.copy()
    out[:, y0:y1, x0:x0 + int(round(f * (x1 - x0)))] = 128
    return out


def _x264(fr, crf):
    """Re-encode frames with libx264 at the given crf (yuv420p, 25 fps) and decode them again."""
    T, H, W = fr.shape[:3]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.mp4")
        enc = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                              "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", str(crf),
                              "-pix_fmt", "yuv420p", p], input=fr.tobytes(), timeout=300)
        if enc.returncode:
            raise RuntimeError("ffmpeg encode failed")
        dec = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             stdout=subprocess.PIPE, timeout=300)
    out = np.frombuffer(dec.stdout, np.uint8).reshape(-1, H, W, 3)
    if len(out) < T:
        out = np.concatenate([out, np.repeat(out[-1:], T - len(out), 0)])
    return out[:T].copy()


def apply_dose(fr, dose):
    """Video-only edits that keep timing. null18 is the matched re-encode null for every edit except clean."""
    if dose == "clean":
        return fr
    if dose == "null18":
        return _x264(fr, 18)
    if dose == "crf40":
        return _x264(fr, 40)
    if dose == "fps8":
        return _x264(np.stack([fr[i - i % 3] for i in range(len(fr))]), 18)
    if dose == "occ75":
        return _x264(_occ(fr, 0.75, _MOUTH), 18)
    if dose == "occfh75":
        return _x264(_occ(fr, 0.75, _BROW), 18)
    raise ValueError(dose)


def prep(x, l2=True):
    """Per-clip normalisation used for every head arm: row L2, minus clip mean, divide by clip RMS
    (same as research/judge/pj_lib.prep_stream; removes anything constant over the clip)."""
    x = np.asarray(x, np.float32)
    if l2:
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    x = x - x.mean(0, keepdims=True)
    return x / (np.sqrt((x ** 2).sum(1).mean()) + 1e-6)


def loop_to(a, n):
    """Repeat a [T, d] array along time until it has n rows (donor audio shorter than the video)."""
    if len(a) >= n:
        return a[:n]
    reps = int(np.ceil(n / max(len(a), 1)))
    return np.concatenate([a] * reps)[:n]


def lag_curve(v, a, shift=0, metric="cos"):
    """curve[k] = mean_t sim(v[t], a[t + LAGS[k] + shift]) over the frames where every lag is valid.
    metric cos: cosine similarity (higher = more in sync); negdist: minus Euclidean distance (SyncNet)."""
    v = np.asarray(v, np.float32); a = np.asarray(a, np.float32)
    T = min(len(v), len(a))
    lo, hi = 15 + max(0, -shift), T - 15 - max(0, shift)
    if hi - lo < 10:
        return np.full(len(LAGS), np.nan)
    t = np.arange(lo, hi)
    idx = t[:, None] + LAGS[None, :] + shift
    vv = v[t][:, None, :]; aa = a[idx]
    if metric == "cos":
        vv = vv / (np.linalg.norm(vv, axis=-1, keepdims=True) + 1e-8)
        aa = aa / (np.linalg.norm(aa, axis=-1, keepdims=True) + 1e-8)
        return (vv * aa).sum(-1).mean(0)
    return -np.linalg.norm(vv - aa, axis=-1).mean(0)


def contrast(curve):
    """LSE-C style score at the searched lag: best value within +-SEARCH minus the median over +-15.
    Returns (score, best lag)."""
    c = np.asarray(curve, float)
    if not np.isfinite(c).any():
        return np.nan, np.nan
    near = np.abs(LAGS) <= SEARCH
    k = np.nanargmax(np.where(near, c, -np.inf))
    return float(c[k] - np.nanmedian(c)), int(LAGS[k])


def frame_align_windows(w, T):
    """SyncNet window i covers frames i..i+4: place it at its centre frame i+2, edge-pad to T rows."""
    w = np.asarray(w, np.float32)
    out = np.concatenate([np.repeat(w[:1], 2, 0), w, np.repeat(w[-1:], max(T - len(w) - 2, 0), 0)])
    return out[:T]


def resample_rows(x, T):
    """Nearest-neighbour resampling of a [n, d] sequence spanning the clip to T rows (25 fps)."""
    x = np.asarray(x)
    if len(x) == T:
        return x
    idx = np.clip(np.floor((np.arange(T) + 0.5) * len(x) / T).astype(int), 0, len(x) - 1)
    return x[idx]


def load_feats(dirs, uid, suffix):
    """Merge the arrays of <dir>/<uid>__<suffix>.npz over a comma list of feature dirs (None if none exist)."""
    out, hit = {}, False
    for d in [x for x in str(dirs).split(",") if x]:
        f = os.path.join(d, f"{uid}__{suffix}.npz")
        if os.path.exists(f):
            z = np.load(f); hit = True
            out.update({k: z[k] for k in z.files})
    return out if hit else None
