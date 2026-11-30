"""Shared constants, Split-B guard, SyncNet preprocessing, and statistical helpers."""
import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile

SR = 16000
FPS = 25.0
VSHIFT = 15
WIN_SIZE = 2 * VSHIFT + 1  # 31


def work_dir() -> Path:
    return Path(os.environ.get("WORK", f"/scratch/{os.environ.get('USER', 'user')}/indicsync_v2"))


def syncnet_dir() -> Path:
    return Path(os.environ.get("SYNCNET_PY_DIR", str(work_dir() / "software" / "syncnet_python")))


def ffmpeg_bin() -> str:
    cand = work_dir() / "bin" / "ffmpeg"
    return str(cand) if cand.exists() else "ffmpeg"


def assert_no_split_b(speaker_ids, dataset_name="vb2"):
    """Hard guard: fail immediately if any VoxBlink2 Split-B speaker (sha1 % 2 == 1) appears."""
    if "vb2" not in dataset_name.lower():
        return
    bad = []
    for spk in set(str(s) for s in speaker_ids):
        if int(hashlib.sha1(spk.encode()).hexdigest(), 16) % 2 != 0:
            bad.append(spk)
    if bad:
        raise RuntimeError(f"SPLIT-B LEAKAGE DETECTED ({len(bad)} speakers, sample={bad[:5]})! Aborting.")


def seed_of(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:16], 16)


def read_frames_224(mp4_path: str) -> np.ndarray:
    """Read BGR uint8 frames [T, 224, 224, 3]."""
    cap = cv2.VideoCapture(str(mp4_path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[0] != 224 or fr.shape[1] != 224:
            fr = cv2.resize(fr, (224, 224))
        out.append(fr)
    cap.release()
    if not out:
        raise RuntimeError(f"Empty video: {mp4_path}")
    return np.ascontiguousarray(np.stack(out, axis=0), dtype=np.uint8)


def read_wav_16k(path: str) -> np.ndarray:
    """Read 16 kHz mono int16 numpy audio from a .wav file or extract from .mp4 via ffmpeg pipe."""
    p = str(path)
    if p.endswith(".wav") and os.path.exists(p):
        sr, audio = wavfile.read(p)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            g = math.gcd(int(sr), SR)
            audio = resample_poly(audio.astype(np.float32), SR // g, int(sr) // g)
        if audio.dtype != np.int16:
            audio = np.clip(audio, -32768, 32767).astype(np.int16) if np.abs(audio).max() > 2.0 else np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
        return audio
    # Fallback: decode directly from mp4/media via ffmpeg stdout pipe (zero disk temp)
    cmd = [ffmpeg_bin(), "-v", "error", "-i", p, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.check_output(cmd)
    if not raw:
        raise RuntimeError(f"Empty audio stream: {p}")
    return np.frombuffer(raw, dtype=np.int16).copy()


def shift_audio(wav: np.ndarray, shift_frames: int) -> np.ndarray:
    """Delay (>0) or advance (<0) audio by shift_frames at 25 fps, zero-padded to original length."""
    if shift_frames == 0:
        return wav
    n = int(round(shift_frames * SR / FPS))
    y = np.zeros_like(wav)
    if n > 0:
        if n < len(wav):
            y[n:] = wav[: len(wav) - n]
    else:
        k = -n
        if k < len(wav):
            y[: len(wav) - k] = wav[k:]
    return y


def compute_mfcc(wav_int16: np.ndarray) -> np.ndarray:
    """Exact SyncNet MFCC: [13, F] float32."""
    import python_speech_features
    m = zip(*python_speech_features.mfcc(wav_int16, SR))
    return np.stack([np.array(i) for i in m]).astype(np.float32)


def load_syncnet_v2(sn_dir: str = None, device: str = "cuda"):
    sn_dir = str(sn_dir or syncnet_dir())
    if sn_dir not in sys.path:
        sys.path.insert(0, sn_dir)
    from SyncNetModel import S
    net = S(num_layers_in_fc_layers=1024)
    ckpt = os.path.join(sn_dir, "data", "syncnet_v2.model")
    if not os.path.exists(ckpt):
        ckpt = str(work_dir() / "rep_weights" / "syncnet_v2.model")
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.state_dict() if hasattr(sd, "state_dict") else sd
    clean = {k.replace("__S__.", ""): v for k, v in sd.items()}
    net.load_state_dict(clean, strict=True)
    return net.to(device).eval()


@torch.no_grad()
def syncnet_lip_feats(net, frames_uint8: np.ndarray, chunk: int = 64) -> torch.Tensor:
    """Sliding-window lip embeddings [T-5, 1024] on CPU (exact parity with SyncNetInstance)."""
    dev = next(net.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(frames_uint8))
    T = x.shape[0]
    nwin = T - 5
    if nwin <= 0:
        raise RuntimeError(f"Video too short ({T} frames)")
    out = []
    for s in range(0, nwin, chunk):
        e = min(nwin, s + chunk)
        v = x[s : e + 4].to(dev, non_blocking=True).float().permute(3, 0, 1, 2)[None]
        mid = net.netcnnlip(v)[0, :, :, 0, 0].transpose(0, 1)
        out.append(net.netfclip(mid).float().cpu())
    return torch.cat(out, 0)


@torch.no_grad()
def syncnet_aud_feats(net, mfcc: np.ndarray, nwin: int, batch: int = 512) -> torch.Tensor:
    """Audio embeddings [nwin, 1024] on CPU."""
    dev = next(net.parameters()).device
    cct = torch.from_numpy(mfcc.astype(np.float32)).to(dev)[None, None]
    out = []
    for i in range(0, nwin, batch):
        idx = range(i, min(nwin, i + batch))
        b = torch.cat([cct[:, :, :, j * 4 : j * 4 + 20] for j in idx], 0)
        out.append(net.forward_aud(b).float().cpu())
    return torch.cat(out, 0)


def syncnet_lag_matrix_l2(v: torch.Tensor, a: torch.Tensor, vshift: int = VSHIFT) -> torch.Tensor:
    """Per-window L2 distance matrix [N, 2*vshift+1], exact SyncNetInstance.calc_pdist."""
    n = min(v.shape[0], a.shape[0])
    v = v[:n]
    a = a[:n]
    win = 2 * vshift + 1
    f2 = F.pad(a, (0, 0, vshift, vshift))
    idx = torch.arange(n)[:, None] + torch.arange(win)[None]
    return torch.linalg.norm(v[:, None, :] - f2[idx], dim=-1)


def syncnet_lag_matrix_delta_cos(v: torch.Tensor, a: torch.Tensor, vshift: int = VSHIFT) -> torch.Tensor:
    """Per-window 1 - cos(Delta v_t, Delta a_{t+d}) distance matrix [N, 2*vshift+1]."""
    n = min(v.shape[0], a.shape[0])
    v = v[:n]
    a = a[:n]
    dv = F.normalize(v - v.mean(dim=0, keepdim=True), dim=-1)
    da = F.normalize(a - a.mean(dim=0, keepdim=True), dim=-1)
    win = 2 * vshift + 1
    f2 = F.pad(da, (0, 0, vshift, vshift))
    idx = torch.arange(n)[:, None] + torch.arange(win)[None]
    cos = (dv[:, None, :] * f2[idx]).sum(dim=-1)
    return 1.0 - cos


def curve_to_metrics(d_mat: torch.Tensor, vshift: int = VSHIFT, offset_tol: int = 3):
    """Given per-window distance [N, 31], return (lsec, lsec_local0, pred_offset, coherence, dist0)."""
    mean_d = d_mat.mean(dim=0).numpy()
    med_d = float(np.median(mean_d))
    min_idx = int(np.argmin(mean_d))
    lsec = float(med_d - mean_d[min_idx])
    pred_offset = int(vshift - min_idx)
    # Offset-invariant local confidence restricted to |offset| <= offset_tol (audit item 1)
    lo = max(0, vshift - offset_tol)
    hi = min(len(mean_d), vshift + offset_tol + 1)
    lsec_local = float(med_d - np.min(mean_d[lo:hi]))
    # Cross-window circular phase coherence across per-window argmins
    win_best = d_mat.argmin(dim=1).numpy()  # 0..30
    angles = np.pi * (vshift - win_best) / float(vshift)
    coherence = float(np.abs(np.mean(np.exp(1j * angles))))
    return {
        "conf": lsec,
        "conf_local": lsec_local,
        "pred_offset": pred_offset,
        "coherence": coherence,
        "dist0": float(mean_d[vshift]),
    }


def run_canary_check(net, sample_mp4: str, sample_wav: str):
    """Audit item 10: verify SyncNet behaves validly on a real clip (in-sync > +-5f shift and > swap/noise)."""
    fr = read_frames_224(sample_mp4)
    wav = read_wav_16k(sample_wav)
    mf0 = compute_mfcc(wav)
    mf5 = compute_mfcc(shift_audio(wav, 5))
    v = syncnet_lip_feats(net, fr)
    n0 = min(v.shape[0], (mf0.shape[1] - 20) // 4 + 1)
    n5 = min(v.shape[0], (mf5.shape[1] - 20) // 4 + 1)
    a0 = syncnet_aud_feats(net, mf0, n0)
    a5 = syncnet_aud_feats(net, mf5, n5)
    m0 = curve_to_metrics(syncnet_lag_matrix_l2(v[:n0], a0))
    m5 = curve_to_metrics(syncnet_lag_matrix_l2(v[:n5], a5))
    # Reverse audio as guaranteed out-of-sync negative
    mf_rev = compute_mfcc(wav[::-1].copy())
    nr = min(v.shape[0], (mf_rev.shape[1] - 20) // 4 + 1)
    ar = syncnet_aud_feats(net, mf_rev, nr)
    mr = curve_to_metrics(syncnet_lag_matrix_l2(v[:nr], ar))
    if not (abs(m5["pred_offset"] - m0["pred_offset"]) >= 3 and m0["conf"] > mr["conf"] + 0.5):
        raise RuntimeError(f"CANARY CHECK FAILED: m0={m0}, m5={m5}, mrev={mr}")
    return m0, m5, mr
