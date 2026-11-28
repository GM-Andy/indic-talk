#!/usr/bin/env python3
"""
IndicSync Novel Experiment:
1. Dynamic-to-Static Embedding Collapse Diagnostic (DSR) + Zero-Training Delta-Cosine
2. PhaseSync-Lite: Clip-Temporal-InstanceNorm + Velocity [z, dz] + Multi-Scale Dilated Temporal Conv
3. DiffNorm-SyncNet + AmpAtten: Zero-Init Frame-Difference RMS-Normalized Residual Layer +
   English-Only Synthetic Amplitude-Attenuation Self-Supervision (F_bar + alpha*(F - F_bar))

All trained models see ONLY English speakers and are evaluated zero-shot on held-out
speaker-disjoint en, ja, hi, ko, zh test clips, same-language swapped-audio negatives,
and a synthetic 0.5x amplitude stress test, with 1,000 speaker-clustered bootstrap CIs.
"""

import csv
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# 0. Environment & Software Setup
# ---------------------------------------------------------------------------
T0_GLOBAL = time.time()
WORK_DIR = "/kaggle/working"
TMP_DIR = "/kaggle/tmp/diffnorm_exp"
SW_DIR = os.path.join(TMP_DIR, "syncnet_python")
CROP_DIR = os.path.join(TMP_DIR, "crops")
os.makedirs(TMP_DIR, exist_ok=True)
os.makedirs(CROP_DIR, exist_ok=True)


def log(msg):
    dt = time.time() - T0_GLOBAL
    print(f"[{dt:7.1f}s] {msg}", flush=True)


def run_cmd(cmd, cwd=None, check=True):
    log(f"RUN: {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, check=check)


def ensure_deps():
    try:
        import python_speech_features  # noqa: F401
    except ImportError:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "python_speech_features"])

    if not os.path.exists(SW_DIR):
        run_cmd(["git", "clone", "-q", "https://github.com/joonson/syncnet_python.git", SW_DIR])
        run_cmd(["git", "checkout", "-q", "907c0b5"], cwd=SW_DIR)

    s3fd_path = os.path.join(SW_DIR, "detectors", "s3fd", "weights", "sfd_face.pth")
    sn_path = os.path.join(SW_DIR, "data", "syncnet_v2.model")
    os.makedirs(os.path.dirname(s3fd_path), exist_ok=True)
    os.makedirs(os.path.dirname(sn_path), exist_ok=True)

    if not os.path.exists(s3fd_path) or os.path.getsize(s3fd_path) < 10_000_000:
        run_cmd([
            "wget", "-q", "-O", s3fd_path,
            "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth",
        ])
    if not os.path.exists(sn_path) or os.path.getsize(sn_path) < 10_000_000:
        run_cmd([
            "wget", "-q", "-O", sn_path,
            "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
        ])

    if SW_DIR not in sys.path:
        sys.path.insert(0, SW_DIR)


ensure_deps()

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import python_speech_features
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import medfilt
from sklearn.metrics import roc_auc_score

from detectors import S3FD
from SyncNetModel import S as SyncNetS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"PyTorch {torch.__version__} | Device: {DEVICE} | GPUs: {torch.cuda.device_count()}")
if torch.cuda.is_available():
    log(f"GPU 0: {torch.cuda.get_device_name(0)}")

VSHIFT = 15
WIN_SIZE = 2 * VSHIFT + 1  # 31
SR = 16000
FPS = 25
LANGS = ["en", "ja", "hi", "ko", "zh"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Fetch Metadata & Build Strict Speaker-Disjoint Split
# ---------------------------------------------------------------------------
import base64 as _b64
import io as _io
import zlib as _zlib

META_ZLIB_B64 = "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"


def index_input_videos():
    mp4_map = {}
    for root, _, files in os.walk("/kaggle/input"):
        for f in files:
            if f.endswith(".mp4"):
                uid = os.path.splitext(f)[0]
                mp4_map[uid] = os.path.join(root, f)
    log(f"Indexed {len(mp4_map)} mp4 files under /kaggle/input")
    return mp4_map


def build_splits(mp4_map):
    meta_csv = _zlib.decompress(_b64.b64decode(META_ZLIB_B64)).decode("utf-8")
    raw_df = pd.read_csv(_io.StringIO(meta_csv))
    rows = []
    for _, r in raw_df.iterrows():
        uid = str(r["uid"])
        if uid not in mp4_map:
            continue
        rows.append({
            "uid": uid,
            "lang": str(r["lang"]),
            "speaker_id": str(r["speaker_id"]),
            "video_path": mp4_map[uid],
            "verified_talking": bool(int(r["verified_talking"])),
            "speech_frac": float(r["speech_frac"]),
            "face_size_rel": float(r["face_size_rel"]),
        })
    df = pd.DataFrame(rows)
    log(f"Eligible clips by lang: {df['lang'].value_counts().to_dict()}")
    log(f"Verified talking by lang: {df[df['verified_talking']]['lang'].value_counts().to_dict()}")

    rng = np.random.default_rng(42)

    # Test set: strictly verified talking clips (or all clean clips if a lang has fewer)
    test_rows = []
    test_speakers = set()
    test_caps = {"en": 85, "ja": 125, "hi": 65, "ko": 65, "zh": 65}
    for lang in LANGS:
        sub = df[(df["lang"] == lang) & (df["verified_talking"])].copy()
        if len(sub) < 40:
            sub = df[df["lang"] == lang].copy()
        spks = sorted(sub["speaker_id"].unique().tolist())
        rng.shuffle(spks)
        chosen = []
        for spk in spks:
            s_rows = sub[sub["speaker_id"] == spk]
            chosen.append(s_rows)
            if sum(len(x) for x in chosen) >= test_caps[lang]:
                break
        if chosen:
            picked = pd.concat(chosen, ignore_index=True)
            if len(picked) > test_caps[lang] and lang != "ja":
                picked = picked.iloc[:test_caps[lang]]
            test_rows.append(picked)
            test_speakers.update(picked["speaker_id"].tolist())

    test_df = pd.concat(test_rows, ignore_index=True)

    # Train/Val: ENGLISH ONLY, strictly speaker-disjoint from test_df
    en_pool = df[(df["lang"] == "en") & (~df["speaker_id"].isin(test_speakers))].copy()
    en_pool = en_pool[(en_pool["verified_talking"]) | ((en_pool["speech_frac"] >= 0.5) & (en_pool["face_size_rel"] >= 0.04))]
    en_spks = sorted(en_pool["speaker_id"].unique().tolist())
    rng.shuffle(en_spks)
    # Cap English train+val to ~200 clips (~170 train + ~30 val) for <2h budget
    train_parts, val_parts = [], []
    n_val_target = 30
    n_train_target = 170
    for spk in en_spks:
        s_rows = en_pool[en_pool["speaker_id"] == spk]
        if sum(len(x) for x in val_parts) < n_val_target:
            val_parts.append(s_rows)
        elif sum(len(x) for x in train_parts) < n_train_target:
            train_parts.append(s_rows)
        else:
            break
    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)

    assert set(train_df["speaker_id"]).isdisjoint(set(test_df["speaker_id"]))
    assert set(val_df["speaker_id"]).isdisjoint(set(test_df["speaker_id"]))
    assert set(train_df["speaker_id"]).isdisjoint(set(val_df["speaker_id"]))
    log(
        f"Split sizes -> train(en): {len(train_df)} ({train_df['speaker_id'].nunique()} spk) | "
        f"val(en): {len(val_df)} ({val_df['speaker_id'].nunique()} spk) | "
        f"test: {len(test_df)} ({test_df['lang'].value_counts().to_dict()})"
    )
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# 2. Fast Unbiased S3FD Stride-2 Face Cropper + Audio Extractor
# ---------------------------------------------------------------------------
DETECTOR = None


def get_detector():
    global DETECTOR
    if DETECTOR is None:
        old_cwd = os.getcwd()
        try:
            os.chdir(SW_DIR)
            DETECTOR = S3FD(device="cuda" if torch.cuda.is_available() else "cpu")
        finally:
            os.chdir(old_cwd)
    return DETECTOR


def bb_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def extract_crop_and_audio(uid, video_path):
    """
    Unbiased face tracker (S3FD stride-2 + IoU track + linear interp + median smooth, cs=0.4).
    Selects the largest/longest face track (NEVER uses SyncNet).
    Saves 224x224 BGR uint8 video (.avi MJPG or .npy? Use lossless-ish mp4 or uint8 npy in /kaggle/tmp)
    and 16kHz mono wav, plus returns roi_motion and face_rate.
    """
    npy_path = os.path.join(CROP_DIR, f"{uid}.npy")
    wav_path = os.path.join(CROP_DIR, f"{uid}.wav")
    meta_path = os.path.join(CROP_DIR, f"{uid}.json")
    if os.path.exists(npy_path) and os.path.exists(wav_path) and os.path.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f)

    tmp_25 = os.path.join(TMP_DIR, f"_tmp_{uid}.mp4")
    # Re-encode to 25 fps and extract 16 kHz mono WAV in one fast ffmpeg pass
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
        "-r", "25", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-an", tmp_25,
        "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", wav_path,
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0 or not os.path.exists(tmp_25) or not os.path.exists(wav_path):
        return None

    cap = cv2.VideoCapture(tmp_25)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    os.remove(tmp_25)

    n_fr = len(frames)
    if n_fr < 65:
        return None

    # Stride-2 S3FD detection
    det = get_detector()
    dets_by_f = {}
    for fi in range(0, n_fr, 2):
        rgb = cv2.cvtColor(frames[fi], cv2.COLOR_BGR2RGB)
        # Resize very large frames for S3FD speed while scaling boxes back
        h, w = rgb.shape[:2]
        scale = 1.0
        if max(h, w) > 640:
            scale = 640.0 / max(h, w)
            rgb_in = cv2.resize(rgb, (int(w * scale), int(h * scale)))
        else:
            rgb_in = rgb
        with torch.no_grad():
            bboxes = det.detect_faces(rgb_in, conf_th=0.85, scales=[0.5])
        boxes = []
        for b in bboxes:
            if b[4] >= 0.85:
                box = b[:4] / scale
                if min(box[2] - box[0], box[3] - box[1]) >= 36:
                    boxes.append(box)
        dets_by_f[fi] = boxes

    # Simple IoU multi-face tracking over detected frames
    tracks = []  # list of dicts: {"frames": [], "boxes": []}
    for fi in sorted(dets_by_f.keys()):
        used = set()
        for tr in tracks:
            if fi - tr["frames"][-1] > 10:
                continue
            best_iou, best_j = 0.0, -1
            for j, box in enumerate(dets_by_f[fi]):
                if j in used:
                    continue
                iou = bb_iou(tr["boxes"][-1], box)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.35:
                tr["frames"].append(fi)
                tr["boxes"].append(dets_by_f[fi][best_j])
                used.add(best_j)
        for j, box in enumerate(dets_by_f[fi]):
            if j not in used:
                tracks.append({"frames": [fi], "boxes": [box]})

    if not tracks:
        return None

    # Unbiased track choice: longest * median face area
    best_tr = max(
        tracks,
        key=lambda t: len(t["frames"]) * float(np.median([(b[2] - b[0]) * (b[3] - b[1]) for b in t["boxes"]])),
    )
    face_rate = min(1.0, (len(best_tr["frames"]) * 2.0) / n_fr)
    if face_rate < 0.60 or len(best_tr["frames"]) < 25:
        return None

    # Interpolate across full clip [0 .. n_fr-1]
    t_idx = np.array(best_tr["frames"], dtype=np.float32)
    b_arr = np.array(best_tr["boxes"], dtype=np.float32)
    all_t = np.arange(n_fr, dtype=np.float32)
    bx = np.stack([np.interp(all_t, t_idx, b_arr[:, k]) for k in range(4)], axis=1)

    cx = (bx[:, 0] + bx[:, 2]) * 0.5
    cy = (bx[:, 1] + bx[:, 3]) * 0.5
    bs = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]) * 0.5
    k_med = min(13, n_fr if n_fr % 2 == 1 else n_fr - 1)
    cx = medfilt(cx, kernel_size=k_med)
    cy = medfilt(cy, kernel_size=k_med)
    bs = medfilt(bs, kernel_size=k_med)

    cs = 0.4
    crops = np.empty((n_fr, 224, 224, 3), dtype=np.uint8)
    for fi in range(n_fr):
        s = max(16.0, float(bs[fi]))
        pad = int(math.ceil(s * (1.0 + 2.0 * cs)))
        fr_pad = cv2.copyMakeBorder(frames[fi], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[110, 110, 110])
        my = cy[fi] + pad
        mx = cx[fi] + pad
        y1 = int(my - s)
        y2 = int(my + s * (1.0 + 2.0 * cs))
        x1 = int(mx - s * (1.0 + cs))
        x2 = int(mx + s * (1.0 + cs))
        y1 = max(0, y1)
        x1 = max(0, x1)
        y2 = min(fr_pad.shape[0], max(y1 + 4, y2))
        x2 = min(fr_pad.shape[1], max(x1 + 4, x2))
        crops[fi] = cv2.resize(fr_pad[y1:y2, x1:x2], (224, 224))

    # Verify audio aligns with video
    sr, au = wavfile.read(wav_path)
    if sr != SR or len(au) < 640 * 65:
        return None
    if au.ndim > 1:
        au = au[:, 0]
    mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au, SR))]).astype(np.float32)
    n_win = min(len(crops), len(au) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    if n_win < 2 * VSHIFT + 12:
        return None

    # Compute mouth-ROI motion energy (mean abs frame diff in lower half / std)
    mouth = crops[:, 112:, 48:176, :].astype(np.float32)
    roi_motion = float(np.mean(np.abs(np.diff(mouth, axis=0))) / (np.std(mouth) + 1e-6))

    np.save(npy_path, crops)
    meta = {
        "uid": uid,
        "n_frames": int(len(crops)),
        "n_win": int(n_win),
        "face_rate": float(face_rate),
        "roi_motion": roi_motion,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    return meta


def load_clip_data(uid):
    crops = np.load(os.path.join(CROP_DIR, f"{uid}.npy"))  # (T, 224, 224, 3) BGR uint8
    _, au = wavfile.read(os.path.join(CROP_DIR, f"{uid}.wav"))
    if au.ndim > 1:
        au = au[:, 0]
    mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au, SR))]).astype(np.float32)  # (13, M)
    n_win = min(len(crops), len(au) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    return crops, mf, n_win


# ---------------------------------------------------------------------------
# 3. SyncNet Scoring, Dynamic-to-Static Decomposition, & Delta-Cosine
# ---------------------------------------------------------------------------
def load_stock_syncnet():
    model = SyncNetS(num_layers_in_fc_layers=1024).to(DEVICE)
    sd = torch.load(os.path.join(SW_DIR, "data", "syncnet_v2.model"), map_location=DEVICE, weights_only=False)
    # Strip "__S__." prefix if present
    clean_sd = {}
    for k, v in sd.items():
        nk = k.replace("__S__.", "") if k.startswith("__S__.") else k
        if nk in model.state_dict():
            clean_sd[nk] = v
    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def extract_syncnet_embeddings(model, crops, mf, n_win, batch_size=64, amp_alpha=1.0):
    """Extract per-window (v_t, a_t) of shape (n_win, 1024) on DEVICE -> numpy float32."""
    # crops: (T, 224, 224, 3) BGR
    fr = crops[: n_win + 4].astype(np.float32)
    if amp_alpha < 0.999:
        f_mean = fr.mean(axis=0, keepdims=True)
        fr = np.clip(f_mean + amp_alpha * (fr - f_mean), 0.0, 255.0)

    # Pre-transpose once: (3, T, 224, 224)
    im_t = torch.from_numpy(fr.transpose(3, 0, 1, 2)).to(DEVICE)
    cc_t = torch.from_numpy(mf).unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, 13, M)

    v_list, a_list = [], []
    for i in range(0, n_win, batch_size):
        j = min(n_win, i + batch_size)
        vb = torch.stack([im_t[:, k : k + 5, :, :] for k in range(i, j)], dim=0)
        ab = torch.stack([cc_t[0, :, :, k * 4 : k * 4 + 20] for k in range(i, j)], dim=0)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            vf = model.forward_lip(vb)
            af = model.forward_aud(ab)
        v_list.append(vf.float().cpu())
        a_list.append(af.float().cpu())
    return torch.cat(v_list, dim=0).numpy(), torch.cat(a_list, dim=0).numpy()


def offset_curve_l2(v_feat, a_feat, vshift=VSHIFT):
    """Standard SyncNet v2 Euclidean distance curve across [-vshift..+vshift]."""
    T = min(len(v_feat), len(a_feat))
    vt = torch.from_numpy(v_feat[:T]).float()
    at = torch.from_numpy(a_feat[:T]).float()
    at_pad = F.pad(at, (0, 0, vshift, vshift))
    win = 2 * vshift + 1
    # Vectorized: (T, win, D)
    a_win = at_pad.unfold(0, win, 1).permute(0, 2, 1)  # (T, win, D)
    dists = torch.norm(vt.unsqueeze(1) - a_win, p=2, dim=-1)  # (T, win)
    mean_d = dists.mean(dim=0).numpy()  # (win,)
    min_idx = int(np.argmin(mean_d))
    conf = float(np.median(mean_d) - mean_d[min_idx])
    offset = int(vshift - min_idx)  # matches syncnet_python convention
    return conf, offset, mean_d


def offset_curve_delta_cosine(v_feat, a_feat, vshift=VSHIFT):
    """Zero-training Dynamic-Centered Cosine: strip static clip mean, L2-normalize dynamic trajectory."""
    T = min(len(v_feat), len(a_feat))
    dv = v_feat[:T] - v_feat[:T].mean(axis=0, keepdims=True)
    da = a_feat[:T] - a_feat[:T].mean(axis=0, keepdims=True)
    dv = dv / (np.linalg.norm(dv, axis=1, keepdims=True) + 1e-6)
    da = da / (np.linalg.norm(da, axis=1, keepdims=True) + 1e-6)
    vt = torch.from_numpy(dv).float()
    at = torch.from_numpy(da).float()
    at_pad = F.pad(at, (0, 0, vshift, vshift))
    win = 2 * vshift + 1
    a_win = at_pad.unfold(0, win, 1).permute(0, 2, 1)
    # Cosine similarity -> higher = better match; distance = 1 - cos
    cos_sim = (vt.unsqueeze(1) * a_win).sum(dim=-1)  # (T, win)
    mean_d = (1.0 - cos_sim).mean(dim=0).numpy()
    min_idx = int(np.argmin(mean_d))
    conf = float(np.median(mean_d) - mean_d[min_idx])
    offset = int(vshift - min_idx)
    return conf, offset, mean_d


def compute_dsr(feat):
    """Dynamic-to-Static Ratio = RMS(feat - mean_t(feat)) / ||mean_t(feat)||_2."""
    mu = feat.mean(axis=0, keepdims=True)
    static_norm = float(np.linalg.norm(mu))
    dyn = feat - mu
    dyn_rms = float(np.sqrt(np.mean(np.sum(dyn ** 2, axis=1))))
    return static_norm, dyn_rms, dyn_rms / (static_norm + 1e-8)


# ---------------------------------------------------------------------------
# 4. Novel Architecture 1: PhaseSync-Lite (Multi-Scale Dilated Temporal Conv)
# ---------------------------------------------------------------------------
class DilatedTempBlock(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=dim)
        self.pw = nn.Conv1d(dim, dim, kernel_size=1)
        self.norm = nn.GroupNorm(8, dim)

    def forward(self, x):
        # x: (B, C, T)
        h = self.pw(F.gelu(self.norm(self.dw(x))))
        return x + h


class PhaseSyncLite(nn.Module):
    """
    Lightweight (~0.45M params) temporal phase-alignment adapter on SyncNet embeddings:
    - Per-clip Temporal InstanceNorm (zero mean, unit RMS across time per clip)
    - First-order temporal velocity concatenation [z_norm, dz_norm]
    - Multi-scale dilated depthwise-separable temporal convs (dilations 1, 2, 4 -> ~1.4s context)
    """

    def __init__(self, in_dim=1024, hid_dim=192):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_blocks = nn.Sequential(
            DilatedTempBlock(hid_dim, 1),
            DilatedTempBlock(hid_dim, 2),
            DilatedTempBlock(hid_dim, 4),
        )
        self.a_blocks = nn.Sequential(
            DilatedTempBlock(hid_dim, 1),
            DilatedTempBlock(hid_dim, 2),
            DilatedTempBlock(hid_dim, 4),
        )
        self.v_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.a_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

    @staticmethod
    def _prep_stream(x, amp_aug=False):
        # x: (B, T, D)
        mu = x.mean(dim=1, keepdim=True)
        dyn = x - mu
        if amp_aug:
            # Random visual dynamic scaling + tiny noise to break amplitude shortcuts
            scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.3, 2.0)
            dyn = dyn * scale + 0.03 * torch.randn_like(dyn) * dyn.std(dim=1, keepdim=True)
        rms = torch.sqrt((dyn ** 2).mean(dim=1, keepdim=True) + 1e-5)
        z = dyn / rms  # (B, T, D), strictly amplitude-invariant
        dz = torch.zeros_like(z)
        dz[:, 1:, :] = z[:, 1:, :] - z[:, :-1, :]
        dz[:, 0, :] = dz[:, 1, :]
        dz = dz / (torch.sqrt((dz ** 2).mean(dim=1, keepdim=True) + 1e-5))
        return torch.cat([z, dz], dim=-1).transpose(1, 2)  # (B, 2D, T)

    def encode(self, v, a, amp_aug=False):
        zv = self.v_head(self.v_blocks(self.v_proj(self._prep_stream(v, amp_aug=amp_aug))))
        za = self.a_head(self.a_blocks(self.a_proj(self._prep_stream(a, amp_aug=False))))
        zv = F.normalize(zv.transpose(1, 2), dim=-1)  # (B, T, H)
        za = F.normalize(za.transpose(1, 2), dim=-1)  # (B, T, H)
        return zv, za

    def score_clip(self, v_np, a_np):
        T = min(len(v_np), len(a_np))
        vt = torch.from_numpy(v_np[:T]).float().unsqueeze(0).to(DEVICE)
        at = torch.from_numpy(a_np[:T]).float().unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            zv, za = self.encode(vt, at, amp_aug=False)
            zv = zv[0]  # (T, H)
            za = za[0]
            za_pad = F.pad(za, (0, 0, VSHIFT, VSHIFT))
            a_win = za_pad.unfold(0, WIN_SIZE, 1).permute(0, 2, 1)  # (T, 31, H)
            sim = (zv.unsqueeze(1) * a_win).sum(dim=-1).mean(dim=0).cpu().numpy()  # (31,)
        max_idx = int(np.argmax(sim))
        conf = float(sim[max_idx] - np.median(sim))
        offset = int(VSHIFT - max_idx)
        return conf, offset


def train_phasesync_lite(train_uids, val_uids, emb_cache, seed):
    seed_everything(seed)
    model = PhaseSyncLite(in_dim=1024, hid_dim=192).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    seg_len = 50
    rng = np.random.default_rng(seed)

    # Filter clips long enough for seg_len + 2*VSHIFT
    valid_train = [u for u in train_uids if min(len(emb_cache[u][0]), len(emb_cache[u][1])) >= seg_len + 2 * VSHIFT]
    valid_val = [u for u in val_uids if min(len(emb_cache[u][0]), len(emb_cache[u][1])) >= 2 * VSHIFT + 10]

    best_score, best_state = -1e9, None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(valid_train))
        for start in range(0, len(order), 16):
            batch_ids = [valid_train[i] for i in order[start : start + 16]]
            if len(batch_ids) < 4:
                continue
            vb, ab = [], []
            for u in batch_ids:
                vf, af = emb_cache[u]
                T = min(len(vf), len(af))
                t0 = int(rng.integers(0, T - (seg_len + 2 * VSHIFT) + 1))
                vb.append(vf[t0 : t0 + seg_len + 2 * VSHIFT])
                ab.append(af[t0 : t0 + seg_len + 2 * VSHIFT])
            vt = torch.from_numpy(np.stack(vb)).float().to(DEVICE)
            at = torch.from_numpy(np.stack(ab)).float().to(DEVICE)

            zv, za = model.encode(vt, at, amp_aug=True)  # (B, L+2V, H)
            zv_c = zv[:, VSHIFT : VSHIFT + seg_len, :]  # (B, L, H)
            a_win = za.unfold(1, WIN_SIZE, 1).permute(0, 1, 3, 2)  # (B, L, 31, H)
            tau = torch.clamp(model.log_tau.exp(), 0.02, 0.5)
            # 1) 31-way Offset InfoNCE (target = VSHIFT = 15)
            logits_off = (zv_c.unsqueeze(2) * a_win).sum(dim=-1) / tau  # (B, L, 31)
            target_off = torch.full((logits_off.size(0) * logits_off.size(1),), VSHIFT, dtype=torch.long, device=DEVICE)
            loss_off = F.cross_entropy(logits_off.reshape(-1, WIN_SIZE), target_off)

            # 2) In-batch Swapped-Audio InfoNCE (video i vs audio j at offset 0)
            za_c = za[:, VSHIFT : VSHIFT + seg_len, :]  # (B, L, H)
            # clip-mean similarity matrix (B, B)
            sim_mat = torch.einsum("blh,mlh->bm", zv_c, za_c) / (seg_len * tau)
            target_swap = torch.arange(sim_mat.size(0), device=DEVICE)
            loss_swap = 0.5 * (F.cross_entropy(sim_mat, target_swap) + F.cross_entropy(sim_mat.T, target_swap))

            loss = loss_off + 0.5 * loss_swap
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            pos_s, neg_s, hits = [], [], []
            for idx_v, u in enumerate(valid_val):
                vf, af = emb_cache[u]
                c, off = model.score_clip(vf, af)
                pos_s.append(c)
                hits.append(abs(off) <= 1)
                u_neg = valid_val[(idx_v + 1) % len(valid_val)]
                cn, _ = model.score_clip(vf, emb_cache[u_neg][1])
                neg_s.append(cn)
            auc = roc_auc_score([1] * len(pos_s) + [0] * len(neg_s), pos_s + neg_s)
            acc = float(np.mean(hits))
            val_metric = auc + 0.5 * acc
            if val_metric > best_score:
                best_score = val_metric
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 5. Novel Architecture 2: DiffNorm-SyncNet (Layer-Level Visual Front-End)
# ---------------------------------------------------------------------------
class DiffNormAdapter(nn.Module):
    """
    Zero-initialized residual conv branch fed with per-clip RMS-normalized frame differences.
    Mathematically invariant to linear amplitude scaling F_bar + alpha*(F - F_bar).
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv3d(16, 3, kernel_size=(1, 1, 1)),
        )
        # Zero-init final layer so step 0 == exact pretrained SyncNet v2
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_diff_norm):
        return self.net(x_diff_norm)


class DiffNormSyncNet(nn.Module):
    def __init__(self, use_diffnorm=True):
        super().__init__()
        self.backbone = load_stock_syncnet()
        self.use_diffnorm = use_diffnorm
        self.adapter = DiffNormAdapter().to(DEVICE) if use_diffnorm else None
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.10)))

    def _keep_bn_eval(self):
        # Keep pretrained BatchNorm running stats frozen during small-batch fine-tuning
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

    @staticmethod
    def make_clip_diff_norm(frames_seq):
        """
        frames_seq: (3, T_seq, 224, 224) float32 in [0, 255].
        Returns per-clip RMS-normalized temporal difference of identical shape.
        """
        diff = torch.zeros_like(frames_seq)
        diff[:, 1:, :, :] = frames_seq[:, 1:, :, :] - frames_seq[:, :-1, :, :]
        diff[:, 0, :, :] = diff[:, 1, :, :]
        mouth = diff[:, :, 112:, 48:176]
        rms = torch.sqrt((mouth ** 2).mean() + 1e-4)
        return torch.clamp(diff / rms, -5.0, 5.0) * 30.0

    def forward_lip_windows(self, v_win, diff_win=None):
        # v_win: (N, 3, 5, 224, 224)
        if self.use_diffnorm and diff_win is not None:
            v_in = v_win + self.adapter(diff_win)
        else:
            v_in = v_win
        return F.normalize(self.backbone.forward_lip(v_in), dim=-1)

    def forward_aud_windows(self, a_win):
        return F.normalize(self.backbone.forward_aud(a_win), dim=-1)

    @torch.no_grad()
    def extract_clip_embeddings(self, crops, mf, n_win, batch_size=64, amp_alpha=1.0):
        self.eval()
        fr = crops[: n_win + 4].astype(np.float32)
        if amp_alpha < 0.999:
            f_mean = fr.mean(axis=0, keepdims=True)
            fr = np.clip(f_mean + amp_alpha * (fr - f_mean), 0.0, 255.0)
        im_t = torch.from_numpy(fr.transpose(3, 0, 1, 2)).to(DEVICE)  # (3, T, 224, 224)
        diff_t = self.make_clip_diff_norm(im_t) if self.use_diffnorm else None
        cc_t = torch.from_numpy(mf).unsqueeze(0).unsqueeze(0).to(DEVICE)

        v_list, a_list = [], []
        for i in range(0, n_win, batch_size):
            j = min(n_win, i + batch_size)
            vb = torch.stack([im_t[:, k : k + 5, :, :] for k in range(i, j)], dim=0)
            db = torch.stack([diff_t[:, k : k + 5, :, :] for k in range(i, j)], dim=0) if self.use_diffnorm else None
            ab = torch.stack([cc_t[0, :, :, k * 4 : k * 4 + 20] for k in range(i, j)], dim=0)
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                vf = self.forward_lip_windows(vb, db)
                af = self.forward_aud_windows(ab)
            v_list.append(vf.float().cpu())
            a_list.append(af.float().cpu())
        return torch.cat(v_list, dim=0).numpy(), torch.cat(a_list, dim=0).numpy()

    @staticmethod
    def score_from_embeddings(v_np, a_np):
        T = min(len(v_np), len(a_np))
        vt = torch.from_numpy(v_np[:T]).float()
        at = torch.from_numpy(a_np[:T]).float()
        at_pad = F.pad(at, (0, 0, VSHIFT, VSHIFT))
        a_win = at_pad.unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
        sim = (vt.unsqueeze(1) * a_win).sum(dim=-1).mean(dim=0).numpy()
        max_idx = int(np.argmax(sim))
        conf = float(sim[max_idx] - np.median(sim))
        offset = int(VSHIFT - max_idx)
        return conf, offset


def train_diffnorm_arm(train_uids, val_uids, use_diffnorm, use_amp_atten, seed, epochs=10):
    seed_everything(seed)
    model = DiffNormSyncNet(use_diffnorm=use_diffnorm).to(DEVICE)

    param_groups = [{"params": model.backbone.parameters(), "lr": 3e-5, "weight_decay": 1e-4}]
    if use_diffnorm:
        param_groups.append({"params": model.adapter.parameters(), "lr": 5e-4, "weight_decay": 1e-4})
    param_groups.append({"params": [model.log_tau], "lr": 5e-4, "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    L_win = 10  # 10 visual windows + 40 audio windows per clip segment
    batch_clips = 4
    rng = np.random.default_rng(seed)

    # Pre-cache val clip raw data in RAM (only ~30 clips -> ~150 MB)
    val_raw = {u: load_clip_data(u) for u in val_uids}
    best_val, best_state = -1e9, None

    for ep in range(epochs):
        model.train()
        model._keep_bn_eval()
        order = rng.permutation(len(train_uids))
        ep_loss, n_steps = 0.0, 0

        for start in range(0, len(order), batch_clips):
            b_uids = [train_uids[i] for i in order[start : start + batch_clips]]
            if len(b_uids) < 2:
                continue

            v_wins, d_wins, a_wins = [], [], []
            for u in b_uids:
                crops, mf, n_win = load_clip_data(u)
                if n_win < L_win + 2 * VSHIFT:
                    continue
                t0 = int(rng.integers(VSHIFT, n_win - L_win - VSHIFT + 1))
                # Load full clip for true clip-level mean and RMS, then slice segment
                fr_all = crops[: n_win + 4].astype(np.float32)
                if use_amp_atten and rng.random() < 0.75:
                    alpha = float(rng.uniform(0.30, 1.0))
                    f_mean = fr_all.mean(axis=0, keepdims=True)
                    fr_all = np.clip(f_mean + alpha * (fr_all - f_mean), 0.0, 255.0)

                im_all = torch.from_numpy(fr_all.transpose(3, 0, 1, 2)).to(DEVICE)
                diff_all = model.make_clip_diff_norm(im_all) if use_diffnorm else None

                # Visual windows: t0 .. t0 + L_win - 1
                vw = torch.stack([im_all[:, t : t + 5, :, :] for t in range(t0, t0 + L_win)], dim=0)
                v_wins.append(vw)
                if use_diffnorm:
                    dw = torch.stack([diff_all[:, t : t + 5, :, :] for t in range(t0, t0 + L_win)], dim=0)
                    d_wins.append(dw)

                # Audio windows: t0 - VSHIFT .. t0 + L_win + VSHIFT - 1
                cc_t = torch.from_numpy(mf).unsqueeze(0).to(DEVICE)  # (1, 13, M)
                a0 = t0 - VSHIFT
                aw = torch.stack([cc_t[:, :, k * 4 : k * 4 + 20] for k in range(a0, a0 + L_win + 2 * VSHIFT)], dim=0)
                a_wins.append(aw)

            B = len(v_wins)
            if B < 2:
                continue

            vb = torch.cat(v_wins, dim=0)  # (B*L, 3, 5, 224, 224)
            db = torch.cat(d_wins, dim=0) if use_diffnorm else None
            ab = torch.cat(a_wins, dim=0)  # (B*(L+2V), 1, 13, 20)

            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                vf = model.forward_lip_windows(vb, db).view(B, L_win, -1)
                af = model.forward_aud_windows(ab).view(B, L_win + 2 * VSHIFT, -1)
                a_unfold = af.unfold(1, WIN_SIZE, 1).permute(0, 1, 3, 2)  # (B, L, 31, D)
                tau = torch.clamp(model.log_tau.exp(), 0.02, 0.5)

                # 1) 31-way Offset InfoNCE
                logits_off = (vf.unsqueeze(2) * a_unfold).sum(dim=-1) / tau
                tgt_off = torch.full((B * L_win,), VSHIFT, dtype=torch.long, device=DEVICE)
                loss_off = F.cross_entropy(logits_off.reshape(-1, WIN_SIZE), tgt_off)

                # 2) In-batch Swapped-Audio InfoNCE
                af_c = af[:, VSHIFT : VSHIFT + L_win, :]  # (B, L, D)
                sim_mat = torch.einsum("bld,mld->bm", vf, af_c) / (L_win * tau)
                tgt_sw = torch.arange(B, device=DEVICE)
                loss_sw = 0.5 * (F.cross_entropy(sim_mat, tgt_sw) + F.cross_entropy(sim_mat.T, tgt_sw))

                loss = loss_off + 0.5 * loss_sw

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            n_steps += 1

        sched.step()
        # Validate every 2 epochs and last epoch
        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            model.eval()
            val_embs = {}
            for u, (cr, mf, nw) in val_raw.items():
                val_embs[u] = model.extract_clip_embeddings(cr, mf, nw)
            pos_s, neg_s, hits = [], [], []
            v_list = list(val_embs.keys())
            for idx_v, u in enumerate(v_list):
                c, off = model.score_from_embeddings(*val_embs[u])
                pos_s.append(c)
                hits.append(abs(off) <= 1)
                u_neg = v_list[(idx_v + 1) % len(v_list)]
                cn, _ = model.score_from_embeddings(val_embs[u][0], val_embs[u_neg][1])
                neg_s.append(cn)
            auc = roc_auc_score([1] * len(pos_s) + [0] * len(neg_s), pos_s + neg_s)
            acc = float(np.mean(hits))
            val_metric = auc + 0.5 * acc
            log(f"  [arm diff={use_diffnorm} atten={use_amp_atten} s={seed}] ep={ep+1}/{epochs} loss={ep_loss/max(1,n_steps):.3f} val_auc={auc:.3f} val_acc={acc:.3f}")
            if val_metric > best_val:
                best_val = val_metric
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 6. Evaluation with 1,000 Speaker-Clustered Bootstrap CIs
# ---------------------------------------------------------------------------
def speaker_bootstrap_ci(df, fn, n_boot=1000, seed=123):
    rng = np.random.default_rng(seed)
    spks = df["speaker_id"].unique()
    by_spk = {s: df[df["speaker_id"] == s] for s in spks}
    point = fn(df)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(spks, size=len(spks), replace=True)
        sub = pd.concat([by_spk[s] for s in draw], ignore_index=True)
        v = fn(sub)
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return point, np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def evaluate_method(name, rows_df, ms_per_clip):
    """
    rows_df columns: uid, lang, speaker_id, roi_motion, score_pos, offset_pos, score_swap, score_amp05
    """
    out = {"method": name, "ms_per_clip": round(ms_per_clip, 2), "n_test": len(rows_df)}

    # 1) en - ja gap in English SD units
    def _en_ja_gap(d):
        en = d[d["lang"] == "en"]["score_pos"].values
        ja = d[d["lang"] == "ja"]["score_pos"].values
        if len(en) < 3 or len(ja) < 3:
            return np.nan
        return (en.mean() - ja.mean()) / (en.std(ddof=1) + 1e-8)

    g_pt, g_lo, g_hi = speaker_bootstrap_ci(rows_df, _en_ja_gap)
    out["en_ja_gap_sd"] = round(g_pt, 3)
    out["en_ja_gap_ci"] = [round(g_lo, 3), round(g_hi, 3)]

    # 2) Per-language FRR at 10%-English cutoff
    def _frr_at_en10(lang):
        def _f(d):
            en = d[d["lang"] == "en"]["score_pos"].values
            lg = d[d["lang"] == lang]["score_pos"].values
            if len(en) < 5 or len(lg) < 3:
                return np.nan
            thr = np.percentile(en, 10.0)
            return float(np.mean(lg < thr))
        return _f

    for lang in LANGS:
        pt, lo, hi = speaker_bootstrap_ci(rows_df, _frr_at_en10(lang))
        out[f"frr_en10_{lang}"] = round(pt * 100, 1)
        out[f"frr_en10_{lang}_ci"] = [round(lo * 100, 1), round(hi * 100, 1)]

    # 3) Per-language FRR at matched 1% Swapped-Audio FAR (pooled swap threshold)
    def _frr_at_far1(lang):
        def _f(d):
            sw = d["score_swap"].values
            lg = d[d["lang"] == lang]["score_pos"].values
            if len(sw) < 10 or len(lg) < 3:
                return np.nan
            thr = np.percentile(sw, 99.0)
            return float(np.mean(lg < thr))
        return _f

    for lang in ["en", "ja"]:
        pt, lo, hi = speaker_bootstrap_ci(rows_df, _frr_at_far1(lang))
        out[f"frr_far1_{lang}"] = round(pt * 100, 1)
        out[f"frr_far1_{lang}_ci"] = [round(lo * 100, 1), round(hi * 100, 1)]

    # 4) Swap AUC & Offset Accuracy (±1 frame) per language
    for lang in LANGS:
        sub = rows_df[rows_df["lang"] == lang]
        y_true = [1] * len(sub) + [0] * len(sub)
        y_sc = sub["score_pos"].tolist() + sub["score_swap"].tolist()
        out[f"swap_auc_{lang}"] = round(float(roc_auc_score(y_true, y_sc)), 3)
        out[f"off_acc_{lang}"] = round(float(np.mean(np.abs(sub["offset_pos"].values) <= 1)) * 100, 1)

    # 5) Lip-motion slope (standardized score vs log(roi_motion)) & 0.5x amplitude stress drop (in English SD)
    en_sub = rows_df[rows_df["lang"] == "en"]
    en_mu = en_sub["score_pos"].mean()
    en_sd = en_sub["score_pos"].std(ddof=1) + 1e-8
    z_all = (rows_df["score_pos"].values - en_mu) / en_sd
    x_mot = np.log(np.clip(rows_df["roi_motion"].values, 1e-4, None))
    slope = float(np.polyfit(x_mot, z_all, 1)[0])
    out["motion_slope_sd"] = round(slope, 3)

    # 0.5x synthetic amplitude drop on English test clips (SD units; 0 = perfectly amplitude-invariant!)
    en_drop_sd = float(((en_sub["score_pos"].values - en_sub["score_amp05"].values) / en_sd).mean())
    out["amp05_drop_sd"] = round(en_drop_sd, 3)
    return out


# ---------------------------------------------------------------------------
# 7. Main Execution Pipeline
# ---------------------------------------------------------------------------
def main():
    mp4_map = index_input_videos()
    train_df, val_df, test_df = build_splits(mp4_map)
    all_df = pd.concat([
        train_df.assign(split="train"),
        val_df.assign(split="val"),
        test_df.assign(split="test"),
    ], ignore_index=True)

    # --- 3-CLIP SMOKE TEST GATE ---
    log("=== 3-CLIP SMOKE TEST GATE ===")
    smoke_rows = all_df.iloc[:3]
    smoke_metas = []
    for _, r in smoke_rows.iterrows():
        m = extract_crop_and_audio(r["uid"], r["video_path"])
        assert m is not None, f"Smoke crop failed on {r['uid']}"
        smoke_metas.append(m)
    stock_sn = load_stock_syncnet()
    for m in smoke_metas:
        cr, mf, nw = load_clip_data(m["uid"])
        vf, af = extract_syncnet_embeddings(stock_sn, cr, mf, nw)
        c0, off0, _ = offset_curve_l2(vf, af)
        c1, off1, _ = offset_curve_delta_cosine(vf, af)
        assert np.isfinite(c0) and np.isfinite(c1), "Non-finite smoke score"
    # Verify DiffNorm forward+backward on 1 clip
    dn_test = DiffNormSyncNet(use_diffnorm=True).to(DEVICE)
    cr0, mf0, nw0 = load_clip_data(smoke_metas[0]["uid"])
    im0 = torch.from_numpy(cr0[: nw0 + 4].astype(np.float32).transpose(3, 0, 1, 2)).to(DEVICE)
    dn0 = dn_test.make_clip_diff_norm(im0)
    out_v = dn_test.forward_lip_windows(im0[:, :5].unsqueeze(0), dn0[:, :5].unsqueeze(0))
    out_v.sum().backward()
    del dn_test
    torch.cuda.empty_cache()
    log("SMOKE TEST PASSED (3/3 clips cropped, embedded, forward+backward finite).")

    # --- FULL FACE TRACKING & CROP EXTRACTION ---
    log(f"=== EXTRACTING CROPS FOR {len(all_df)} CLIPS ===")
    kept = []
    for idx, r in all_df.iterrows():
        m = extract_crop_and_audio(r["uid"], r["video_path"])
        if m is not None:
            rec = r.to_dict()
            rec.update(m)
            kept.append(rec)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(all_df):
            log(f"  cropped {idx+1}/{len(all_df)} -> valid={len(kept)}")

    valid_df = pd.DataFrame(kept)
    tr_df = valid_df[valid_df["split"] == "train"].reset_index(drop=True)
    va_df = valid_df[valid_df["split"] == "val"].reset_index(drop=True)
    te_df = valid_df[valid_df["split"] == "test"].reset_index(drop=True)
    log(
        f"Valid clips -> train(en): {len(tr_df)} | val(en): {len(va_df)} | "
        f"test: {len(te_df)} ({te_df['lang'].value_counts().to_dict()})"
    )

    # Deterministic same-language swapped-audio partner per test clip (different speaker!)
    swap_partner = {}
    for lang in LANGS:
        sub = te_df[te_df["lang"] == lang].reset_index(drop=True)
        for i, row in sub.iterrows():
            cand = sub[sub["speaker_id"] != row["speaker_id"]]
            if len(cand) == 0:
                cand = sub[sub["uid"] != row["uid"]]
            swap_partner[row["uid"]] = cand.iloc[i % len(cand)]["uid"]

    # --- BASELINE 0 (STOCK SYNCNET) + DSR DIAGNOSTIC + BASELINE 1 (DELTA-COSINE) ---
    log("=== EXTRACTING STOCK SYNCNET EMBEDDINGS & DSR DIAGNOSTIC ===")
    emb_cache = {}
    emb_amp05_cache = {}
    dsr_rows = []

    t_sn_start = time.time()
    for _, r in valid_df.iterrows():
        u = r["uid"]
        cr, mf, nw = load_clip_data(u)
        vf, af = extract_syncnet_embeddings(stock_sn, cr, mf, nw, amp_alpha=1.0)
        emb_cache[u] = (vf, af)
        if r["split"] == "test":
            vs, vd, vdsr = compute_dsr(vf)
            as_, ad, adsr = compute_dsr(af)
            dsr_rows.append({
                "uid": u, "lang": r["lang"], "speaker_id": r["speaker_id"],
                "roi_motion": r["roi_motion"],
                "v_static_norm": vs, "v_dyn_rms": vd, "v_dsr": vdsr,
                "a_static_norm": as_, "a_dyn_rms": ad, "a_dsr": adsr,
            })
            if r["lang"] == "en":
                vf05, _ = extract_syncnet_embeddings(stock_sn, cr, mf, nw, amp_alpha=0.5)
                emb_amp05_cache[u] = vf05
    sn_ms_per_clip = (time.time() - t_sn_start) * 1000.0 / len(valid_df)

    dsr_df = pd.DataFrame(dsr_rows)
    dsr_df.to_csv(os.path.join(WORK_DIR, "dsr_diagnostic.csv"), index=False)
    log("DSR Summary (median by lang):")
    log(str(dsr_df.groupby("lang")[["v_static_norm", "v_dyn_rms", "v_dsr", "a_dsr", "roi_motion"]].median().round(4)))

    all_results = []

    # Helper to score test set given an embedding dict + scorer fn
    def build_eval_df(score_fn, e_dict, e05_dict):
        recs = []
        for _, r in te_df.iterrows():
            u = r["uid"]
            vf, af = e_dict[u]
            c_pos, off_pos = score_fn(vf, af)
            u_sw = swap_partner[u]
            c_sw, _ = score_fn(vf, e_dict[u_sw][1])
            c_05 = score_fn(e05_dict[u], af)[0] if u in e05_dict else c_pos
            recs.append({
                "uid": u, "lang": r["lang"], "speaker_id": r["speaker_id"],
                "roi_motion": r["roi_motion"],
                "score_pos": c_pos, "offset_pos": off_pos,
                "score_swap": c_sw, "score_amp05": c_05,
            })
        return pd.DataFrame(recs)

    # Evaluate Stock SyncNet v2
    df_stock = build_eval_df(lambda v, a: offset_curve_l2(v, a)[:2], emb_cache, emb_amp05_cache)
    res_stock = evaluate_method("Stock SyncNet v2 (LSE-C)", df_stock, sn_ms_per_clip)
    all_results.append(res_stock)
    log(f"RESULT Stock SyncNet v2: {res_stock}")

    # Evaluate Zero-Training Delta-Cosine
    df_dcos = build_eval_df(lambda v, a: offset_curve_delta_cosine(v, a)[:2], emb_cache, emb_amp05_cache)
    res_dcos = evaluate_method("Delta-Cosine (Zero-Train)", df_dcos, sn_ms_per_clip + 0.5)
    all_results.append(res_dcos)
    log(f"RESULT Delta-Cosine: {res_dcos}")

    # --- NOVEL ARCHITECTURE 1: PhaseSync-Lite (3 seeds, English-only) ---
    log("=== TRAINING PhaseSync-Lite (3 seeds, English-only) ===")
    ps_dfs = []
    t_ps_eval = 0.0
    for s in [0, 1, 2]:
        ps_model = train_phasesync_lite(tr_df["uid"].tolist(), va_df["uid"].tolist(), emb_cache, seed=s)
        t0 = time.time()
        df_ps = build_eval_df(lambda v, a, m=ps_model: m.score_clip(v, a), emb_cache, emb_amp05_cache)
        t_ps_eval = (time.time() - t0) * 1000.0 / len(te_df)
        ps_dfs.append(df_ps)
        res_s = evaluate_method(f"PhaseSync-Lite (seed {s})", df_ps, sn_ms_per_clip + t_ps_eval)
        log(f"  seed {s}: ja_FRR10={res_s['frr_en10_ja']}% gap={res_s['en_ja_gap_sd']}SD ja_AUC={res_s['swap_auc_ja']} off_ja={res_s['off_acc_ja']}% amp05_drop={res_s['amp05_drop_sd']}SD")

    # Ensemble / mean across 3 seeds
    df_ps_mean = ps_dfs[0].copy()
    for col in ["score_pos", "score_swap", "score_amp05"]:
        df_ps_mean[col] = np.mean([d[col].values for d in ps_dfs], axis=0)
    res_ps = evaluate_method("PhaseSync-Lite (3-seed)", df_ps_mean, sn_ms_per_clip + t_ps_eval)
    all_results.append(res_ps)
    log(f"RESULT PhaseSync-Lite: {res_ps}")

    # --- NOVEL ARCHITECTURE 2: DiffNorm-SyncNet 3-Arm Ablation (2 seeds each, English-only) ---
    arms = [
        ("Vanilla-E2E (InfoNCE)", False, False),
        ("DiffNorm-Only (no Aug)", True, False),
        ("DiffNorm + AmpAtten (Ours)", True, True),
    ]
    for arm_name, use_dn, use_aa in arms:
        log(f"=== TRAINING {arm_name} (2 seeds, English-only) ===")
        arm_dfs = []
        ms_arm = sn_ms_per_clip
        for s in [0, 1]:
            m_arm = train_diffnorm_arm(
                tr_df["uid"].tolist(), va_df["uid"].tolist(),
                use_diffnorm=use_dn, use_amp_atten=use_aa, seed=s, epochs=8,
            )
            t0 = time.time()
            te_embs, te05_embs = {}, {}
            for _, r in te_df.iterrows():
                u = r["uid"]
                cr, mf, nw = load_clip_data(u)
                te_embs[u] = m_arm.extract_clip_embeddings(cr, mf, nw, amp_alpha=1.0)
                if r["lang"] == "en":
                    te05_embs[u] = m_arm.extract_clip_embeddings(cr, mf, nw, amp_alpha=0.5)[0]
            ms_arm = (time.time() - t0) * 1000.0 / len(te_df)
            df_arm = build_eval_df(m_arm.score_from_embeddings, te_embs, te05_embs)
            arm_dfs.append(df_arm)
            res_s = evaluate_method(f"{arm_name} (s{s})", df_arm, ms_arm)
            log(f"  seed {s}: ja_FRR10={res_s['frr_en10_ja']}% gap={res_s['en_ja_gap_sd']}SD ja_AUC={res_s['swap_auc_ja']} off_ja={res_s['off_acc_ja']}% amp05_drop={res_s['amp05_drop_sd']}SD")
            del m_arm
            torch.cuda.empty_cache()

        df_arm_mean = arm_dfs[0].copy()
        for col in ["score_pos", "score_swap", "score_amp05"]:
            df_arm_mean[col] = np.mean([d[col].values for d in arm_dfs], axis=0)
        res_arm = evaluate_method(arm_name, df_arm_mean, ms_arm)
        all_results.append(res_arm)
        log(f"RESULT {arm_name}: {res_arm}")

    # --- SAVE SUMMARY TABLES, JSON, PLOTS, AND REPORT ---
    res_df = pd.DataFrame(all_results)
    res_df.to_csv(os.path.join(WORK_DIR, "results_table.csv"), index=False)

    dsr_summary = dsr_df.groupby("lang")[["v_static_norm", "v_dyn_rms", "v_dsr", "a_dsr", "roi_motion"]].agg(["median", "mean"]).round(4)
    summary_payload = {
        "n_train_en": int(len(tr_df)),
        "n_val_en": int(len(va_df)),
        "n_test_by_lang": te_df["lang"].value_counts().to_dict(),
        "n_test_speakers_by_lang": te_df.groupby("lang")["speaker_id"].nunique().to_dict(),
        "dsr_median_by_lang": dsr_df.groupby("lang")[["v_static_norm", "v_dyn_rms", "v_dsr", "a_dsr", "roi_motion"]].median().round(4).to_dict(),
        "results": all_results,
        "total_runtime_min": round((time.time() - T0_GLOBAL) / 60.0, 2),
    }
    with open(os.path.join(WORK_DIR, "results_summary.json"), "w") as f:
        json.dump(summary_payload, f, indent=2)

    # Multi-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    methods = [r["method"] for r in all_results]
    x = np.arange(len(methods))

    # Panel 1: Japanese FRR at 10%-English bar
    ja_frr = [r["frr_en10_ja"] for r in all_results]
    ja_lo = [r["frr_en10_ja"] - r["frr_en10_ja_ci"][0] for r in all_results]
    ja_hi = [r["frr_en10_ja_ci"][1] - r["frr_en10_ja"] for r in all_results]
    axes[0].barh(x, ja_frr, xerr=[ja_lo, ja_hi], color="#c94c38", alpha=0.88, capsize=4)
    axes[0].axvline(10.0, color="#1f4e79", linestyle="--", label="English 10% target")
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(methods, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Japanese FRR (%) at 10%-English cutoff")
    axes[0].set_title("A. Japanese False-Rejection Rate (Lower = Fairer)")
    axes[0].legend(fontsize=8)

    # Panel 2: Swap AUC (en vs ja)
    w = 0.35
    axes[1].barh(x - w / 2, [r["swap_auc_en"] for r in all_results], height=w, color="#1f4e79", label="English Swap AUC")
    axes[1].barh(x + w / 2, [r["swap_auc_ja"] for r in all_results], height=w, color="#2a8c6c", label="Japanese Swap AUC")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels([""] * len(methods))
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.5, 1.02)
    axes[1].set_xlabel("Swap AUC (Higher = Better)")
    axes[1].set_title("B. Swapped-Audio Discrimination")
    axes[1].legend(fontsize=8)

    # Panel 3: 0.5x Amplitude Stress Drop (SD)
    drops = [r["amp05_drop_sd"] for r in all_results]
    axes[2].barh(x, drops, color="#d49a1a", alpha=0.9)
    axes[2].axvline(0.0, color="#333", linewidth=1)
    axes[2].set_yticks(x)
    axes[2].set_yticklabels([""] * len(methods))
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Score Drop at 0.5x Lip Amplitude (English SD)")
    axes[2].set_title("C. Amplitude Sensitivity (Closer to 0 = Invariant)")

    plt.tight_layout()
    plt.savefig(os.path.join(WORK_DIR, "summary_figures.png"), dpi=160)
    plt.close(fig)

    # Write plain-English REPORT.md
    dsr_med = dsr_df.groupby("lang")[["v_static_norm", "v_dyn_rms", "v_dsr", "a_dsr", "roi_motion"]].median().round(4)
    dsr_md = [
        "| lang | v_static_norm | v_dyn_rms | v_dsr | a_dsr | roi_motion |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lg, row in dsr_med.iterrows():
        dsr_md.append(
            f"| {lg} | {row['v_static_norm']:.4f} | {row['v_dyn_rms']:.4f} | "
            f"{row['v_dsr']:.4f} | {row['a_dsr']:.4f} | {row['roi_motion']:.4f} |"
        )
    lines = [
        "# DiffNorm-SyncNet & PhaseSync-Lite Results (Kaggle GPU Run)",
        "",
        f"- Total runtime: {summary_payload['total_runtime_min']} min",
        f"- Train (English only): {len(tr_df)} clips | Val (English): {len(va_df)} clips",
        f"- Held-out Test (speaker-disjoint): {summary_payload['n_test_by_lang']}",
        "",
        "## 1. Dynamic-to-Static Embedding Collapse (Visual DSR, Median by Language)",
        *dsr_md,
        "",
        "## 2. Held-Out Evaluation Table (All Trained Models Saw English Only)",
        "| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | ja FRR@1%FAR | en/ja Swap AUC | en/ja Offset ±1f | Motion Slope | 0.5x Amp Drop | ms/clip |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        lines.append(
            f"| {r['method']} | {r['frr_en10_ja']}% ({r['frr_en10_ja_ci'][0]} to {r['frr_en10_ja_ci'][1]}) | "
            f"{r['en_ja_gap_sd']} ({r['en_ja_gap_ci'][0]} to {r['en_ja_gap_ci'][1]}) | "
            f"{r['frr_far1_ja']}% | {r['swap_auc_en']} / {r['swap_auc_ja']} | "
            f"{r['off_acc_en']}% / {r['off_acc_ja']}% | {r['motion_slope_sd']} | {r['amp05_drop_sd']} | {r['ms_per_clip']} |"
        )
    with open(os.path.join(WORK_DIR, "REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    log("=== ALL DONE! Outputs saved to /kaggle/working ===")


if __name__ == "__main__":
    main()
