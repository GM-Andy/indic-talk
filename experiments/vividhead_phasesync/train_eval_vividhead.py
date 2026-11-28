#!/usr/bin/env python3
"""
IndicSync VividHead Deep-Learning Experiment (Brand-New Dataset, Zero YouTube Blocks):
Streams batches from HuggingFace Soul-AILab/VividHead (CC-BY-4.0, 25 fps, 512x512 head-cropped)
across 7 languages (English, Japanese, Korean, Chinese, Hindi, French, Spanish) + Ethnicity/Gender metadata.

Novel Contributions Tested (All Trained Strictly on English Only -> Zero-Shot 6-Language Transfer):
1. Ethnicity vs Language Confound Audit (Asian English vs White English vs Japanese) + Visual DSR across 7 languages.
2. Delta-Cosine (zero-training static-mean removal).
3. PhaseSync-Lite (3 seeds): Temporal InstanceNorm + Velocity [z, dz] + Multi-Scale Dilated 1D Convs (~1.4s context).
4. PhaseSync-XAttn (3 seeds): Lightweight 1D Temporal Transformer (2 layers, global 4s context at ~1% Synchformer cost)
   + Learned Gated Salience Pooling (focuses confidence on active articulatory transitions instead of silent pauses).
5. Stacked E2E-AmpAtten + PhaseSync-Lite (2 seeds): Fine-tunes SyncNet CNN backbone end-to-end on English with
   Offset+Swap InfoNCE and synthetic AmpAtten (F_bar + alpha*(F - F_bar)), then stacks PhaseSync-Lite on top.
"""

import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections import Counter, defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# 0. Setup & Dependencies
# ---------------------------------------------------------------------------
T0_GLOBAL = time.time()
WORK_DIR = "/kaggle/working"
TMP_DIR = "/kaggle/tmp/vividhead_exp"
SW_DIR = os.path.join(TMP_DIR, "syncnet_python")
RAW_DIR = os.path.join(TMP_DIR, "raw")
CROP_DIR = os.path.join(TMP_DIR, "crops")
for d in (TMP_DIR, RAW_DIR, CROP_DIR):
    os.makedirs(d, exist_ok=True)


def log(msg):
    print(f"[{time.time() - T0_GLOBAL:7.1f}s] {msg}", flush=True)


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
from scipy.signal import medfilt, resample_poly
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
LANG_MAP = {
    "English": "en",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese": "zh",
    "Hindi": "hi",
    "French": "fr",
    "Spanish": "es",
}
LANGS = ["en", "ja", "ko", "zh", "hi", "fr", "es"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Stream VividHead Batches from HuggingFace (Fast, Selective, Zero Auth)
# ---------------------------------------------------------------------------
HF_BASE = "https://huggingface.co/datasets/Soul-AILab/VividHead/resolve/main"


def download_vividhead_metadata():
    meta_file = os.path.join(TMP_DIR, "metadata.jsonl")
    if not os.path.exists(meta_file):
        log("Downloading VividHead metadata.jsonl (~48 MB)...")
        urllib.request.urlretrieve(f"{HF_BASE}/metadata.jsonl", meta_file)
    meta_by_id = {}
    lang_counts = Counter()
    with open(meta_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            lg = LANG_MAP.get(r.get("Language", ""))
            if not lg:
                continue
            cid = os.path.splitext(os.path.basename(r["video_path"]))[0]
            meta_by_id[cid] = {
                "uid": f"vh_{lg}_{cid}",
                "cid": cid,
                "lang": lg,
                "ethnicity": str(r.get("Ethnicity", "Unknown")),
                "gender": str(r.get("Gender", "Unknown")),
                "age": str(r.get("Age Group", "Unknown")),
            }
            lang_counts[lg] += 1
    log(f"VividHead metadata indexed: {dict(lang_counts)}")
    return meta_by_id


def stream_vividhead_batches(meta_by_id):
    """
    Streams batch_1.tar, batch_2.tar, ... via HTTP without downloading full 20GB archives.
    Extracts ONLY clips needed to fill per-language quotas (including Asian-English quota for
    Ethnicity vs Language confound testing!), then closes each stream immediately.
    """
    quotas = {
        "en_white": 180,
        "en_asian": 75,
        "en_other": 45,
        "ja": 135,
        "ko": 80,
        "zh": 80,
        "hi": 80,
        "fr": 75,
        "es": 75,
    }
    got = Counter()
    extracted = {}  # cid -> dict(meta + video_path + audio_path)

    def bucket_of(m):
        if m["lang"] != "en":
            return m["lang"]
        eth = m["ethnicity"].lower()
        if "asian" in eth:
            return "en_asian"
        if "white" in eth:
            return "en_white"
        return "en_other"

    def all_done():
        return all(got[k] >= v for k, v in quotas.items())

    # Stream through batch_1..batch_5 (stops early as soon as quotas are satisfied or time > 8 min)
    t_stream_start = time.time()
    for batch_idx in range(1, 6):
        if all_done() or (time.time() - t_stream_start) > 480:
            break
        url = f"{HF_BASE}/batch_{batch_idx}.tar"
        log(f"Streaming {url} | current counts: {dict(got)}")
        pending_vid = {}
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "IndicSyncResearch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                with tarfile.open(fileobj=resp, mode="r|") as tf:
                    seen_members = 0
                    for member in tf:
                        seen_members += 1
                        if all_done() or (time.time() - t_stream_start) > 480:
                            break
                        if not member.isfile():
                            continue
                        name = member.name
                        cid = os.path.splitext(os.path.basename(name))[0]
                        m = meta_by_id.get(cid)
                        if m is None:
                            continue
                        bkt = bucket_of(m)
                        if got[bkt] >= quotas[bkt] and cid not in pending_vid:
                            continue

                        if name.endswith(".mp4"):
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            vpath = os.path.join(RAW_DIR, f"{m['uid']}.mp4")
                            with open(vpath, "wb") as out_f:
                                out_f.write(fobj.read())
                            pending_vid[cid] = vpath
                        elif name.endswith(".wav") and cid in pending_vid:
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            apath = os.path.join(RAW_DIR, f"{m['uid']}.wav")
                            with open(apath, "wb") as out_f:
                                out_f.write(fobj.read())
                            rec = dict(m)
                            rec["video_path"] = pending_vid.pop(cid)
                            rec["audio_path"] = apath
                            rec["bucket"] = bkt
                            extracted[cid] = rec
                            got[bkt] += 1
                            if sum(got.values()) % 100 == 0:
                                log(f"  streamed {sum(got.values())} clips (seen {seen_members} members): {dict(got)}")
                        # Stop scanning a single tar if we've scanned >60000 files without needing more
                        if seen_members > 65000:
                            break
        except Exception as e:
            log(f"  Stream batch_{batch_idx} ended/interrupted: {e}")

    log(f"Finished streaming VividHead in {time.time() - t_stream_start:.1f}s -> {len(extracted)} clips: {dict(got)}")
    return pd.DataFrame(list(extracted.values()))


# ---------------------------------------------------------------------------
# 2. Unbiased S3FD Stride-2 Face Cropper (on 512x512 25fps VividHead)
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
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def extract_crop_and_audio(uid, video_path, audio_path):
    npy_path = os.path.join(CROP_DIR, f"{uid}.npy")
    wav_path = os.path.join(CROP_DIR, f"{uid}.wav")
    meta_path = os.path.join(CROP_DIR, f"{uid}.json")
    if os.path.exists(npy_path) and os.path.exists(wav_path) and os.path.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    # Cap very long clips at 250 frames (10 s) for speed & uniform memory
    if len(frames) > 250:
        frames = frames[:250]
    n_fr = len(frames)
    if n_fr < 65 or abs(fps - 25.0) > 1.5:
        return None

    # Read & resample audio to 16 kHz mono int16
    try:
        sr, au = wavfile.read(audio_path)
    except Exception:
        return None
    if au.ndim > 1:
        au = au.mean(axis=1)
    au = au.astype(np.float32)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        au = resample_poly(au, SR // g, int(sr) // g).astype(np.float32)
    # Trim audio to match capped video length
    au = au[: n_fr * 640]
    if len(au) < 65 * 640:
        return None
    au_int16 = np.clip(au, -32768, 32767).astype(np.int16)
    wavfile.write(wav_path, SR, au_int16)

    # S3FD stride-2 on 512x512 (blazing fast)
    det = get_detector()
    dets_by_f = {}
    for fi in range(0, n_fr, 2):
        rgb = cv2.cvtColor(frames[fi], cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            bboxes = det.detect_faces(rgb, conf_th=0.85, scales=[0.5])
        boxes = [b[:4] for b in bboxes if b[4] >= 0.85 and min(b[2] - b[0], b[3] - b[1]) >= 40]
        dets_by_f[fi] = boxes

    tracks = []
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
    best_tr = max(
        tracks,
        key=lambda t: len(t["frames"]) * float(np.median([(b[2] - b[0]) * (b[3] - b[1]) for b in t["boxes"]])),
    )
    face_rate = min(1.0, (len(best_tr["frames"]) * 2.0) / n_fr)
    if face_rate < 0.70 or len(best_tr["frames"]) < 25:
        return None

    t_idx = np.array(best_tr["frames"], dtype=np.float32)
    b_arr = np.array(best_tr["boxes"], dtype=np.float32)
    all_t = np.arange(n_fr, dtype=np.float32)
    bx = np.stack([np.interp(all_t, t_idx, b_arr[:, k]) for k in range(4)], axis=1)

    cx = (bx[:, 0] + bx[:, 2]) * 0.5
    cy = (bx[:, 1] + bx[:, 3]) * 0.5
    bs = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]) * 0.5
    k_med = min(13, n_fr if n_fr % 2 == 1 else n_fr - 1)
    cx, cy, bs = medfilt(cx, k_med), medfilt(cy, k_med), medfilt(bs, k_med)

    cs = 0.4
    crops = np.empty((n_fr, 224, 224, 3), dtype=np.uint8)
    for fi in range(n_fr):
        s = max(16.0, float(bs[fi]))
        pad = int(math.ceil(s * (1.0 + 2.0 * cs)))
        fr_pad = cv2.copyMakeBorder(frames[fi], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[110, 110, 110])
        my, mx = cy[fi] + pad, cx[fi] + pad
        y1, y2 = max(0, int(my - s)), min(fr_pad.shape[0], int(my + s * (1.0 + 2.0 * cs)))
        x1, x2 = max(0, int(mx - s * (1.0 + cs))), min(fr_pad.shape[1], int(mx + s * (1.0 + cs)))
        crops[fi] = cv2.resize(fr_pad[y1:max(y1 + 4, y2), x1:max(x1 + 4, x2)], (224, 224))

    mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au_int16, SR))]).astype(np.float32)
    n_win = min(len(crops), len(au_int16) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    if n_win < 2 * VSHIFT + 12:
        return None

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
    crops = np.load(os.path.join(CROP_DIR, f"{uid}.npy"))
    _, au = wavfile.read(os.path.join(CROP_DIR, f"{uid}.wav"))
    if au.ndim > 1:
        au = au[:, 0]
    mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au, SR))]).astype(np.float32)
    n_win = min(len(crops), len(au) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    return crops, mf, n_win


# ---------------------------------------------------------------------------
# 3. Stock SyncNet, DSR, and Delta-Cosine
# ---------------------------------------------------------------------------
def load_stock_syncnet():
    model = SyncNetS(num_layers_in_fc_layers=1024).to(DEVICE)
    sd = torch.load(os.path.join(SW_DIR, "data", "syncnet_v2.model"), map_location=DEVICE, weights_only=False)
    clean_sd = {k.replace("__S__.", ""): v for k, v in sd.items() if k.replace("__S__.", "") in model.state_dict()}
    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def extract_syncnet_embeddings(model, crops, mf, n_win, batch_size=64, amp_alpha=1.0, l2_norm=False):
    fr = crops[: n_win + 4].astype(np.float32)
    if amp_alpha < 0.999:
        f_mean = fr.mean(axis=0, keepdims=True)
        fr = np.clip(f_mean + amp_alpha * (fr - f_mean), 0.0, 255.0)
    im_t = torch.from_numpy(fr.transpose(3, 0, 1, 2)).to(DEVICE)
    cc_t = torch.from_numpy(mf).unsqueeze(0).unsqueeze(0).to(DEVICE)
    v_list, a_list = [], []
    for i in range(0, n_win, batch_size):
        j = min(n_win, i + batch_size)
        vb = torch.stack([im_t[:, k : k + 5, :, :] for k in range(i, j)], dim=0)
        ab = torch.stack([cc_t[0, :, :, k * 4 : k * 4 + 20] for k in range(i, j)], dim=0)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            vf = model.forward_lip(vb)
            af = model.forward_aud(ab)
            if l2_norm:
                vf = F.normalize(vf, dim=-1)
                af = F.normalize(af, dim=-1)
        v_list.append(vf.float().cpu())
        a_list.append(af.float().cpu())
    return torch.cat(v_list, dim=0).numpy(), torch.cat(a_list, dim=0).numpy()


def offset_curve_l2(v_feat, a_feat):
    T = min(len(v_feat), len(a_feat))
    vt = torch.from_numpy(v_feat[:T]).float()
    at = torch.from_numpy(a_feat[:T]).float()
    at_pad = F.pad(at, (0, 0, VSHIFT, VSHIFT))
    a_win = at_pad.unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
    mean_d = torch.norm(vt.unsqueeze(1) - a_win, p=2, dim=-1).mean(dim=0).numpy()
    min_idx = int(np.argmin(mean_d))
    return float(np.median(mean_d) - mean_d[min_idx]), int(VSHIFT - min_idx)


def offset_curve_delta_cosine(v_feat, a_feat):
    T = min(len(v_feat), len(a_feat))
    dv = v_feat[:T] - v_feat[:T].mean(axis=0, keepdims=True)
    da = a_feat[:T] - a_feat[:T].mean(axis=0, keepdims=True)
    dv = dv / (np.linalg.norm(dv, axis=1, keepdims=True) + 1e-6)
    da = da / (np.linalg.norm(da, axis=1, keepdims=True) + 1e-6)
    vt, at = torch.from_numpy(dv).float(), torch.from_numpy(da).float()
    at_pad = F.pad(at, (0, 0, VSHIFT, VSHIFT))
    a_win = at_pad.unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
    mean_d = (1.0 - (vt.unsqueeze(1) * a_win).sum(dim=-1)).mean(dim=0).numpy()
    min_idx = int(np.argmin(mean_d))
    return float(np.median(mean_d) - mean_d[min_idx]), int(VSHIFT - min_idx)


def compute_dsr(feat):
    mu = feat.mean(axis=0, keepdims=True)
    static_norm = float(np.linalg.norm(mu))
    dyn_rms = float(np.sqrt(np.mean(np.sum((feat - mu) ** 2, axis=1))))
    return static_norm, dyn_rms, dyn_rms / (static_norm + 1e-8)


# ---------------------------------------------------------------------------
# 4. Deep Learning Models: PhaseSync-Lite & PhaseSync-XAttn (Global 1D Transformer + Gated Pooling)
# ---------------------------------------------------------------------------
class DilatedTempBlock(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=dim)
        self.pw = nn.Conv1d(dim, dim, kernel_size=1)
        self.norm = nn.GroupNorm(8, dim)

    def forward(self, x):
        return x + self.pw(F.gelu(self.norm(self.dw(x))))


def prep_temporal_stream(x, amp_aug=False):
    """Clip-level Temporal InstanceNorm + first-order velocity [z, dz], strictly amplitude-invariant."""
    mu = x.mean(dim=1, keepdim=True)
    dyn = x - mu
    if amp_aug:
        scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.3, 2.0)
        dyn = dyn * scale + 0.03 * torch.randn_like(dyn) * dyn.std(dim=1, keepdim=True)
    z = dyn / torch.sqrt((dyn ** 2).mean(dim=1, keepdim=True) + 1e-5)
    dz = torch.zeros_like(z)
    dz[:, 1:, :] = z[:, 1:, :] - z[:, :-1, :]
    dz[:, 0, :] = dz[:, 1, :]
    dz = dz / torch.sqrt((dz ** 2).mean(dim=1, keepdim=True) + 1e-5)
    return torch.cat([z, dz], dim=-1).transpose(1, 2)  # (B, 2D, T)


class PhaseSyncLite(nn.Module):
    def __init__(self, in_dim=1024, hid_dim=192):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_blocks = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2), DilatedTempBlock(hid_dim, 4))
        self.a_blocks = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2), DilatedTempBlock(hid_dim, 4))
        self.v_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.a_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

    def encode(self, v, a, amp_aug=False):
        zv = F.normalize(self.v_head(self.v_blocks(self.v_proj(prep_temporal_stream(v, amp_aug)))).transpose(1, 2), dim=-1)
        za = F.normalize(self.a_head(self.a_blocks(self.a_proj(prep_temporal_stream(a, False)))).transpose(1, 2), dim=-1)
        return zv, za, None

    def score_clip(self, v_np, a_np):
        T = min(len(v_np), len(a_np))
        vt = torch.from_numpy(v_np[:T]).float().unsqueeze(0).to(DEVICE)
        at = torch.from_numpy(a_np[:T]).float().unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            zv, za, _ = self.encode(vt, at, amp_aug=False)
            zv, za = zv[0], za[0]
            za_pad = F.pad(za, (0, 0, VSHIFT, VSHIFT))
            a_win = za_pad.unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
            sim = (zv.unsqueeze(1) * a_win).sum(dim=-1).mean(dim=0).cpu().numpy()
        max_idx = int(np.argmax(sim))
        return float(sim[max_idx] - np.median(sim)), int(VSHIFT - max_idx)


class PhaseSyncXAttn(nn.Module):
    """
    Novel Upgrade (~0.9M params, ~1% of Synchformer compute):
    - Clip-level Temporal InstanceNorm + velocity [z, dz]
    - Local dilated convs (dilations 1, 2) + 2-layer 1D Temporal Transformer (full-clip global context!)
    - Learned Salience Gate w_t = softmax(gate(zv_t)): weights active articulatory frames higher than silent pauses!
    """

    def __init__(self, in_dim=1024, hid_dim=192, n_heads=4):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_conv = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2))
        self.a_conv = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2))

        enc_layer_v = nn.TransformerEncoderLayer(
            d_model=hid_dim, nhead=n_heads, dim_feedforward=hid_dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        enc_layer_a = nn.TransformerEncoderLayer(
            d_model=hid_dim, nhead=n_heads, dim_feedforward=hid_dim * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.v_tf = nn.TransformerEncoder(enc_layer_v, num_layers=2)
        self.a_tf = nn.TransformerEncoder(enc_layer_a, num_layers=2)
        self.v_head = nn.Linear(hid_dim, hid_dim)
        self.a_head = nn.Linear(hid_dim, hid_dim)
        # Visual salience gate: learns which frames carry sharp articulatory transitions
        self.gate = nn.Sequential(nn.Linear(hid_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

    def encode(self, v, a, amp_aug=False):
        hv = self.v_conv(self.v_proj(prep_temporal_stream(v, amp_aug))).transpose(1, 2)  # (B, T, H)
        ha = self.a_conv(self.a_proj(prep_temporal_stream(a, False))).transpose(1, 2)
        hv = self.v_tf(hv)
        ha = self.a_tf(ha)
        zv = F.normalize(self.v_head(hv), dim=-1)
        za = F.normalize(self.a_head(ha), dim=-1)
        g_logits = self.gate(hv).squeeze(-1)  # (B, T)
        return zv, za, g_logits

    def score_clip(self, v_np, a_np):
        T = min(len(v_np), len(a_np))
        vt = torch.from_numpy(v_np[:T]).float().unsqueeze(0).to(DEVICE)
        at = torch.from_numpy(a_np[:T]).float().unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            zv, za, g_logits = self.encode(vt, at, amp_aug=False)
            zv, za = zv[0], za[0]
            w = torch.softmax(g_logits[0], dim=0).unsqueeze(1)  # (T, 1)
            za_pad = F.pad(za, (0, 0, VSHIFT, VSHIFT))
            a_win = za_pad.unfold(0, WIN_SIZE, 1).permute(0, 2, 1)  # (T, 31, H)
            sim_t = (zv.unsqueeze(1) * a_win).sum(dim=-1)  # (T, 31)
            sim = (sim_t * w).sum(dim=0).cpu().numpy()  # Salience-weighted curve (31,)
        max_idx = int(np.argmax(sim))
        return float(sim[max_idx] - np.median(sim)), int(VSHIFT - max_idx)


def train_temporal_adapter(model_cls, train_uids, val_uids, emb_cache, seed, epochs=45):
    seed_everything(seed)
    model = model_cls(in_dim=1024, hid_dim=192).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    seg_len = 50
    rng = np.random.default_rng(seed)

    valid_train = [u for u in train_uids if min(len(emb_cache[u][0]), len(emb_cache[u][1])) >= seg_len + 2 * VSHIFT]
    valid_val = [u for u in val_uids if min(len(emb_cache[u][0]), len(emb_cache[u][1])) >= 2 * VSHIFT + 10]

    best_score, best_state = -1e9, None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(valid_train))
        for start in range(0, len(order), 16):
            b_ids = [valid_train[i] for i in order[start : start + 16]]
            if len(b_ids) < 4:
                continue
            vb, ab = [], []
            for u in b_ids:
                vf, af = emb_cache[u]
                T = min(len(vf), len(af))
                t0 = int(rng.integers(0, T - (seg_len + 2 * VSHIFT) + 1))
                vb.append(vf[t0 : t0 + seg_len + 2 * VSHIFT])
                ab.append(af[t0 : t0 + seg_len + 2 * VSHIFT])
            vt = torch.from_numpy(np.stack(vb)).float().to(DEVICE)
            at = torch.from_numpy(np.stack(ab)).float().to(DEVICE)

            zv, za, g_logits = model.encode(vt, at, amp_aug=True)
            zv_c = zv[:, VSHIFT : VSHIFT + seg_len, :]
            a_win = za.unfold(1, WIN_SIZE, 1).permute(0, 1, 3, 2)  # (B, L, 31, H)
            tau = torch.clamp(model.log_tau.exp(), 0.02, 0.5)

            sim_all = (zv_c.unsqueeze(2) * a_win).sum(dim=-1)  # (B, L, 31)
            # Frame-level 31-way Offset InfoNCE
            tgt_off = torch.full((sim_all.size(0) * seg_len,), VSHIFT, dtype=torch.long, device=DEVICE)
            loss_off = F.cross_entropy((sim_all / tau).reshape(-1, WIN_SIZE), tgt_off)

            # Clip-level Gated Offset InfoNCE (teaches the salience gate which frames carry true sync!)
            if g_logits is not None:
                w_c = torch.softmax(g_logits[:, VSHIFT : VSHIFT + seg_len], dim=1)  # (B, L)
                sim_clip = (sim_all * w_c.unsqueeze(-1)).sum(dim=1)  # (B, 31)
                tgt_clip = torch.full((sim_clip.size(0),), VSHIFT, dtype=torch.long, device=DEVICE)
                loss_off = 0.6 * loss_off + 0.4 * F.cross_entropy(sim_clip / tau, tgt_clip)

            # In-batch Swapped-Audio InfoNCE
            za_c = za[:, VSHIFT : VSHIFT + seg_len, :]
            if g_logits is not None:
                sim_mat = torch.einsum("blh,mlh,bl->bm", zv_c, za_c, w_c) / tau
            else:
                sim_mat = torch.einsum("blh,mlh->bm", zv_c, za_c) / (seg_len * tau)
            tgt_sw = torch.arange(sim_mat.size(0), device=DEVICE)
            loss_swap = 0.5 * (F.cross_entropy(sim_mat, tgt_sw) + F.cross_entropy(sim_mat.T, tgt_sw))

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
# 5. Stacked E2E-AmpAtten Backbone Fine-Tuning (English-Only)
# ---------------------------------------------------------------------------
def train_e2e_ampatten_backbone(train_uids, val_uids, seed, epochs=6):
    """Fine-tune SyncNet v2 backbone end-to-end on English with InfoNCE + AmpAtten (F_bar + alpha*(F - F_bar))."""
    seed_everything(seed)
    backbone = load_stock_syncnet()
    log_tau = nn.Parameter(torch.tensor(math.log(0.10), device=DEVICE))
    opt = torch.optim.AdamW([
        {"params": backbone.parameters(), "lr": 3e-5, "weight_decay": 1e-4},
        {"params": [log_tau], "lr": 5e-4, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    L_win = 10
    batch_clips = 4
    rng = np.random.default_rng(seed)

    # Pre-cache val clips
    val_raw = {u: load_clip_data(u) for u in val_uids}
    best_val, best_state = -1e9, None

    for ep in range(epochs):
        backbone.train()
        for m in backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()
        order = rng.permutation(len(train_uids))
        ep_loss, n_steps = 0.0, 0
        for start in range(0, len(order), batch_clips):
            b_uids = [train_uids[i] for i in order[start : start + batch_clips]]
            if len(b_uids) < 2:
                continue
            v_wins, a_wins = [], []
            for u in b_uids:
                crops, mf, n_win = load_clip_data(u)
                if n_win < L_win + 2 * VSHIFT:
                    continue
                t0 = int(rng.integers(VSHIFT, n_win - L_win - VSHIFT + 1))
                fr_all = crops[: n_win + 4].astype(np.float32)
                if rng.random() < 0.70:
                    alpha = float(rng.uniform(0.35, 1.0))
                    f_mean = fr_all.mean(axis=0, keepdims=True)
                    fr_all = np.clip(f_mean + alpha * (fr_all - f_mean), 0.0, 255.0)
                im_all = torch.from_numpy(fr_all.transpose(3, 0, 1, 2)).to(DEVICE)
                v_wins.append(torch.stack([im_all[:, t : t + 5, :, :] for t in range(t0, t0 + L_win)], dim=0))
                cc_t = torch.from_numpy(mf).unsqueeze(0).to(DEVICE)
                a0 = t0 - VSHIFT
                a_wins.append(torch.stack([cc_t[:, :, k * 4 : k * 4 + 20] for k in range(a0, a0 + L_win + 2 * VSHIFT)], dim=0))

            B = len(v_wins)
            if B < 2:
                continue
            vb, ab = torch.cat(v_wins, dim=0), torch.cat(a_wins, dim=0)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                vf = F.normalize(backbone.forward_lip(vb), dim=-1).view(B, L_win, -1)
                af = F.normalize(backbone.forward_aud(ab), dim=-1).view(B, L_win + 2 * VSHIFT, -1)
                a_unfold = af.unfold(1, WIN_SIZE, 1).permute(0, 1, 3, 2)
                tau = torch.clamp(log_tau.exp(), 0.02, 0.5)
                logits_off = (vf.unsqueeze(2) * a_unfold).sum(dim=-1) / tau
                tgt_off = torch.full((B * L_win,), VSHIFT, dtype=torch.long, device=DEVICE)
                loss_off = F.cross_entropy(logits_off.reshape(-1, WIN_SIZE), tgt_off)

                af_c = af[:, VSHIFT : VSHIFT + L_win, :]
                sim_mat = torch.einsum("bld,mld->bm", vf, af_c) / (L_win * tau)
                tgt_sw = torch.arange(B, device=DEVICE)
                loss_sw = 0.5 * (F.cross_entropy(sim_mat, tgt_sw) + F.cross_entropy(sim_mat.T, tgt_sw))
                loss = loss_off + 0.5 * loss_sw

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(backbone.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1:
            backbone.eval()
            val_embs = {u: extract_syncnet_embeddings(backbone, cr, mf, nw, l2_norm=True) for u, (cr, mf, nw) in val_raw.items()}
            pos_s, neg_s, hits = [], [], []
            vl = list(val_embs.keys())
            for iv, u in enumerate(vl):
                c, off = offset_curve_delta_cosine(*val_embs[u])
                pos_s.append(c)
                hits.append(abs(off) <= 1)
                cn, _ = offset_curve_delta_cosine(val_embs[u][0], val_embs[vl[(iv + 1) % len(vl)]][1])
                neg_s.append(cn)
            auc = roc_auc_score([1] * len(pos_s) + [0] * len(neg_s), pos_s + neg_s)
            acc = float(np.mean(hits))
            log(f"  [E2E-AmpAtten s={seed}] ep={ep+1}/{epochs} loss={ep_loss/max(1,n_steps):.3f} val_auc={auc:.3f} val_acc={acc:.3f}")
            if auc + 0.5 * acc > best_val:
                best_val = auc + 0.5 * acc
                best_state = {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}

    backbone.load_state_dict(best_state)
    backbone.eval()
    return backbone


# ---------------------------------------------------------------------------
# 6. Bootstrap Evaluation (1,000 Resamples)
# ---------------------------------------------------------------------------
def bootstrap_ci(df, fn, n_boot=1000, seed=123):
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(df))
    point = fn(df)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(idx_all, size=len(idx_all), replace=True)
        v = fn(df.iloc[draw])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return point, np.nan, np.nan
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def evaluate_method(name, rows_df, ms_per_clip):
    out = {"method": name, "ms_per_clip": round(ms_per_clip, 2), "n_test": int(len(rows_df))}

    def _en_ja_gap(d):
        en = d[d["lang"] == "en"]["score_pos"].values
        ja = d[d["lang"] == "ja"]["score_pos"].values
        if len(en) < 5 or len(ja) < 5:
            return np.nan
        return (en.mean() - ja.mean()) / (en.std(ddof=1) + 1e-8)

    g_pt, g_lo, g_hi = bootstrap_ci(rows_df, _en_ja_gap)
    out["en_ja_gap_sd"] = round(g_pt, 3)
    out["en_ja_gap_ci"] = [round(g_lo, 3), round(g_hi, 3)]

    def _frr_en10(lang):
        def _f(d):
            en = d[d["lang"] == "en"]["score_pos"].values
            lg = d[d["lang"] == lang]["score_pos"].values
            if len(en) < 5 or len(lg) < 3:
                return np.nan
            return float(np.mean(lg < np.percentile(en, 10.0)))
        return _f

    for lang in LANGS:
        if (rows_df["lang"] == lang).sum() >= 5:
            pt, lo, hi = bootstrap_ci(rows_df, _frr_en10(lang))
            out[f"frr_en10_{lang}"] = round(pt * 100, 1)
            out[f"frr_en10_{lang}_ci"] = [round(lo * 100, 1), round(hi * 100, 1)]

    # Ethnicity vs Language check on English (Asian-English vs White-English FRR at White-English 10% bar!)
    en_w = rows_df[(rows_df["lang"] == "en") & (rows_df["ethnicity"].str.lower().str.contains("white"))]
    en_a = rows_df[(rows_df["lang"] == "en") & (rows_df["ethnicity"].str.lower().str.contains("asian"))]
    if len(en_w) >= 10 and len(en_a) >= 10:
        thr_w = np.percentile(en_w["score_pos"].values, 10.0)
        out["frr_en_asian_at_en_white10"] = round(float(np.mean(en_a["score_pos"].values < thr_w)) * 100, 1)
        out["en_white_minus_en_asian_sd"] = round(float((en_w["score_pos"].mean() - en_a["score_pos"].mean()) / (en_w["score_pos"].std(ddof=1) + 1e-8)), 3)

    # FRR at matched 1% pooled Swap FAR
    def _frr_far1(lang):
        def _f(d):
            sw = d["score_swap"].values
            lg = d[d["lang"] == lang]["score_pos"].values
            if len(sw) < 10 or len(lg) < 3:
                return np.nan
            return float(np.mean(lg < np.percentile(sw, 99.0)))
        return _f

    for lang in ["en", "ja"]:
        pt, lo, hi = bootstrap_ci(rows_df, _frr_far1(lang))
        out[f"frr_far1_{lang}"] = round(pt * 100, 1)
        out[f"frr_far1_{lang}_ci"] = [round(lo * 100, 1), round(hi * 100, 1)]

    for lang in LANGS:
        sub = rows_df[rows_df["lang"] == lang]
        if len(sub) < 5:
            continue
        y_true = [1] * len(sub) + [0] * len(sub)
        y_sc = sub["score_pos"].tolist() + sub["score_swap"].tolist()
        out[f"swap_auc_{lang}"] = round(float(roc_auc_score(y_true, y_sc)), 3)
        out[f"off_acc_{lang}"] = round(float(np.mean(np.abs(sub["offset_pos"].values) <= 1)) * 100, 1)

    en_sub = rows_df[rows_df["lang"] == "en"]
    en_sd = en_sub["score_pos"].std(ddof=1) + 1e-8
    en_mu = en_sub["score_pos"].mean()
    z_all = (rows_df["score_pos"].values - en_mu) / en_sd
    x_mot = np.log(np.clip(rows_df["roi_motion"].values, 1e-4, None))
    out["motion_slope_sd"] = round(float(np.polyfit(x_mot, z_all, 1)[0]), 3)
    out["amp05_drop_sd"] = round(float(((en_sub["score_pos"].values - en_sub["score_amp05"].values) / en_sd).mean()), 3)
    return out


# ---------------------------------------------------------------------------
# 7. Main Pipeline
# ---------------------------------------------------------------------------
def main():
    meta_by_id = download_vividhead_metadata()
    raw_df = stream_vividhead_batches(meta_by_id)
    assert len(raw_df) >= 200, f"Too few VividHead clips streamed: {len(raw_df)}"

    # --- 3-CLIP SMOKE TEST ---
    log("=== 3-CLIP SMOKE TEST ===")
    stock_sn = load_stock_syncnet()
    smoke_ok = 0
    for _, r in raw_df.iloc[:6].iterrows():
        m = extract_crop_and_audio(r["uid"], r["video_path"], r["audio_path"])
        if m is not None:
            cr, mf, nw = load_clip_data(m["uid"])
            vf, af = extract_syncnet_embeddings(stock_sn, cr, mf, nw)
            c0, _ = offset_curve_l2(vf, af)
            c1, _ = offset_curve_delta_cosine(vf, af)
            assert np.isfinite(c0) and np.isfinite(c1)
            smoke_ok += 1
        if smoke_ok >= 3:
            break
    assert smoke_ok == 3, "Smoke test failed to crop 3 clips"
    log("SMOKE TEST PASSED (3/3 VividHead clips cropped & embedded).")

    # --- EXTRACT ALL CROPS ---
    log(f"=== CROPPING {len(raw_df)} VIVIDHEAD CLIPS ===")
    kept = []
    for idx, r in raw_df.iterrows():
        m = extract_crop_and_audio(r["uid"], r["video_path"], r["audio_path"])
        if m is not None:
            rec = r.to_dict()
            rec.update(m)
            kept.append(rec)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(raw_df):
            log(f"  cropped {idx+1}/{len(raw_df)} -> valid={len(kept)}")
    valid_df = pd.DataFrame(kept)
    # Remove raw downloads to keep disk clean
    shutil.rmtree(RAW_DIR, ignore_errors=True)

    # --- SPLIT: ENGLISH-ONLY TRAIN/VAL + 7-LANGUAGE HELD-OUT TEST (INCLUDING ASIAN-EN & WHITE-EN) ---
    rng = np.random.default_rng(42)
    en_df = valid_df[valid_df["lang"] == "en"].sample(frac=1.0, random_state=42).reset_index(drop=True)
    # Put ~50 Asian-English + ~55 White-English into TEST so Ethnicity-vs-Language is well-powered!
    en_asian = en_df[en_df["ethnicity"].str.lower().str.contains("asian")]
    en_white = en_df[en_df["ethnicity"].str.lower().str.contains("white")]
    en_other = en_df[~en_df["uid"].isin(set(en_asian["uid"]) | set(en_white["uid"]))]

    test_en_a = en_asian.iloc[: min(50, len(en_asian))]
    test_en_w = en_white.iloc[: min(55, len(en_white) // 2)]
    test_en_uids = set(test_en_a["uid"]) | set(test_en_w["uid"])
    rem_en = en_df[~en_df["uid"].isin(test_en_uids)].reset_index(drop=True)
    val_df = rem_en.iloc[:30].reset_index(drop=True)
    tr_df = rem_en.iloc[30:].reset_index(drop=True)

    te_df = pd.concat([
        en_df[en_df["uid"].isin(test_en_uids)],
        valid_df[valid_df["lang"] != "en"],
    ], ignore_index=True)

    assert set(tr_df["uid"]).isdisjoint(set(te_df["uid"]))
    assert set(val_df["uid"]).isdisjoint(set(te_df["uid"]))
    log(
        f"VividHead Splits -> train(en): {len(tr_df)} | val(en): {len(val_df)} | "
        f"test: {len(te_df)} ({te_df['lang'].value_counts().to_dict()}) | "
        f"test_en_asian={len(test_en_a)}, test_en_white={len(test_en_w)}"
    )

    # Same-language swapped-audio partners
    swap_partner = {}
    for lang in LANGS:
        sub = te_df[te_df["lang"] == lang].reset_index(drop=True)
        for i, row in sub.iterrows():
            swap_partner[row["uid"]] = sub.iloc[(i + 1) % len(sub)]["uid"]

    # --- EXTRACT STOCK SYNCNET EMBEDDINGS & DSR DIAGNOSTIC ---
    log("=== EXTRACTING STOCK SYNCNET EMBEDDINGS & 7-LANGUAGE DSR ===")
    all_valid = pd.concat([tr_df.assign(split="train"), val_df.assign(split="val"), te_df.assign(split="test")], ignore_index=True)
    emb_cache, emb05_cache = {}, {}
    dsr_rows = []
    t0_sn = time.time()
    for _, r in all_valid.iterrows():
        u = r["uid"]
        cr, mf, nw = load_clip_data(u)
        vf, af = extract_syncnet_embeddings(stock_sn, cr, mf, nw, amp_alpha=1.0)
        emb_cache[u] = (vf, af)
        if r["split"] == "test":
            vs, vd, vdsr = compute_dsr(vf)
            as_, ad, adsr = compute_dsr(af)
            dsr_rows.append({
                "uid": u, "lang": r["lang"], "ethnicity": r["ethnicity"], "gender": r["gender"],
                "roi_motion": r["roi_motion"], "v_static_norm": vs, "v_dyn_rms": vd, "v_dsr": vdsr, "a_dsr": adsr,
            })
            if r["lang"] == "en":
                emb05_cache[u] = extract_syncnet_embeddings(stock_sn, cr, mf, nw, amp_alpha=0.5)[0]
    sn_ms = (time.time() - t0_sn) * 1000.0 / len(all_valid)

    dsr_df = pd.DataFrame(dsr_rows)
    dsr_df.to_csv(os.path.join(WORK_DIR, "vividhead_dsr.csv"), index=False)
    log("7-Language DSR Median:\n" + str(dsr_df.groupby("lang")[["v_static_norm", "v_dyn_rms", "v_dsr", "a_dsr", "roi_motion"]].median().round(4)))

    # Ethnicity check inside English
    en_dsr = dsr_df[dsr_df["lang"] == "en"]
    log("English Ethnicity DSR Median:\n" + str(en_dsr.groupby("ethnicity")[["v_static_norm", "v_dyn_rms", "v_dsr", "roi_motion"]].median().round(4)))

    def build_eval_df(score_fn, e_dict, e05_dict):
        recs = []
        for _, r in te_df.iterrows():
            u = r["uid"]
            vf, af = e_dict[u]
            c_pos, off_pos = score_fn(vf, af)
            c_sw, _ = score_fn(vf, e_dict[swap_partner[u]][1])
            c_05 = score_fn(e05_dict[u], af)[0] if u in e05_dict else c_pos
            recs.append({
                "uid": u, "lang": r["lang"], "ethnicity": r["ethnicity"], "gender": r["gender"],
                "roi_motion": r["roi_motion"], "score_pos": c_pos, "offset_pos": off_pos,
                "score_swap": c_sw, "score_amp05": c_05,
            })
        return pd.DataFrame(recs)

    all_results = []
    # 0) Stock SyncNet v2
    res_stock = evaluate_method("Stock SyncNet v2 (LSE-C)", build_eval_df(offset_curve_l2, emb_cache, emb05_cache), sn_ms)
    all_results.append(res_stock)
    log(f"Stock SyncNet v2: {res_stock}")

    # 1) Delta-Cosine (zero-training)
    res_dcos = evaluate_method("Delta-Cosine (Zero-Train)", build_eval_df(offset_curve_delta_cosine, emb_cache, emb05_cache), sn_ms + 0.5)
    all_results.append(res_dcos)
    log(f"Delta-Cosine: {res_dcos}")

    # 2) PhaseSync-Lite (3 seeds, English-only)
    log("=== TRAINING PhaseSync-Lite (3 seeds, English-only) ===")
    ps_dfs, t_ps = [], 0.0
    for s in [0, 1, 2]:
        m_ps = train_temporal_adapter(PhaseSyncLite, tr_df["uid"].tolist(), val_df["uid"].tolist(), emb_cache, seed=s)
        t0 = time.time()
        df_s = build_eval_df(lambda v, a, m=m_ps: m.score_clip(v, a), emb_cache, emb05_cache)
        t_ps = (time.time() - t0) * 1000.0 / len(te_df)
        ps_dfs.append(df_s)
    df_ps_mean = ps_dfs[0].copy()
    for col in ["score_pos", "score_swap", "score_amp05"]:
        df_ps_mean[col] = np.mean([d[col].values for d in ps_dfs], axis=0)
    res_ps = evaluate_method("PhaseSync-Lite (3-seed)", df_ps_mean, sn_ms + t_ps)
    all_results.append(res_ps)
    log(f"PhaseSync-Lite: {res_ps}")

    # 3) PhaseSync-XAttn (3 seeds, 1D Transformer + Salience Gate, English-only)
    log("=== TRAINING PhaseSync-XAttn (3 seeds, English-only) ===")
    xa_dfs, t_xa = [], 0.0
    for s in [0, 1, 2]:
        m_xa = train_temporal_adapter(PhaseSyncXAttn, tr_df["uid"].tolist(), val_df["uid"].tolist(), emb_cache, seed=s)
        t0 = time.time()
        df_s = build_eval_df(lambda v, a, m=m_xa: m.score_clip(v, a), emb_cache, emb05_cache)
        t_xa = (time.time() - t0) * 1000.0 / len(te_df)
        xa_dfs.append(df_s)
    df_xa_mean = xa_dfs[0].copy()
    for col in ["score_pos", "score_swap", "score_amp05"]:
        df_xa_mean[col] = np.mean([d[col].values for d in xa_dfs], axis=0)
    res_xa = evaluate_method("PhaseSync-XAttn (3-seed)", df_xa_mean, sn_ms + t_xa)
    all_results.append(res_xa)
    log(f"PhaseSync-XAttn: {res_xa}")

    # 4) Stacked E2E-AmpAtten + PhaseSync-Lite (2 seeds, English-only)
    log("=== TRAINING Stacked E2E-AmpAtten + PhaseSync-Lite (2 seeds, English-only) ===")
    e2e_raw_dfs, stacked_dfs, stacked_xa_dfs = [], [], []
    t_e2e = sn_ms
    for s in [0, 1]:
        bb = train_e2e_ampatten_backbone(tr_df["uid"].tolist(), val_df["uid"].tolist(), seed=s, epochs=6)
        # Re-extract embeddings with fine-tuned backbone (unnormalized for PhaseSync!)
        t0 = time.time()
        ft_cache, ft05_cache = {}, {}
        for _, r in all_valid.iterrows():
            u = r["uid"]
            cr, mf, nw = load_clip_data(u)
            ft_cache[u] = extract_syncnet_embeddings(bb, cr, mf, nw, amp_alpha=1.0, l2_norm=False)
            if r["split"] == "test" and r["lang"] == "en":
                ft05_cache[u] = extract_syncnet_embeddings(bb, cr, mf, nw, amp_alpha=0.5, l2_norm=False)[0]
        t_e2e = (time.time() - t0) * 1000.0 / len(all_valid)
        e2e_raw_dfs.append(build_eval_df(offset_curve_delta_cosine, ft_cache, ft05_cache))

        m_st = train_temporal_adapter(PhaseSyncLite, tr_df["uid"].tolist(), val_df["uid"].tolist(), ft_cache, seed=s)
        stacked_dfs.append(build_eval_df(lambda v, a, m=m_st: m.score_clip(v, a), ft_cache, ft05_cache))

        m_stx = train_temporal_adapter(PhaseSyncXAttn, tr_df["uid"].tolist(), val_df["uid"].tolist(), ft_cache, seed=s)
        stacked_xa_dfs.append(build_eval_df(lambda v, a, m=m_stx: m.score_clip(v, a), ft_cache, ft05_cache))
        del bb
        torch.cuda.empty_cache()

    for label, dfs, ms_v in [
        ("E2E-AmpAtten + Delta-Cos (2-seed)", e2e_raw_dfs, t_e2e),
        ("Stacked E2E + PhaseSync-Lite (2-seed)", stacked_dfs, t_e2e + t_ps),
        ("Stacked E2E + PhaseSync-XAttn (2-seed)", stacked_xa_dfs, t_e2e + t_xa),
    ]:
        df_m = dfs[0].copy()
        for col in ["score_pos", "score_swap", "score_amp05"]:
            df_m[col] = np.mean([d[col].values for d in dfs], axis=0)
        res_m = evaluate_method(label, df_m, ms_v)
        all_results.append(res_m)
        log(f"{label}: {res_m}")

    # --- SAVE OUTPUTS & PLOTS ---
    pd.DataFrame(all_results).to_csv(os.path.join(WORK_DIR, "vividhead_results_table.csv"), index=False)
    payload = {
        "dataset": "Soul-AILab/VividHead (7 languages)",
        "n_train_en": int(len(tr_df)),
        "n_val_en": int(len(val_df)),
        "n_test_by_lang": te_df["lang"].value_counts().to_dict(),
        "test_en_ethnicity": te_df[te_df["lang"] == "en"]["ethnicity"].value_counts().to_dict(),
        "dsr_median_by_lang": dsr_df.groupby("lang")[["v_static_norm", "v_dyn_rms", "v_dsr", "a_dsr", "roi_motion"]].median().round(4).to_dict(),
        "en_dsr_by_ethnicity": en_dsr.groupby("ethnicity")[["v_static_norm", "v_dyn_rms", "v_dsr", "roi_motion"]].median().round(4).to_dict(),
        "results": all_results,
        "total_runtime_min": round((time.time() - T0_GLOBAL) / 60.0, 2),
    }
    with open(os.path.join(WORK_DIR, "vividhead_summary.json"), "w") as f:
        json.dump(payload, f, indent=2)

    # Multi-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5))
    methods = [r["method"] for r in all_results]
    y = np.arange(len(methods))
    ja_frr = [r["frr_en10_ja"] for r in all_results]
    ja_lo = [r["frr_en10_ja"] - r["frr_en10_ja_ci"][0] for r in all_results]
    ja_hi = [r["frr_en10_ja_ci"][1] - r["frr_en10_ja"] for r in all_results]
    axes[0].barh(y, ja_frr, xerr=[ja_lo, ja_hi], color="#c94c38", alpha=0.88, capsize=4)
    axes[0].axvline(10.0, color="#1f4e79", linestyle="--", label="English 10% target")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(methods, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Japanese FRR (%) at 10%-English cutoff")
    axes[0].set_title("A. VividHead Japanese FRR (Lower = Fairer)")
    axes[0].legend(fontsize=8)

    w = 0.35
    axes[1].barh(y - w / 2, [r["swap_auc_en"] for r in all_results], height=w, color="#1f4e79", label="English Swap AUC")
    axes[1].barh(y + w / 2, [r["swap_auc_ja"] for r in all_results], height=w, color="#2a8c6c", label="Japanese Swap AUC")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(methods))
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.7, 1.01)
    axes[1].set_xlabel("Swap AUC (Higher = Better)")
    axes[1].set_title("B. Swapped-Audio Discrimination")
    axes[1].legend(fontsize=8)

    axes[2].barh(y, [r["amp05_drop_sd"] for r in all_results], color="#d49a1a", alpha=0.9)
    axes[2].axvline(0.0, color="#333", linewidth=1)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([""] * len(methods))
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Score Drop at 0.5x Lip Amplitude (English SD)")
    axes[2].set_title("C. Amplitude Sensitivity (0 = Invariant)")
    plt.tight_layout()
    plt.savefig(os.path.join(WORK_DIR, "vividhead_figures.png"), dpi=160)
    plt.close(fig)

    # Plain-English REPORT.md
    dsr_med = dsr_df.groupby("lang")[["v_static_norm", "v_dyn_rms", "v_dsr", "a_dsr", "roi_motion"]].median().round(4)
    lines = [
        "# VividHead 7-Language Experiment: PhaseSync-XAttn & Stacked E2E",
        "",
        f"- Runtime: {payload['total_runtime_min']} min",
        f"- Train (English only): {len(tr_df)} | Val (English): {len(val_df)}",
        f"- Held-out Test: {payload['n_test_by_lang']}",
        f"- Test English Ethnicity counts: {payload['test_en_ethnicity']}",
        "",
        "## 1. Visual DSR Across 7 Languages (Median)",
        "| lang | v_static_norm | v_dyn_rms | v_dsr | a_dsr | roi_motion |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lg, row in dsr_med.iterrows():
        lines.append(f"| {lg} | {row['v_static_norm']:.4f} | {row['v_dyn_rms']:.4f} | {row['v_dsr']:.4f} | {row['a_dsr']:.4f} | {row['roi_motion']:.4f} |")
    lines += [
        "",
        "## 2. Held-Out Results (All Trained Models Saw English Only)",
        "| Method | ja FRR@10%en (95% CI) | en-ja Gap SD | ko/zh/hi/fr/es FRR | Asian-En FRR@W10 | en/ja Swap AUC | en/ja Offset ±1f | 0.5x Drop | ms/clip |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_results:
        others = "/".join(str(r.get(f"frr_en10_{l}", "-")) for l in ["ko", "zh", "hi", "fr", "es"])
        lines.append(
            f"| {r['method']} | {r['frr_en10_ja']}% ({r['frr_en10_ja_ci'][0]} to {r['frr_en10_ja_ci'][1]}) | "
            f"{r['en_ja_gap_sd']} | {others} | {r.get('frr_en_asian_at_en_white10', '-')}% | "
            f"{r['swap_auc_en']} / {r['swap_auc_ja']} | {r['off_acc_en']}% / {r['off_acc_ja']}% | "
            f"{r['amp05_drop_sd']} | {r['ms_per_clip']} |"
        )
    with open(os.path.join(WORK_DIR, "VIVIDHEAD_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log("=== VIVIDHEAD EXPERIMENT COMPLETE ===")


if __name__ == "__main__":
    main()
