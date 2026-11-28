#!/usr/bin/env python3
"""
IndicSync 1,000+ Clip Scale-Up, Joint AmpAtten + Audio PitchAug, PhaseSync-XAttn at Scale,
and Cross-Dataset Zero-Shot Generalization (VividHead <-> TalkVid).

Runs on Kaggle GPU (zero HPC quota). Trains strictly on English clips only.
Evaluates zero-shot on held-out VividHead (7 langs) and TalkVid (5 langs, speaker-disjoint),
with 1,000 speaker-clustered bootstrap CIs, Swap AUC, 1% FAR, and 0.5x amplitude stress test.
"""
import concurrent.futures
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
from collections import Counter

import numpy as np

T0 = time.time()
WORK_DIR = "/kaggle/working"
TMP_DIR = "/kaggle/tmp/indicsync_scale"
SW_DIR = os.path.join(TMP_DIR, "syncnet_python")
VH_RAW = os.path.join(TMP_DIR, "vh_raw")
CROP_DIR = os.path.join(TMP_DIR, "crops")
for d in (WORK_DIR, TMP_DIR, VH_RAW, CROP_DIR):
    os.makedirs(d, exist_ok=True)


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def run_cmd(cmd, cwd=None):
    log("RUN: " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_deps():
    for pkg in ("python_speech_features", "librosa"):
        try:
            __import__(pkg)
        except ImportError:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", pkg])
    if not os.path.exists(SW_DIR):
        run_cmd(["git", "clone", "-q", "https://github.com/joonson/syncnet_python.git", SW_DIR])
        run_cmd(["git", "checkout", "-q", "907c0b5"], cwd=SW_DIR)
    s3fd = os.path.join(SW_DIR, "detectors", "s3fd", "weights", "sfd_face.pth")
    sn = os.path.join(SW_DIR, "data", "syncnet_v2.model")
    os.makedirs(os.path.dirname(s3fd), exist_ok=True)
    os.makedirs(os.path.dirname(sn), exist_ok=True)
    if not os.path.exists(s3fd) or os.path.getsize(s3fd) < 10_000_000:
        run_cmd(["wget", "-q", "-O", s3fd, "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth"])
    if not os.path.exists(sn) or os.path.getsize(sn) < 10_000_000:
        run_cmd(["wget", "-q", "-O", sn, "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model"])
    if SW_DIR not in sys.path:
        sys.path.insert(0, SW_DIR)


ensure_deps()

import cv2
import librosa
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
WIN_SIZE = 2 * VSHIFT + 1
SR = 16000
HF_BASE = "https://huggingface.co/datasets/Soul-AILab/VividHead/resolve/main"
VH_LANG_MAP = {
    "English": "en", "Japanese": "ja", "Korean": "ko",
    "Chinese": "zh", "Hindi": "hi", "French": "fr", "Spanish": "es",
}
VH_LANGS = ["en", "ja", "ko", "zh", "hi", "fr", "es"]
TV_LANGS = ["en", "ja", "hi", "ko", "zh"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Data Loading: Stream 1,100+ VividHead English + 6 non-English + TalkVid
# ---------------------------------------------------------------------------
def stream_vividhead():
    meta_file = os.path.join(TMP_DIR, "vh_metadata.jsonl")
    if not os.path.exists(meta_file):
        log("Downloading VividHead metadata.jsonl...")
        urllib.request.urlretrieve(f"{HF_BASE}/metadata.jsonl", meta_file)
    meta = {}
    with open(meta_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            lg = VH_LANG_MAP.get(r.get("Language", ""))
            if lg:
                cid = os.path.splitext(os.path.basename(r["video_path"]))[0]
                meta[cid] = {
                    "uid": f"vh_{lg}_{cid}", "cid": cid, "lang": lg,
                    "speaker_id": f"vh_{cid}", "dataset": "vividhead",
                    "ethnicity": str(r.get("Ethnicity", "Unknown")),
                    "gender": str(r.get("Gender", "Unknown")),
                }
    quotas = {
        "en_white": 780, "en_asian": 120, "en_other": 200,  # 1,100 English clips
        "ja": 135, "ko": 80, "zh": 80, "hi": 80, "fr": 70, "es": 70,
    }
    got = Counter()
    extracted = {}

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

    t_s = time.time()
    for bidx in range(1, 6):
        if all_done() or (time.time() - t_s) > 600:
            break
        url = f"{HF_BASE}/batch_{bidx}.tar"
        log(f"Streaming {url} | got={dict(got)}")
        pending = {}
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "IndicSyncResearch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tarfile.open(fileobj=resp, mode="r|") as tf:
                seen = 0
                for mem in tf:
                    seen += 1
                    if all_done() or (time.time() - t_s) > 600:
                        break
                    if not mem.isfile():
                        continue
                    cid = os.path.splitext(os.path.basename(mem.name))[0]
                    m = meta.get(cid)
                    if m is None:
                        continue
                    bkt = bucket_of(m)
                    if got[bkt] >= quotas[bkt] and cid not in pending:
                        continue
                    if mem.name.endswith(".mp4"):
                        fo = tf.extractfile(mem)
                        if fo is None:
                            continue
                        vp = os.path.join(VH_RAW, f"{m['uid']}.mp4")
                        with open(vp, "wb") as w:
                            w.write(fo.read())
                        pending[cid] = vp
                    elif mem.name.endswith(".wav") and cid in pending:
                        fo = tf.extractfile(mem)
                        if fo is None:
                            continue
                        ap = os.path.join(VH_RAW, f"{m['uid']}.wav")
                        with open(ap, "wb") as w:
                            w.write(fo.read())
                        rec = dict(m, video_path=pending.pop(cid), audio_path=ap)
                        extracted[cid] = rec
                        got[bkt] += 1
                        if sum(got.values()) % 200 == 0:
                            log(f"  streamed {sum(got.values())} VividHead clips: {dict(got)}")
                    if seen > 80000:
                        break
        except Exception as e:
            log(f"  batch_{bidx} ended: {e}")
    log(f"VividHead streaming done in {time.time() - t_s:.1f}s -> {len(extracted)} clips: {dict(got)}")
    return pd.DataFrame(list(extracted.values()))


def index_talkvid():
    mp4_map, meta_csv = {}, None
    for root, _, files in os.walk("/kaggle/input"):
        for f in files:
            p = os.path.join(root, f)
            if f.endswith(".mp4"):
                mp4_map[os.path.splitext(f)[0]] = p
            elif f.endswith(".csv") and ("manifest" in f or "meta" in f or "clip" in f):
                meta_csv = p
    if not mp4_map or meta_csv is None:
        log("TalkVid input dataset not found; skipping TalkVid.")
        return pd.DataFrame()
    df = pd.read_csv(meta_csv)
    rows = []
    for _, r in df.iterrows():
        uid = str(r.get("uid", r.get("clip_id", "")))
        if uid not in mp4_map:
            continue
        lg = str(r.get("lang", r.get("language", ""))).lower()[:2]
        if lg not in TV_LANGS:
            continue
        rows.append({
            "uid": f"tv_{uid}", "orig_uid": uid, "lang": lg,
            "speaker_id": f"tv_{r.get('speaker_id', r.get('speaker', uid))}",
            "dataset": "talkvid", "ethnicity": str(r.get("ethnicity", "Unknown")),
            "video_path": mp4_map[uid], "audio_path": "",
        })
    tv_df = pd.DataFrame(rows).drop_duplicates("uid").reset_index(drop=True)
    log(f"Indexed TalkVid: {len(tv_df)} clips ({tv_df['lang'].value_counts().to_dict()})")
    return tv_df


# ---------------------------------------------------------------------------
# 2. Face Cropper (S3FD Stride-2)
# ---------------------------------------------------------------------------
DETECTOR = None


def get_detector():
    global DETECTOR
    if DETECTOR is None:
        old = os.getcwd()
        try:
            os.chdir(SW_DIR)
            DETECTOR = S3FD(device="cuda" if torch.cuda.is_available() else "cpu")
        finally:
            os.chdir(old)
    return DETECTOR


def bb_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


def extract_crop_and_audio(uid, video_path, audio_path=""):
    npy_p = os.path.join(CROP_DIR, f"{uid}.npy")
    wav_p = os.path.join(CROP_DIR, f"{uid}.wav")
    if os.path.exists(npy_p) and os.path.exists(wav_p):
        crops = np.load(npy_p)
        return {"uid": uid, "n_frames": int(len(crops))}

    # If no separate wav (TalkVid mp4), extract 16kHz mono wav via ffmpeg
    if not audio_path or not os.path.exists(audio_path):
        tmp_wav = os.path.join(CROP_DIR, f"{uid}_tmp.wav")
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path, "-ac", "1", "-ar", str(SR), tmp_wav],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if r.returncode != 0 or not os.path.exists(tmp_wav):
            return None
        audio_path = tmp_wav
        rm_tmp = True
    else:
        rm_tmp = False

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while len(frames) < 220:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n_fr = len(frames)
    if n_fr < 65 or abs(fps - 25.0) > 1.5:
        if rm_tmp and os.path.exists(audio_path):
            os.remove(audio_path)
        return None

    try:
        sr, au = wavfile.read(audio_path)
    except Exception:
        if rm_tmp and os.path.exists(audio_path):
            os.remove(audio_path)
        return None
    if rm_tmp and os.path.exists(audio_path):
        os.remove(audio_path)
    if au.ndim > 1:
        au = au.mean(axis=1)
    au = au.astype(np.float32)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        au = resample_poly(au, SR // g, int(sr) // g).astype(np.float32)
    au = au[: n_fr * 640]
    if len(au) < 65 * 640:
        return None
    au_i16 = np.clip(au, -32768, 32767).astype(np.int16)

    det = get_detector()
    dets = {}
    for fi in range(0, n_fr, 2):
        rgb = cv2.cvtColor(frames[fi], cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            bbs = det.detect_faces(rgb, conf_th=0.85, scales=[0.5])
        dets[fi] = [b[:4] for b in bbs if b[4] >= 0.85 and min(b[2] - b[0], b[3] - b[1]) >= 40]

    tracks = []
    for fi in sorted(dets):
        used = set()
        for tr in tracks:
            if fi - tr["f"][-1] > 10:
                continue
            best_i, best_j = 0.0, -1
            for j, box in enumerate(dets[fi]):
                if j in used:
                    continue
                iou = bb_iou(tr["b"][-1], box)
                if iou > best_i:
                    best_i, best_j = iou, j
            if best_i >= 0.35:
                tr["f"].append(fi)
                tr["b"].append(dets[fi][best_j])
                used.add(best_j)
        for j, box in enumerate(dets[fi]):
            if j not in used:
                tracks.append({"f": [fi], "b": [box]})
    if not tracks:
        return None
    best = max(tracks, key=lambda t: len(t["f"]) * float(np.median([(b[2] - b[0]) * (b[3] - b[1]) for b in t["b"]])))
    if min(1.0, len(best["f"]) * 2.0 / n_fr) < 0.70 or len(best["f"]) < 25:
        return None

    t_idx = np.array(best["f"], np.float32)
    b_arr = np.array(best["b"], np.float32)
    all_t = np.arange(n_fr, dtype=np.float32)
    bx = np.stack([np.interp(all_t, t_idx, b_arr[:, k]) for k in range(4)], axis=1)
    cx = (bx[:, 0] + bx[:, 2]) * 0.5
    cy = (bx[:, 1] + bx[:, 3]) * 0.5
    bs = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]) * 0.5
    km = min(13, n_fr if n_fr % 2 == 1 else n_fr - 1)
    cx, cy, bs = medfilt(cx, km), medfilt(cy, km), medfilt(bs, km)

    cs = 0.4
    crops = np.empty((n_fr, 224, 224, 3), dtype=np.uint8)
    for fi in range(n_fr):
        s = max(16.0, float(bs[fi]))
        pad = int(math.ceil(s * (1.0 + 2.0 * cs)))
        fp = cv2.copyMakeBorder(frames[fi], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[110, 110, 110])
        my, mx = cy[fi] + pad, cx[fi] + pad
        y1, y2 = max(0, int(my - s)), min(fp.shape[0], int(my + s * (1.0 + 2.0 * cs)))
        x1, x2 = max(0, int(mx - s * (1.0 + cs))), min(fp.shape[1], int(mx + s * (1.0 + cs)))
        crops[fi] = cv2.resize(fp[y1:max(y1 + 4, y2), x1:max(x1 + 4, x2)], (224, 224))

    mf = compute_mfcc(au_i16)
    n_win = min(len(crops), len(au_i16) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    if n_win < 2 * VSHIFT + 12:
        return None
    wavfile.write(wav_p, SR, au_i16)
    np.save(npy_p, crops)
    return {"uid": uid, "n_frames": int(len(crops)), "n_win": int(n_win)}


def compute_mfcc(au_i16):
    return np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au_i16, SR))]).astype(np.float32)


def load_clip_data(uid):
    crops = np.load(os.path.join(CROP_DIR, f"{uid}.npy"))
    _, au = wavfile.read(os.path.join(CROP_DIR, f"{uid}.wav"))
    if au.ndim > 1:
        au = au[:, 0]
    mf = compute_mfcc(au)
    n_win = min(len(crops), len(au) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    return crops, mf, n_win


# ---------------------------------------------------------------------------
# 3. Precompute Pitch-Shifted MFCCs (-4, -2, +2, +4 semitones) for PitchAug
# ---------------------------------------------------------------------------
PITCH_SHIFTS = [-4.0, -2.0, 2.0, 4.0]


def _pitch_worker(uid):
    wav_p = os.path.join(CROP_DIR, f"{uid}.wav")
    _, au = wavfile.read(wav_p)
    if au.ndim > 1:
        au = au[:, 0]
    au_f = au.astype(np.float32) / 32768.0
    out = {}
    for st in PITCH_SHIFTS:
        shifted = librosa.effects.pitch_shift(au_f, sr=SR, n_steps=st, n_fft=512)
        if len(shifted) < len(au_f):
            shifted = np.pad(shifted, (0, len(au_f) - len(shifted)))
        else:
            shifted = shifted[: len(au_f)]
        au_s = np.clip(shifted * 32768.0, -32768, 32767).astype(np.int16)
        out[st] = compute_mfcc(au_s).astype(np.float16)
    return uid, out


def precompute_pitch_mfccs(uids):
    t0 = time.time()
    cache = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for i, (u, d) in enumerate(ex.map(_pitch_worker, uids), 1):
            cache[u] = d
            if i % 250 == 0 or i == len(uids):
                log(f"  pitch-shifted MFCCs: {i}/{len(uids)} ({time.time() - t0:.1f}s)")
    return cache


# ---------------------------------------------------------------------------
# 4. SyncNet, Curves, PhaseSync-Lite, PhaseSync-XAttn, E2E Training
# ---------------------------------------------------------------------------
def load_stock_syncnet():
    m = SyncNetS(num_layers_in_fc_layers=1024).to(DEVICE)
    sd = torch.load(os.path.join(SW_DIR, "data", "syncnet_v2.model"), map_location=DEVICE, weights_only=False)
    m.load_state_dict({k.replace("__S__.", ""): v for k, v in sd.items() if k.replace("__S__.", "") in m.state_dict()}, strict=True)
    m.eval()
    return m


@torch.no_grad()
def extract_embs(model, crops, mf, n_win, batch_size=64, amp_alpha=1.0):
    fr = crops[: n_win + 4].astype(np.float32)
    if amp_alpha < 0.999:
        mu = fr.mean(axis=0, keepdims=True)
        fr = np.clip(mu + amp_alpha * (fr - mu), 0.0, 255.0)
    im_t = torch.from_numpy(fr.transpose(3, 0, 1, 2)).to(DEVICE)
    cc_t = torch.from_numpy(mf).unsqueeze(0).unsqueeze(0).to(DEVICE)
    vl, al = [], []
    for i in range(0, n_win, batch_size):
        j = min(n_win, i + batch_size)
        vb = torch.stack([im_t[:, k:k + 5] for k in range(i, j)], dim=0)
        ab = torch.stack([cc_t[0, :, :, k * 4:k * 4 + 20] for k in range(i, j)], dim=0)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            vf = model.forward_lip(vb)
            af = model.forward_aud(ab)
        vl.append(vf.float().cpu())
        al.append(af.float().cpu())
    return torch.cat(vl).numpy().astype(np.float16), torch.cat(al).numpy().astype(np.float16)


def curve_l2(v, a):
    T = min(len(v), len(a))
    vt, at = torch.from_numpy(v[:T].astype(np.float32)), torch.from_numpy(a[:T].astype(np.float32))
    aw = F.pad(at, (0, 0, VSHIFT, VSHIFT)).unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
    d = torch.norm(vt.unsqueeze(1) - aw, p=2, dim=-1).mean(0).numpy()
    i = int(np.argmin(d))
    return float(np.median(d) - d[i]), int(VSHIFT - i)


def curve_delta_cos(v, a):
    T = min(len(v), len(a))
    dv = v[:T].astype(np.float32)
    da = a[:T].astype(np.float32)
    dv = dv - dv.mean(0, keepdims=True)
    da = da - da.mean(0, keepdims=True)
    dv = dv / (np.linalg.norm(dv, axis=1, keepdims=True) + 1e-6)
    da = da / (np.linalg.norm(da, axis=1, keepdims=True) + 1e-6)
    vt, at = torch.from_numpy(dv), torch.from_numpy(da)
    aw = F.pad(at, (0, 0, VSHIFT, VSHIFT)).unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
    d = (1.0 - (vt.unsqueeze(1) * aw).sum(-1)).mean(0).numpy()
    i = int(np.argmin(d))
    return float(np.median(d) - d[i]), int(VSHIFT - i)


class DilatedTempBlock(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, 5, padding=2 * dilation, dilation=dilation, groups=dim)
        self.pw = nn.Conv1d(dim, dim, 1)
        self.norm = nn.GroupNorm(8, dim)

    def forward(self, x):
        return x + self.pw(F.gelu(self.norm(self.dw(x))))


def prep_temporal_stream(x, amp_aug=False):
    dyn = x - x.mean(dim=1, keepdim=True)
    if amp_aug:
        scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.3, 2.0)
        dyn = dyn * scale + 0.03 * torch.randn_like(dyn) * dyn.std(dim=1, keepdim=True)
    z = dyn / torch.sqrt((dyn ** 2).mean(dim=1, keepdim=True) + 1e-5)
    dz = torch.zeros_like(z)
    dz[:, 1:] = z[:, 1:] - z[:, :-1]
    dz[:, 0] = dz[:, 1]
    dz = dz / torch.sqrt((dz ** 2).mean(dim=1, keepdim=True) + 1e-5)
    return torch.cat([z, dz], dim=-1).transpose(1, 2)


class PhaseSyncLite(nn.Module):
    def __init__(self, in_dim=1024, hid_dim=192):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_blocks = nn.Sequential(*[DilatedTempBlock(hid_dim, d) for d in (1, 2, 4)])
        self.a_blocks = nn.Sequential(*[DilatedTempBlock(hid_dim, d) for d in (1, 2, 4)])
        self.v_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.a_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

    def encode(self, v, a, amp_aug=False):
        zv = F.normalize(self.v_head(self.v_blocks(self.v_proj(prep_temporal_stream(v, amp_aug)))).transpose(1, 2), dim=-1)
        za = F.normalize(self.a_head(self.a_blocks(self.a_proj(prep_temporal_stream(a, False)))).transpose(1, 2), dim=-1)
        return zv, za, None

    @torch.no_grad()
    def score_clip(self, v_np, a_np):
        T = min(len(v_np), len(a_np))
        vt = torch.from_numpy(v_np[:T].astype(np.float32)).unsqueeze(0).to(DEVICE)
        at = torch.from_numpy(a_np[:T].astype(np.float32)).unsqueeze(0).to(DEVICE)
        zv, za, _ = self.encode(vt, at, False)
        aw = F.pad(za[0], (0, 0, VSHIFT, VSHIFT)).unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
        sim = (zv[0].unsqueeze(1) * aw).sum(-1).mean(0).cpu().numpy()
        i = int(np.argmax(sim))
        return float(sim[i] - np.median(sim)), int(VSHIFT - i)


class PhaseSyncXAttn(nn.Module):
    def __init__(self, in_dim=1024, hid_dim=192, n_heads=4):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_conv = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2))
        self.a_conv = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2))
        enc = lambda: nn.TransformerEncoder(
            nn.TransformerEncoderLayer(hid_dim, n_heads, hid_dim * 2, 0.1, "gelu", batch_first=True, norm_first=True),
            num_layers=2,
        )
        self.v_tf, self.a_tf = enc(), enc()
        self.v_head, self.a_head = nn.Linear(hid_dim, hid_dim), nn.Linear(hid_dim, hid_dim)
        self.gate = nn.Sequential(nn.Linear(hid_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

    def encode(self, v, a, amp_aug=False):
        hv = self.v_tf(self.v_conv(self.v_proj(prep_temporal_stream(v, amp_aug))).transpose(1, 2))
        ha = self.a_tf(self.a_conv(self.a_proj(prep_temporal_stream(a, False))).transpose(1, 2))
        return F.normalize(self.v_head(hv), dim=-1), F.normalize(self.a_head(ha), dim=-1), self.gate(hv).squeeze(-1)

    @torch.no_grad()
    def score_clip(self, v_np, a_np):
        T = min(len(v_np), len(a_np))
        vt = torch.from_numpy(v_np[:T].astype(np.float32)).unsqueeze(0).to(DEVICE)
        at = torch.from_numpy(a_np[:T].astype(np.float32)).unsqueeze(0).to(DEVICE)
        zv, za, g = self.encode(vt, at, False)
        w = torch.softmax(g[0], 0).unsqueeze(1)
        aw = F.pad(za[0], (0, 0, VSHIFT, VSHIFT)).unfold(0, WIN_SIZE, 1).permute(0, 2, 1)
        sim = ((zv[0].unsqueeze(1) * aw).sum(-1) * w).sum(0).cpu().numpy()
        i = int(np.argmax(sim))
        return float(sim[i] - np.median(sim)), int(VSHIFT - i)


def train_adapter(cls, tr_uids, va_uids, emb, seed, epochs=40):
    seed_everything(seed)
    model = cls(1024, 192).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    seg_len, need = 50, 50 + 2 * VSHIFT
    tr = [u for u in tr_uids if u in emb and min(len(emb[u][0]), len(emb[u][1])) >= need]
    va = [u for u in va_uids if u in emb and min(len(emb[u][0]), len(emb[u][1])) >= 2 * VSHIFT + 10]
    rng = np.random.default_rng(seed)
    best, best_st = -1e9, None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), 32):
            ids = [tr[i] for i in order[s:s + 32]]
            if len(ids) < 4:
                continue
            vb, ab = [], []
            for u in ids:
                vf, af = emb[u]
                T = min(len(vf), len(af))
                t0 = int(rng.integers(0, T - need + 1))
                vb.append(vf[t0:t0 + need].astype(np.float32))
                ab.append(af[t0:t0 + need].astype(np.float32))
            vt, at = torch.from_numpy(np.stack(vb)).to(DEVICE), torch.from_numpy(np.stack(ab)).to(DEVICE)
            zv, za, g = model.encode(vt, at, True)
            zv_c = zv[:, VSHIFT:VSHIFT + seg_len]
            aw = za.unfold(1, WIN_SIZE, 1).permute(0, 1, 3, 2)
            tau = torch.clamp(model.log_tau.exp(), 0.02, 0.5)
            sim_all = (zv_c.unsqueeze(2) * aw).sum(-1)
            tgt = torch.full((sim_all.size(0) * seg_len,), VSHIFT, dtype=torch.long, device=DEVICE)
            loss_off = F.cross_entropy((sim_all / tau).reshape(-1, WIN_SIZE), tgt)
            za_c = za[:, VSHIFT:VSHIFT + seg_len]
            if g is not None:
                w = torch.softmax(g[:, VSHIFT:VSHIFT + seg_len], 1)
                sim_clip = (sim_all * w.unsqueeze(-1)).sum(1)
                loss_off = 0.6 * loss_off + 0.4 * F.cross_entropy(
                    sim_clip / tau, torch.full((sim_clip.size(0),), VSHIFT, dtype=torch.long, device=DEVICE))
                sim_mat = torch.einsum("blh,mlh,bl->bm", zv_c, za_c, w) / tau
            else:
                sim_mat = torch.einsum("blh,mlh->bm", zv_c, za_c) / (seg_len * tau)
            tsw = torch.arange(sim_mat.size(0), device=DEVICE)
            loss = loss_off + 0.25 * (F.cross_entropy(sim_mat, tsw) + F.cross_entropy(sim_mat.T, tsw))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            pos, neg, hit = [], [], []
            for i, u in enumerate(va):
                c, o = model.score_clip(*emb[u])
                pos.append(c)
                hit.append(abs(o) <= 1)
                neg.append(model.score_clip(emb[u][0], emb[va[(i + 1) % len(va)]][1])[0])
            m = roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg) + 0.5 * float(np.mean(hit))
            if m > best:
                best, best_st = m, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    model.eval()
    return model


def train_e2e_backbone(tr_uids, va_uids, seed, use_pitch=False, pitch_cache=None, epochs=4):
    seed_everything(seed)
    bb = load_stock_syncnet()
    log_tau = nn.Parameter(torch.tensor(math.log(0.10), device=DEVICE))
    opt = torch.optim.AdamW([
        {"params": bb.parameters(), "lr": 3e-5, "weight_decay": 1e-4},
        {"params": [log_tau], "lr": 5e-4, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    L_win, batch_clips = 10, 4
    rng = np.random.default_rng(seed)
    val_raw = {u: load_clip_data(u) for u in va_uids}
    best_val, best_st = -1e9, None
    tag = "AmpAtten+PitchAug" if use_pitch else "AmpAtten"

    for ep in range(epochs):
        bb.train()
        for m in bb.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()
        order = rng.permutation(len(tr_uids))
        ep_loss, n_st = 0.0, 0
        for s in range(0, len(order), batch_clips):
            b_uids = [tr_uids[i] for i in order[s:s + batch_clips]]
            if len(b_uids) < 2:
                continue
            v_wins, a_wins = [], []
            for u in b_uids:
                crops, mf, nw = load_clip_data(u)
                if nw < L_win + 2 * VSHIFT:
                    continue
                if use_pitch and pitch_cache and u in pitch_cache and rng.random() < 0.70:
                    st_choice = float(rng.choice(PITCH_SHIFTS))
                    mf_p = pitch_cache[u][st_choice].astype(np.float32)
                    nw_p = min(nw, (mf_p.shape[1] - 20) // 4 + 1 - 4)
                    if nw_p >= L_win + 2 * VSHIFT:
                        mf, nw = mf_p, nw_p
                t0 = int(rng.integers(VSHIFT, nw - L_win - VSHIFT + 1))
                fr = crops[: nw + 4].astype(np.float32)
                if rng.random() < 0.70:
                    alpha = float(rng.uniform(0.35, 1.0))
                    mu = fr.mean(0, keepdims=True)
                    fr = np.clip(mu + alpha * (fr - mu), 0.0, 255.0)
                im = torch.from_numpy(fr.transpose(3, 0, 1, 2)).to(DEVICE)
                v_wins.append(torch.stack([im[:, t:t + 5] for t in range(t0, t0 + L_win)], dim=0))
                cc = torch.from_numpy(mf).unsqueeze(0).to(DEVICE)
                a0 = t0 - VSHIFT
                a_wins.append(torch.stack([cc[:, :, k * 4:k * 4 + 20] for k in range(a0, a0 + L_win + 2 * VSHIFT)], dim=0))
            B = len(v_wins)
            if B < 2:
                continue
            vb, ab = torch.cat(v_wins, 0), torch.cat(a_wins, 0)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
                vf = F.normalize(bb.forward_lip(vb), dim=-1).view(B, L_win, -1)
                af = F.normalize(bb.forward_aud(ab), dim=-1).view(B, L_win + 2 * VSHIFT, -1)
                au = af.unfold(1, WIN_SIZE, 1).permute(0, 1, 3, 2)
                tau = torch.clamp(log_tau.exp(), 0.02, 0.5)
                logits = (vf.unsqueeze(2) * au).sum(-1) / tau
                tgt = torch.full((B * L_win,), VSHIFT, dtype=torch.long, device=DEVICE)
                loss_off = F.cross_entropy(logits.reshape(-1, WIN_SIZE), tgt)
                af_c = af[:, VSHIFT:VSHIFT + L_win]
                sim_mat = torch.einsum("bld,mld->bm", vf, af_c) / (L_win * tau)
                tsw = torch.arange(B, device=DEVICE)
                loss = loss_off + 0.25 * (F.cross_entropy(sim_mat, tsw) + F.cross_entropy(sim_mat.T, tsw))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(bb.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            n_st += 1
        sched.step()
        bb.eval()
        ve = {u: extract_embs(bb, cr, mf, nw) for u, (cr, mf, nw) in val_raw.items()}
        vl = list(ve.keys())
        pos, neg, hit = [], [], []
        for i, u in enumerate(vl):
            c, o = curve_delta_cos(*ve[u])
            pos.append(c)
            hit.append(abs(o) <= 1)
            neg.append(curve_delta_cos(ve[u][0], ve[vl[(i + 1) % len(vl)]][1])[0])
        auc = roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg)
        acc = float(np.mean(hit))
        log(f"  [E2E-{tag} s={seed}] ep={ep+1}/{epochs} loss={ep_loss/max(1,n_st):.3f} val_auc={auc:.3f} val_acc={acc:.3f}")
        if auc + 0.5 * acc > best_val:
            best_val = auc + 0.5 * acc
            best_st = {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}
    bb.load_state_dict(best_st)
    bb.eval()
    return bb


# ---------------------------------------------------------------------------
# 5. Speaker-Clustered Bootstrap Evaluation
# ---------------------------------------------------------------------------
def swap_partners(df):
    out = {}
    for _, sub in df.groupby(["dataset", "lang"]):
        sub = sub.sort_values("uid").reset_index(drop=True)
        n = len(sub)
        for i, r in sub.iterrows():
            for k in range(1, n):
                c = sub.iloc[(i + k) % n]
                if c["speaker_id"] != r["speaker_id"]:
                    out[r["uid"]] = c["uid"]
                    break
    return out


def eval_split(name, dataset_name, df, langs, n_boot=1000):
    df = df.reset_index(drop=True)
    groups = list(df.groupby("speaker_id").indices.values())
    rng = np.random.default_rng(123)
    draws = [rng.integers(0, len(groups), len(groups)) for _ in range(n_boot)]

    def boot(fn):
        pt = fn(df)
        vals = []
        for d in draws:
            v = fn(df.iloc[np.concatenate([groups[i] for i in d])])
            if np.isfinite(v):
                vals.append(v)
        lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
        return float(pt), [float(lo), float(hi)]

    out = {"method": name, "eval_dataset": dataset_name, "n_test": int(len(df)), "n_speakers": int(len(groups))}

    def gap(d):
        en = d.loc[d["lang"] == "en", "score_pos"].values
        ja = d.loc[d["lang"] == "ja", "score_pos"].values
        return (en.mean() - ja.mean()) / (en.std(ddof=1) + 1e-8) if len(en) >= 5 and len(ja) >= 5 else np.nan

    out["en_ja_gap_sd"], out["en_ja_gap_ci"] = boot(gap)
    for lg in langs:
        sub = df[df["lang"] == lg]
        if len(sub) < 5:
            continue
        def _frr(d, l=lg):
            en = d.loc[d["lang"] == "en", "score_pos"].values
            x = d.loc[d["lang"] == l, "score_pos"].values
            return 100.0 * float(np.mean(x < np.percentile(en, 10.0))) if len(en) >= 5 and len(x) >= 3 else np.nan
        out[f"frr_en10_{lg}"], out[f"frr_en10_{lg}_ci"] = boot(_frr)
        y = [1] * len(sub) + [0] * len(sub)
        out[f"swap_auc_{lg}"] = round(float(roc_auc_score(y, list(sub["score_pos"]) + list(sub["score_swap"]))), 3)
        out[f"off_acc_{lg}"] = round(100.0 * float(np.mean(np.abs(sub["offset_pos"].values) <= 1)), 1)
    for lg in ("en", "ja"):
        def _far(d, l=lg):
            sw = d["score_swap"].values
            x = d.loc[d["lang"] == l, "score_pos"].values
            return 100.0 * float(np.mean(x < np.percentile(sw, 99.0))) if len(sw) >= 10 and len(x) >= 3 else np.nan
        out[f"frr_far1_{lg}"], out[f"frr_far1_{lg}_ci"] = boot(_far)
    en = df[df["lang"] == "en"]
    sd = en["score_pos"].std(ddof=1) + 1e-8
    if en["score_amp05"].notna().sum() > 5:
        out["amp05_drop_sd"] = round(float(((en["score_pos"] - en["score_amp05"]) / sd).mean()), 3)
    eth = en["ethnicity"].astype(str).str.lower()
    w, a = en[eth.str.contains("white")], en[eth.str.contains("asian")]
    if len(w) >= 10 and len(a) >= 10:
        out["frr_en_asian_at_white10"] = round(100.0 * float(np.mean(a["score_pos"].values < np.percentile(w["score_pos"].values, 10.0))), 1)
    return out


def build_scores(te_df, partners, fn, emb, emb05):
    recs = []
    for _, r in te_df.iterrows():
        u = r["uid"]
        if u not in emb or u not in partners or partners[u] not in emb:
            continue
        v, a = emb[u]
        cp, op = fn(v, a)
        cs, _ = fn(v, emb[partners[u]][1])
        c05 = fn(emb05[u], a)[0] if u in emb05 else np.nan
        recs.append({
            "uid": u, "lang": r["lang"], "speaker_id": r["speaker_id"], "ethnicity": r["ethnicity"],
            "score_pos": cp, "offset_pos": op, "score_swap": cs, "score_amp05": c05,
        })
    return pd.DataFrame(recs)


def pool_seeds(dfs):
    m = dfs[0].copy()
    for c in ("score_pos", "score_swap", "score_amp05"):
        m[c] = np.mean([d[c].values for d in dfs], axis=0)
    m["offset_pos"] = np.median([d["offset_pos"].values for d in dfs], axis=0).astype(int)
    return m


# ---------------------------------------------------------------------------
# 6. Main Pipeline
# ---------------------------------------------------------------------------
def main():
    vh_raw = stream_vividhead()
    tv_raw = index_talkvid()
    assert len(vh_raw) >= 400, f"Too few VividHead clips: {len(vh_raw)}"

    # 3-CLIP SMOKE TEST
    log("=== 3-CLIP SMOKE TEST ===")
    stock_sn = load_stock_syncnet()
    ok = 0
    for _, r in vh_raw.head(6).iterrows():
        m = extract_crop_and_audio(r["uid"], r["video_path"], r["audio_path"])
        if m:
            cr, mf, nw = load_clip_data(m["uid"])
            vf, af = extract_embs(stock_sn, cr, mf, nw)
            assert np.isfinite(curve_l2(vf, af)[0]) and np.isfinite(curve_delta_cos(vf, af)[0])
            ok += 1
        if ok == 3:
            break
    assert ok == 3
    log("SMOKE TEST PASSED (3/3 clips).")

    # Crop all VividHead + TalkVid clips
    all_raw = pd.concat([vh_raw, tv_raw], ignore_index=True) if len(tv_raw) else vh_raw
    log(f"=== CROPPING {len(all_raw)} CLIPS (VividHead={len(vh_raw)}, TalkVid={len(tv_raw)}) ===")
    kept = []
    for idx, r in all_raw.iterrows():
        m = extract_crop_and_audio(r["uid"], r["video_path"], r["audio_path"])
        if m:
            kept.append({**r.to_dict(), **m})
        if (idx + 1) % 200 == 0 or (idx + 1) == len(all_raw):
            log(f"  cropped {idx+1}/{len(all_raw)} -> valid={len(kept)}")
    valid_df = pd.DataFrame(kept)
    shutil.rmtree(VH_RAW, ignore_errors=True)

    # Splits: VividHead (English train/val + 7-lang test) & TalkVid (speaker-disjoint English train/val + 5-lang test)
    vh = valid_df[valid_df["dataset"] == "vividhead"].reset_index(drop=True)
    vh_en = vh[vh["lang"] == "en"].sample(frac=1.0, random_state=42).reset_index(drop=True)
    vh_ea = vh_en[vh_en["ethnicity"].str.lower().str.contains("asian")]
    vh_ew = vh_en[vh_en["ethnicity"].str.lower().str.contains("white")]
    vh_te_en_u = set(vh_ea.head(50)["uid"]) | set(vh_ew.head(55)["uid"])
    vh_rem_en = vh_en[~vh_en["uid"].isin(vh_te_en_u)].reset_index(drop=True)
    vh_va = vh_rem_en.iloc[:40].reset_index(drop=True)
    vh_tr = vh_rem_en.iloc[40:].reset_index(drop=True)
    vh_te = pd.concat([vh_en[vh_en["uid"].isin(vh_te_en_u)], vh[vh["lang"] != "en"]], ignore_index=True)

    tv = valid_df[valid_df["dataset"] == "talkvid"].reset_index(drop=True)
    tv_tr, tv_va, tv_te = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if len(tv) > 100:
        rng = np.random.default_rng(42)
        te_parts, te_spks = [], set()
        for lg in TV_LANGS:
            sub = tv[tv["lang"] == lg]
            spks = sorted(sub["speaker_id"].unique().tolist())
            rng.shuffle(spks)
            if lg == "en":
                pick_s, cnt = [], 0
                for sp in spks:
                    c = (sub["speaker_id"] == sp).sum()
                    if cnt < 75:
                        pick_s.append(sp)
                        cnt += c
                te_spks.update(pick_s)
                te_parts.append(sub[sub["speaker_id"].isin(pick_s)])
            else:
                te_spks.update(spks)
                te_parts.append(sub)
        tv_te = pd.concat(te_parts, ignore_index=True)
        tv_en_rem = tv[(tv["lang"] == "en") & (~tv["speaker_id"].isin(te_spks))]
        en_spks = sorted(tv_en_rem["speaker_id"].unique().tolist())
        rng.shuffle(en_spks)
        va_spks = set(en_spks[:25])
        tr_spks = set(en_spks[25:])
        tv_va = tv_en_rem[tv_en_rem["speaker_id"].isin(va_spks)].reset_index(drop=True)
        tv_tr = tv_en_rem[tv_en_rem["speaker_id"].isin(tr_spks)].reset_index(drop=True)
        assert set(tv_tr["speaker_id"]).isdisjoint(set(tv_te["speaker_id"]))

    log(f"VividHead -> train(en)={len(vh_tr)} val(en)={len(vh_va)} test={len(vh_te)} ({vh_te['lang'].value_counts().to_dict()})")
    if len(tv):
        log(f"TalkVid   -> train(en)={len(tv_tr)} val(en)={len(tv_va)} test={len(tv_te)} ({tv_te['lang'].value_counts().to_dict()})")

    # Extract Stock SyncNet embeddings for all valid clips (+ 0.5x on test English)
    log("=== EXTRACTING STOCK SYNCNET EMBEDDINGS ===")
    emb_stock, emb05_stock = {}, {}
    te_en_set = set(vh_te[vh_te["lang"] == "en"]["uid"]) | (set(tv_te[tv_te["lang"] == "en"]["uid"]) if len(tv_te) else set())
    for i, (_, r) in enumerate(valid_df.iterrows(), 1):
        u = r["uid"]
        cr, mf, nw = load_clip_data(u)
        emb_stock[u] = extract_embs(stock_sn, cr, mf, nw, amp_alpha=1.0)
        if u in te_en_set:
            emb05_stock[u] = extract_embs(stock_sn, cr, mf, nw, amp_alpha=0.5)[0]
        if i % 300 == 0 or i == len(valid_df):
            log(f"  embedded {i}/{len(valid_df)}")

    vh_partners = swap_partners(vh_te)
    tv_partners = swap_partners(tv_te) if len(tv_te) else {}
    results = []

    def record(name, fn, e_dict, e05_dict, eval_vh=True, eval_tv=True):
        if eval_vh:
            r = eval_split(name, "VividHead", build_scores(vh_te, vh_partners, fn, e_dict, e05_dict), VH_LANGS)
            results.append(r)
            log(f"  [VH] {name:46s} | ja FRR={r['frr_en10_ja']:.1f}% ({r['frr_en10_ja_ci'][0]:.1f}-{r['frr_en10_ja_ci'][1]:.1f}) | gap={r['en_ja_gap_sd']:.2f} | AUC={r['swap_auc_en']}/{r['swap_auc_ja']} | FAR1ja={r['frr_far1_ja']:.1f}%")
        if eval_tv and len(tv_te):
            r = eval_split(name, "TalkVid", build_scores(tv_te, tv_partners, fn, e_dict, e05_dict), TV_LANGS)
            results.append(r)
            log(f"  [TV] {name:46s} | ja FRR={r['frr_en10_ja']:.1f}% ({r['frr_en10_ja_ci'][0]:.1f}-{r['frr_en10_ja_ci'][1]:.1f}) | gap={r['en_ja_gap_sd']:.2f} | AUC={r['swap_auc_en']}/{r['swap_auc_ja']} | FAR1ja={r['frr_far1_ja']:.1f}%")

    # 1. Baselines
    record("Stock SyncNet v2 (LSE-C)", curve_l2, emb_stock, emb05_stock)
    record("Delta-Cosine (Zero-Train)", curve_delta_cos, emb_stock, emb05_stock)

    # 2. Scaled Frozen Adapters on VividHead 1,000+ English clips -> In-Domain (VH) & Cross-Dataset (TV)
    vh_tr_u, vh_va_u = vh_tr["uid"].tolist(), vh_va["uid"].tolist()
    for label, cls in [("PhaseSync-Lite (VH 900+ en, 3s)", PhaseSyncLite), ("PhaseSync-XAttn (VH 900+ en, 3s)", PhaseSyncXAttn)]:
        log(f"=== TRAINING {label} ===")
        vh_dfs, tv_dfs = [], []
        for s in (0, 1, 2):
            m = train_adapter(cls, vh_tr_u, vh_va_u, emb_stock, seed=s)
            vh_dfs.append(build_scores(vh_te, vh_partners, lambda v, a, m=m: m.score_clip(v, a), emb_stock, emb05_stock))
            if len(tv_te):
                tv_dfs.append(build_scores(tv_te, tv_partners, lambda v, a, m=m: m.score_clip(v, a), emb_stock, emb05_stock))
        r = eval_split(label, "VividHead", pool_seeds(vh_dfs), VH_LANGS)
        results.append(r)
        log(f"  [VH] {label:46s} | ja FRR={r['frr_en10_ja']:.1f}% | gap={r['en_ja_gap_sd']:.2f} | FAR1ja={r['frr_far1_ja']:.1f}%")
        if tv_dfs:
            r = eval_split(label + " [Cross->TV]", "TalkVid", pool_seeds(tv_dfs), TV_LANGS)
            results.append(r)
            log(f"  [TV] {label+' [Cross->TV]':46s} | ja FRR={r['frr_en10_ja']:.1f}% | gap={r['en_ja_gap_sd']:.2f} | FAR1ja={r['frr_far1_ja']:.1f}%")

    # 3. Cross-Dataset Reverse: Train on TalkVid English -> Test Zero-Shot on VividHead
    if len(tv_tr) >= 80:
        log("=== CROSS-DATASET: Train TalkVid English -> Test VividHead ===")
        tv_tr_u, tv_va_u = tv_tr["uid"].tolist(), tv_va["uid"].tolist()
        vh_dfs, tv_dfs = [], []
        for s in (0, 1, 2):
            m = train_adapter(PhaseSyncLite, tv_tr_u, tv_va_u, emb_stock, seed=s)
            vh_dfs.append(build_scores(vh_te, vh_partners, lambda v, a, m=m: m.score_clip(v, a), emb_stock, emb05_stock))
            tv_dfs.append(build_scores(tv_te, tv_partners, lambda v, a, m=m: m.score_clip(v, a), emb_stock, emb05_stock))
        r = eval_split("PhaseSync-Lite (TV en) [Cross->VH]", "VividHead", pool_seeds(vh_dfs), VH_LANGS)
        results.append(r)
        log(f"  [VH] Cross TV->VH ja FRR={r['frr_en10_ja']:.1f}% | gap={r['en_ja_gap_sd']:.2f}")
        r = eval_split("PhaseSync-Lite (TV en) [In->TV]", "TalkVid", pool_seeds(tv_dfs), TV_LANGS)
        results.append(r)
        log(f"  [TV] In TV->TV    ja FRR={r['frr_en10_ja']:.1f}% | gap={r['en_ja_gap_sd']:.2f}")

    # 4. Precompute Pitch-Shifted MFCCs for Combined 1,000+ English Pool (VH + TV English train)
    comb_tr_u = vh_tr_u + (tv_tr["uid"].tolist() if len(tv_tr) else [])
    comb_va_u = vh_va_u + (tv_va["uid"].tolist() if len(tv_va) else [])
    log(f"=== PRECOMPUTING PITCH-SHIFTED MFCCS FOR {len(comb_tr_u)} ENGLISH TRAIN CLIPS ===")
    pitch_cache = precompute_pitch_mfccs(comb_tr_u)

    # 5. E2E-AmpAtten vs E2E-(AmpAtten + PitchAug) at 1,000+ English clips (3 seeds each)
    for use_pitch, tag in [(False, "E2E-AmpAtten (1000+ en)"), (True, "E2E-AmpAtten+PitchAug (1000+ en)")]:
        log(f"=== TRAINING {tag} (3 seeds) ===")
        dcos_vh, dcos_tv = [], []
        ps_vh, ps_tv = [], []
        xa_vh, xa_tv = [], []
        for s in (0, 1, 2):
            bb = train_e2e_backbone(comb_tr_u, comb_va_u, seed=s, use_pitch=use_pitch, pitch_cache=pitch_cache, epochs=4)
            ft_emb, ft05 = {}, {}
            for _, r in valid_df.iterrows():
                u = r["uid"]
                cr, mf, nw = load_clip_data(u)
                ft_emb[u] = extract_embs(bb, cr, mf, nw, amp_alpha=1.0)
                if u in te_en_set:
                    ft05[u] = extract_embs(bb, cr, mf, nw, amp_alpha=0.5)[0]
            dcos_vh.append(build_scores(vh_te, vh_partners, curve_delta_cos, ft_emb, ft05))
            if len(tv_te):
                dcos_tv.append(build_scores(tv_te, tv_partners, curve_delta_cos, ft_emb, ft05))

            m_ps = train_adapter(PhaseSyncLite, comb_tr_u, comb_va_u, ft_emb, seed=s)
            ps_vh.append(build_scores(vh_te, vh_partners, lambda v, a, m=m_ps: m.score_clip(v, a), ft_emb, ft05))
            if len(tv_te):
                ps_tv.append(build_scores(tv_te, tv_partners, lambda v, a, m=m_ps: m.score_clip(v, a), ft_emb, ft05))

            m_xa = train_adapter(PhaseSyncXAttn, comb_tr_u, comb_va_u, ft_emb, seed=s)
            xa_vh.append(build_scores(vh_te, vh_partners, lambda v, a, m=m_xa: m.score_clip(v, a), ft_emb, ft05))
            if len(tv_te):
                xa_tv.append(build_scores(tv_te, tv_partners, lambda v, a, m=m_xa: m.score_clip(v, a), ft_emb, ft05))
            del bb, ft_emb, ft05
            torch.cuda.empty_cache()

        for sub_name, v_l, t_l in [
            (f"{tag} + Delta-Cos", dcos_vh, dcos_tv),
            (f"{tag} + PhaseSync-Lite", ps_vh, ps_tv),
            (f"{tag} + PhaseSync-XAttn", xa_vh, xa_tv),
        ]:
            r = eval_split(sub_name, "VividHead", pool_seeds(v_l), VH_LANGS)
            results.append(r)
            log(f"  [VH] {sub_name:46s} | ja FRR={r['frr_en10_ja']:.1f}% ({r['frr_en10_ja_ci'][0]:.1f}-{r['frr_en10_ja_ci'][1]:.1f}) | gap={r['en_ja_gap_sd']:.2f} | FAR1ja={r['frr_far1_ja']:.1f}%")
            if t_l:
                r = eval_split(sub_name, "TalkVid", pool_seeds(t_l), TV_LANGS)
                results.append(r)
                log(f"  [TV] {sub_name:46s} | ja FRR={r['frr_en10_ja']:.1f}% ({r['frr_en10_ja_ci'][0]:.1f}-{r['frr_en10_ja_ci'][1]:.1f}) | gap={r['en_ja_gap_sd']:.2f} | FAR1ja={r['frr_far1_ja']:.1f}%")

    # Save outputs
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(WORK_DIR, "scale_results_table.csv"), index=False)
    payload = {
        "n_train_en_combined": len(comb_tr_u),
        "n_train_en_vh": len(vh_tr_u),
        "n_train_en_tv": len(tv_tr),
        "n_test_vh": vh_te["lang"].value_counts().to_dict(),
        "n_test_tv": tv_te["lang"].value_counts().to_dict() if len(tv_te) else {},
        "runtime_min": round((time.time() - T0) / 60.0, 2),
        "results": results,
    }
    with open(os.path.join(WORK_DIR, "scale_summary.json"), "w") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "# 1,000+ Clip Scale-Up: AmpAtten + PitchAug, PhaseSync-XAttn, and Cross-Dataset",
        "",
        f"- Combined English training pool: {len(comb_tr_u)} clips (VividHead {len(vh_tr_u)} + TalkVid {len(tv_tr)}). Zero non-English training clips.",
        f"- Runtime: {payload['runtime_min']} min. CIs: 95% speaker-clustered bootstrap (1,000 resamples).",
        "",
        "| Eval | Method | ja FRR@10%en (95% CI) | en-ja Gap SD | en/ja Swap AUC | ja FRR@1%FAR | 0.5x Drop |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['eval_dataset']} | {r['method']} | {r['frr_en10_ja']:.1f}% ({r['frr_en10_ja_ci'][0]:.1f} to {r['frr_en10_ja_ci'][1]:.1f}) | "
            f"{r['en_ja_gap_sd']:.2f} ({r['en_ja_gap_ci'][0]:.2f} to {r['en_ja_gap_ci'][1]:.2f}) | "
            f"{r['swap_auc_en']}/{r['swap_auc_ja']} | {r['frr_far1_ja']:.1f}% | {r.get('amp05_drop_sd', '-')} |"
        )
    with open(os.path.join(WORK_DIR, "SCALE_REPORT.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"=== COMPLETE in {payload['runtime_min']} min ===")


if __name__ == "__main__":
    main()
