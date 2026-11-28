#!/usr/bin/env python3
"""Diagnostic B: VividHead 7-Language + Ethnicity + CRF-38 Benchmark (Zero TalkVid).

Tests three radically different mechanisms side-by-side on clean AND CRF-38 compressed
VividHead clips (including Asian-English vs White-English ethnicity controls):
  1. Stock SyncNet v2 (0.2s, L2, 100% English LRS2)
  2. Wav2Lip Expert (0.2s, Cosine, 100% English LRS2, lower-half mouth + 80-mel)
     + Wav2Lip Visual/Audio DSR + Wav2Lip Delta-Cosine
  3. EK-Sync (Adjacent-Field Phoneme-Free Physical Synchrony, zero ML):
     Speech-band (300-3400 Hz) amplitude-envelope velocity vs mouth-ROI motion velocity
     normalized cross-correlation over -15..+15 frames.

All CIs: 95% speaker-clustered bootstrap (1,000 resamples).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import python_speech_features
import torch
import torch.nn.functional as F
from scipy import signal
from scipy.io import wavfile
from scipy.signal import medfilt, resample_poly
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "scale_hpc"))
import common as C  # noqa: E402

VH_ROOT = Path("/scratch/anahad.singh.ug24/vividhead")
SW_SN = Path("/scratch/anahad.singh.ug24/indicsync/third_party/syncnet_python")
SW_W2L = Path("/scratch/tanmay.mohan.ug24/indicsync_v2/software/judges/Wav2Lip")
CKPT_W2L = Path("/scratch/tanmay.mohan.ug24/indicsync_v2/software/judges/lipsync_expert.pth")
FFMPEG = "/scratch/anahad.singh.ug24/indicsync/env/bin/ffmpeg"
OUT_DIR = REPO / "experiments" / "vividhead_diag" / "results"
TMP_CRF = VH_ROOT / "crf38_tmp"

sys.path.insert(0, str(SW_SN))
from SyncNetModel import S as SyncNetS  # noqa: E402
from detectors import S3FD  # noqa: E402

sys.path.insert(0, str(SW_W2L))
from models.syncnet import SyncNet_color  # noqa: E402

SR = 16000
FPS = 25.0
VSHIFT = 15
WIN = 2 * VSHIFT + 1
LANGS = ["en", "ja", "ko", "zh", "hi", "fr", "es"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def load_vividhead_sample():
    rows = []
    with open(VH_ROOT / "index.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            u = r["uid"]
            if (VH_ROOT / "raw" / f"{u}.mp4").exists() and (VH_ROOT / "raw" / f"{u}.wav").exists():
                rows.append({
                    "uid": u, "lang": r["lang"], "speaker_id": u, "dataset": "vividhead",
                    "ethnicity": str(r.get("ethnicity", "Unknown")),
                })
    df = pd.DataFrame(rows).drop_duplicates("uid").reset_index(drop=True)
    # Balanced, well-powered batch: 60 Asian-En + 60 White-En + 100 ja + 50 each ko/zh/hi/es + 40 fr
    parts = []
    en = df[df["lang"] == "en"].sample(frac=1.0, random_state=42)
    eth = en["ethnicity"].str.lower()
    parts.append(en[eth.str.contains("asian")].head(60))
    parts.append(en[eth.str.contains("white")].head(60))
    for lg, q in [("ja", 100), ("ko", 50), ("zh", 50), ("hi", 50), ("es", 50), ("fr", 40)]:
        sub = df[df["lang"] == lg].sample(frac=1.0, random_state=42)
        parts.append(sub.head(q))
    return pd.concat(parts, ignore_index=True).drop_duplicates("uid").reset_index(drop=True)


DETECTOR = None


def get_detector(device):
    global DETECTOR
    if DETECTOR is None:
        old = os.getcwd()
        try:
            os.chdir(SW_SN)
            DETECTOR = S3FD(device=str(device))
        finally:
            os.chdir(old)
    return DETECTOR


def read_frames_and_wav(vp, ap, max_fr=160):
    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frs = []
    while len(frs) < max_fr:
        ok, fr = cap.read()
        if not ok:
            break
        frs.append(fr)
    cap.release()
    if len(frs) < 65 or abs(fps - 25.0) > 1.5:
        return None, None
    try:
        sr, au = wavfile.read(str(ap))
    except Exception:
        return None, None
    if au.ndim > 1:
        au = au.mean(1)
    au = au.astype(np.float32)
    if sr != SR:
        g = math.gcd(int(sr), SR)
        au = resample_poly(au, SR // g, int(sr) // g).astype(np.float32)
    au = au[: len(frs) * 640]
    if len(au) < 65 * 640:
        return None, None
    return frs, np.clip(au, -32768, 32767).astype(np.int16)


def crop_face_fast(frs, device):
    """Fast S3FD stride-6 on 0.25x scale (128x128) for 512x512 head-cropped VividHead."""
    n_fr = len(frs)
    det = get_detector(device)
    pts, boxes = [], []
    for fi in range(0, n_fr, 6):
        rgb = cv2.cvtColor(frs[fi], cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            bbs = det.detect_faces(rgb, conf_th=0.80, scales=[0.25])
        valid = [b[:4] for b in bbs if b[4] >= 0.80 and min(b[2] - b[0], b[3] - b[1]) >= 35]
        if valid:
            # pick largest face (VividHead is single-speaker head crop)
            b = max(valid, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]))
            pts.append(fi)
            boxes.append(b)
    if len(pts) < max(5, n_fr // 12):
        return None
    t_idx = np.array(pts, np.float32)
    b_arr = np.array(boxes, np.float32)
    all_t = np.arange(n_fr, dtype=np.float32)
    bx = np.stack([np.interp(all_t, t_idx, b_arr[:, k]) for k in range(4)], axis=1)
    cx, cy = (bx[:, 0] + bx[:, 2]) * 0.5, (bx[:, 1] + bx[:, 3]) * 0.5
    bs = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]) * 0.5
    km = min(13, n_fr if n_fr % 2 == 1 else n_fr - 1)
    cx, cy, bs = medfilt(cx, km), medfilt(cy, km), medfilt(bs, km)
    cs = 0.4
    crops = np.empty((n_fr, 224, 224, 3), dtype=np.uint8)
    for fi in range(n_fr):
        s = max(16.0, float(bs[fi]))
        pad = int(math.ceil(s * (1.0 + 2.0 * cs)))
        fp = cv2.copyMakeBorder(frs[fi], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[110, 110, 110])
        my, mx = cy[fi] + pad, cx[fi] + pad
        y1, y2 = max(0, int(my - s)), min(fp.shape[0], int(my + s * (1.0 + 2.0 * cs)))
        x1, x2 = max(0, int(mx - s * (1.0 + cs))), min(fp.shape[1], int(mx + s * (1.0 + cs)))
        crops[fi] = cv2.resize(fp[y1:max(y1 + 4, y2), x1:max(x1 + 4, x2)], (224, 224))
    return crops


def make_crf38_crops(crops, uid):
    """Compress 224x224 crops with H.264 CRF 38 (matches Tanmay's degradation stress test)."""
    TMP_CRF.mkdir(exist_ok=True)
    raw_avi = TMP_CRF / f"{uid}_raw.avi"
    crf_mp4 = TMP_CRF / f"{uid}_crf38.mp4"
    vw = cv2.VideoWriter(str(raw_avi), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (224, 224))
    for fr in crops:
        vw.write(fr)
    vw.release()
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(raw_avi),
         "-c:v", "libx264", "-crf", "38", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(crf_mp4)],
        check=True,
    )
    cap = cv2.VideoCapture(str(crf_mp4))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    raw_avi.unlink(missing_ok=True)
    crf_mp4.unlink(missing_ok=True)
    return np.stack(out, 0) if len(out) == len(crops) else crops


# --- Judge 1: Stock SyncNet v2 ---
def load_syncnet(device):
    m = SyncNetS(num_layers_in_fc_layers=1024).to(device)
    sd = torch.load(SW_SN / "data" / "syncnet_v2.model", map_location=device, weights_only=False)
    m.load_state_dict({k.replace("__S__.", ""): v for k, v in sd.items() if k.replace("__S__.", "") in m.state_dict()}, strict=True)
    return m.eval()


@torch.no_grad()
def emb_syncnet(m, crops, au_i16, device):
    mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au_i16, SR))]).astype(np.float32)
    nw = min(len(crops), len(au_i16) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    if nw < 2 * VSHIFT + 10:
        return None
    im = torch.from_numpy(crops[: nw + 4].astype(np.float32).transpose(3, 0, 1, 2)).to(device)
    cc = torch.from_numpy(mf).unsqueeze(0).unsqueeze(0).to(device)
    vb = torch.stack([im[:, k:k + 5] for k in range(nw)], 0)
    ab = torch.stack([cc[0, :, :, k * 4:k * 4 + 20] for k in range(nw)], 0)
    vl, al = [], []
    for i in range(0, nw, 64):
        vl.append(m.forward_lip(vb[i:i + 64]).float().cpu())
        al.append(m.forward_aud(ab[i:i + 64]).float().cpu())
    return torch.cat(vl).numpy(), torch.cat(al).numpy()


# --- Judge 2: Wav2Lip Expert (0.2s, 100% English LRS2, lower-half mouth + 80-mel) ---
_W2L_MEL = None


def w2l_mel(x):
    global _W2L_MEL
    if _W2L_MEL is None:
        _W2L_MEL = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    D = librosa.stft(y=signal.lfilter([1, -0.97], [1], x), n_fft=800, hop_length=200, win_length=800)
    S = 20 * np.log10(np.maximum(1e-5, _W2L_MEL @ np.abs(D))) - 20
    return np.clip(8 * ((S + 100) / 100) - 4, -4, 4).astype(np.float32)


def load_wav2lip(device):
    net = SyncNet_color()
    sd = torch.load(CKPT_W2L, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    return net.to(device).eval()


@torch.no_grad()
def emb_wav2lip(net, crops, au_i16, device):
    n = len(crops) - 4
    if n < 2 * VSHIFT + 10:
        return None
    x = np.stack([cv2.resize(f, (96, 96)) for f in crops]).astype(np.float32) / 255.0
    x = torch.from_numpy(x[:, 48:]).permute(0, 3, 1, 2)  # [N, 3, 48, 96]
    win = torch.stack([x[i:i + 5].reshape(-1, 48, 96) for i in range(n)])
    ve = torch.cat([net.face_encoder(win[c:c + 64].to(device)).flatten(1).cpu() for c in range(0, n, 64)]).numpy()

    mel = w2l_mel(au_i16.astype(np.float32) / 32768.0)
    need = int(80.0 * (n - 1) / FPS) + 16
    if mel.shape[1] < need:
        mel = np.pad(mel, ((0, 0), (0, need - mel.shape[1])))
    aw = np.stack([mel[:, int(80.0 * i / FPS):int(80.0 * i / FPS) + 16] for i in range(n)])
    aw = torch.from_numpy(aw).unsqueeze(1).float()
    ae = torch.cat([net.audio_encoder(aw[c:c + 64].to(device)).flatten(1).cpu() for c in range(0, n, 64)]).numpy()
    return ve, ae


# --- Judge 3: EK-Sync (Adjacent-Field Phoneme-Free Physical Envelope-Kinematics, 0 ML) ---
_BP_SOS = signal.butter(4, [300.0, 3400.0], btype="bandpass", fs=SR, output="sos")
_LP_ENV = signal.butter(3, 10.0, btype="lowpass", fs=FPS, output="sos")


def emb_ek_sync(crops, au_i16):
    """Pure physical synchrony: speech-band Hilbert envelope + velocity vs mouth-ROI motion."""
    T = min(len(crops), len(au_i16) // 640)
    if T < 2 * VSHIFT + 12:
        return None
    # Visual: lower-face mouth ROI (112:224, 48:176) grayscale -> frame diff energy + vertical gradient energy
    gray = np.stack([cv2.cvtColor(f[112:224, 48:176], cv2.COLOR_BGR2GRAY) for f in crops[:T]]).astype(np.float32) / 255.0
    diff = np.abs(np.diff(gray, axis=0, prepend=gray[:1]))
    m_speed = diff.mean(axis=(1, 2))
    # Mouth darkness/aperture proxy: mean intensity change in central mouth strip
    m_dark = -gray[:, 24:80, 28:100].mean(axis=(1, 2))
    m_dark_vel = np.abs(np.diff(m_dark, prepend=m_dark[:1]))
    v_sig = np.stack([m_speed, m_dark, m_dark_vel], axis=1)  # (T, 3)

    # Audio: 300-3400 Hz speech band RMS envelope at 25 Hz + log-energy + onset velocity
    au = au_i16[: T * 640].astype(np.float32) / 32768.0
    sp = signal.sosfiltfilt(_BP_SOS, au)
    frames_a = sp.reshape(T, 640)
    rms = np.sqrt(np.mean(frames_a ** 2, axis=1) + 1e-8)
    log_e = np.log(rms + 1e-4)
    onset = np.maximum(0.0, np.diff(log_e, prepend=log_e[:1]))
    a_sig = np.stack([rms, log_e, onset], axis=1)  # (T, 3)

    # Z-score each channel per clip (100% amplitude-invariant!)
    v_sig = (v_sig - v_sig.mean(0, keepdims=True)) / (v_sig.std(0, keepdims=True) + 1e-6)
    a_sig = (a_sig - a_sig.mean(0, keepdims=True)) / (a_sig.std(0, keepdims=True) + 1e-6)
    return v_sig.astype(np.float32), a_sig.astype(np.float32)


def curve_ek(v, a):
    """Normalized cross-correlation of physical mouth kinematics vs speech envelope."""
    T = min(len(v), len(a))
    # 1D primary pair: m_speed vs onset, plus m_dark vs log_e -> mean lag correlation
    vt = torch.from_numpy(v[:T])
    at = torch.from_numpy(a[:T])
    aw = F.pad(at, (0, 0, VSHIFT, VSHIFT)).unfold(0, WIN, 1).permute(0, 2, 1)  # (T, 31, 3)
    # Channel-wise dot product averaged over T and channels
    sim = (vt.unsqueeze(1) * aw).mean(dim=(0, 2)).numpy()
    i = int(np.argmax(sim))
    return float(sim[i] - np.median(sim)), int(VSHIFT - i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")

    df = load_vividhead_sample()
    log(f"Sampled {len(df)} VividHead clips: {df['lang'].value_counts().to_dict()}")
    sn = load_syncnet(device)
    w2l = load_wav2lip(device)

    if args.smoke:
        ok = 0
        for _, r in df.head(6).iterrows():
            u = r["uid"]
            frs, au = read_frames_and_wav(VH_ROOT / "raw" / f"{u}.mp4", VH_ROOT / "raw" / f"{u}.wav")
            if frs is None:
                continue
            cr = crop_face_fast(frs, device)
            if cr is None:
                continue
            s_e = emb_syncnet(sn, cr, au, device)
            w_e = emb_wav2lip(w2l, cr, au, device)
            e_e = emb_ek_sync(cr, au)
            if s_e and w_e and e_e:
                c_sn, o_sn = C.curve_l2(*s_e)
                c_w2, o_w2 = C.curve_cos(*w_e)
                c_ek, o_ek = curve_ek(*e_e)
                log(f"  smoke {u}: SyncNet={c_sn:.2f}(o={o_sn}) Wav2Lip={c_w2:.3f}(o={o_w2}) EK={c_ek:.3f}(o={o_ek})")
                ok += 1
            if ok == 3:
                break
        assert ok == 3
        log("SMOKE TEST PASSED (3/3 VividHead clips).")
        return

    # Extract clean & CRF-38 embeddings for all valid clips
    valid_rows = []
    embs = {k: {} for k in ("sn_clean", "sn_crf38", "w2l_clean", "w2l_crf38", "ek_clean", "ek_crf38")}
    dsr_rows = []
    for idx, r in df.iterrows():
        u = r["uid"]
        frs, au = read_frames_and_wav(VH_ROOT / "raw" / f"{u}.mp4", VH_ROOT / "raw" / f"{u}.wav")
        if frs is None:
            continue
        cr = crop_face_fast(frs, device)
        if cr is None:
            continue
        s_c = emb_syncnet(sn, cr, au, device)
        w_c = emb_wav2lip(w2l, cr, au, device)
        e_c = emb_ek_sync(cr, au)
        if not (s_c and w_c and e_c):
            continue
        cr38 = make_crf38_crops(cr, u)
        s_d = emb_syncnet(sn, cr38, au, device)
        w_d = emb_wav2lip(w2l, cr38, au, device)
        e_d = emb_ek_sync(cr38, au)
        if not (s_d and w_d and e_d):
            continue
        embs["sn_clean"][u], embs["sn_crf38"][u] = s_c, s_d
        embs["w2l_clean"][u], embs["w2l_crf38"][u] = w_c, w_d
        embs["ek_clean"][u], embs["ek_crf38"][u] = e_c, e_d
        dsr_rows.append({
            "uid": u, "lang": r["lang"], "ethnicity": r["ethnicity"],
            "sn_v_dsr": C.dsr(s_c[0]), "sn_a_dsr": C.dsr(s_c[1]),
            "w2l_v_dsr": C.dsr(w_c[0]), "w2l_a_dsr": C.dsr(w_c[1]),
        })
        valid_rows.append(r.to_dict())
        if len(valid_rows) % 50 == 0 or idx + 1 == len(df):
            log(f"  processed {idx+1}/{len(df)} -> valid={len(valid_rows)}")

    vdf = pd.DataFrame(valid_rows).reset_index(drop=True)
    partners = C.swap_partners(vdf)
    dsr_df = pd.DataFrame(dsr_rows)
    dsr_df.to_csv(OUT_DIR / "vividhead_w2l_dsr.csv", index=False)
    log("DSR Median by Language:\n" + str(dsr_df.groupby("lang")[["sn_v_dsr", "sn_a_dsr", "w2l_v_dsr", "w2l_a_dsr"]].median().round(3)))

    results = []
    specs = [
        ("SyncNet v2 [Clean]", "sn_clean", C.curve_l2),
        ("SyncNet v2 [CRF-38]", "sn_crf38", C.curve_l2),
        ("SyncNet + Delta-Cos [Clean]", "sn_clean", C.curve_delta_cos),
        ("SyncNet + Delta-Cos [CRF-38]", "sn_crf38", C.curve_delta_cos),
        ("Wav2Lip Expert [Clean]", "w2l_clean", C.curve_cos),
        ("Wav2Lip Expert [CRF-38]", "w2l_crf38", C.curve_cos),
        ("Wav2Lip + Delta-Cos [Clean]", "w2l_clean", C.curve_delta_cos),
        ("Wav2Lip + Delta-Cos [CRF-38]", "w2l_crf38", C.curve_delta_cos),
        ("EK-Sync Physics (0-ML) [Clean]", "ek_clean", curve_ek),
        ("EK-Sync Physics (0-ML) [CRF-38]", "ek_crf38", curve_ek),
    ]
    for label, key, fn in specs:
        sc = C.score_table(vdf, partners, fn, embs[key])
        res = C.evaluate(vdf.merge(sc, on="uid"), LANGS, ref_lang="en", n_boot=1000)
        res["method"] = label
        results.append(res)
        log(
            f"  {label:32s} | ja FRR={C.fmt_ci(res,'frr_en10_ja')} | gap={C.fmt_ci(res,'en_ja_gap_sd',2)} "
            f"| AUC en/ja={res['swap_auc_en']:.3f}/{res['swap_auc_ja']:.3f} | AsianEn={res.get('frr_en_asian_at_white10', np.nan):.1f}%"
        )

    pd.DataFrame(results).to_csv(OUT_DIR / "vividhead_diag_results.csv", index=False)
    with open(OUT_DIR / "vividhead_diag_summary.json", "w") as f:
        json.dump({"n_valid": len(vdf), "by_lang": vdf["lang"].value_counts().to_dict(),
                   "runtime_min": round((time.time() - T0) / 60.0, 2), "results": results}, f, indent=2)

    lines = [
        "# Diagnostic B: VividHead 7-Language + Ethnicity + CRF-38 (SyncNet vs Wav2Lip vs EK-Sync)",
        "",
        f"- Valid clips: {len(vdf)} ({vdf['lang'].value_counts().to_dict()}). Runtime: {round((time.time()-T0)/60.0, 2)} min.",
        "- CIs: 95% speaker-clustered bootstrap (1,000 resamples).",
        "",
        "| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | ko/zh/hi/fr/es FRR | Asian-En@W10 | AUC en/ja | FAR1 ja | Off en/ja |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        oth = "/".join(f"{r.get(f'frr_en10_{l}', np.nan):.1f}" for l in ["ko", "zh", "hi", "fr", "es"])
        lines.append(
            f"| {r['method']} | {C.fmt_ci(r,'frr_en10_ja')} | {C.fmt_ci(r,'en_ja_gap_sd',2)} | {oth} | "
            f"{r.get('frr_en_asian_at_white10', np.nan):.1f}% | {r['swap_auc_en']:.3f}/{r['swap_auc_ja']:.3f} | "
            f"{r['frr_far1_ja']:.1f}% | {r['off_acc_en']:.1f}/{r['off_acc_ja']:.1f}% |"
        )
    with open(OUT_DIR / "VIVIDHEAD_DIAG_REPORT.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"DONE in {(time.time()-T0)/60.0:.2f} min.")


if __name__ == "__main__":
    main()
