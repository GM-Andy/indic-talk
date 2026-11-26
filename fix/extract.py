"""Extract SyncNet v2 embeddings and lip-motion measures for every clip in a manifest.

Runs on a Kaggle GPU. For each clip:
  1. ffmpeg cuts `dur` seconds at `start` from `url`, resamples to 25 fps and 16 kHz mono.
  2. S3FD (from joonson/syncnet_python, weights sfd_face.pth) finds faces at scale 0.25, conf 0.9.
     The largest face per frame is kept; boxes are median-filtered (k=13) and cropped exactly as
     run_pipeline.crop_video does (crop_scale 0.4, 224x224). Crops stay in memory (no XVID round trip).
  3. SyncNet v2 gives per-frame video and audio embeddings (5-frame / 0.2 s windows, as in
     SyncNetInstance.evaluate). Both are saved as float16, so any (video, audio) pairing and any
     confidence definition can be computed later on CPU.
  4. Lip-motion measures that do not use SyncNet: mean absolute frame difference in a mouth ROI of the
     crop (normalised by ROI contrast), and MediaPipe lip aperture (if mediapipe imports).

Usage (URL mode, Kaggle): python extract.py --manifest manifest.csv --out OUT --syncnet_dir DIR
Usage (local, HPC):       python extract.py --versions_dir $WORK/versions --versions r100 --out OUT ...
                          python extract.py --clips_dir $WORK/clips --out OUT ...
Inputs that are already 224x224 crops skip face detection. Optional: --shard i --nshards n,
--weights CKPT (fine-tuned SyncNet), --save_crops DIR (write crops for fix/e2e_syncnet.py).
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.io import wavfile

FPS, SR = 25, 16000


def load_clip(src, start, dur, tmp, audio_src=None):
    """Decode a clip with ffmpeg -> (frames RGB uint8 [T,H,W,3], audio int16 [N]).

    src is a URL or a local file. start/dur may be None (whole file). audio_src, if given, is a
    separate audio file (e.g. WORK/versions/<uid>/r100.wav); otherwise audio comes from src.
    """
    mp4, wav = f"{tmp}/c.mp4", f"{tmp}/c.wav"
    for p in (mp4, wav):
        if os.path.exists(p):
            os.remove(p)
    cut = []
    if start is not None and not (isinstance(start, float) and np.isnan(start)):
        cut = ["-ss", str(start), "-t", str(dur)]
    vin = ["ffmpeg", "-loglevel", "error", "-y"] + cut + ["-i", src]
    ain = ["ffmpeg", "-loglevel", "error", "-y"] + (cut if audio_src is None else []) + ["-i", audio_src or src]
    subprocess.run(vin + ["-r", str(FPS), "-an", "-vf", "scale=-2:'min(720,ih)'",
                          "-c:v", "libx264", "-crf", "16", mp4], check=True, timeout=300)
    subprocess.run(ain + ["-vn", "-ac", "1", "-ar", str(SR), "-acodec", "pcm_s16le", wav],
                   check=True, timeout=300)
    cap = cv2.VideoCapture(mp4)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr[:, :, ::-1])
    cap.release()
    _, audio = wavfile.read(wav)
    return np.stack(frames), audio.astype(np.int16)


def resolve_input(r, a):
    """(video, start, dur, audio) for a manifest row, in URL mode or one of the local modes."""
    if a.versions_dir:
        d = f"{a.versions_dir}/{r.uid}"
        return f"{d}/{r.version}.mp4", None, None, f"{d}/{r.version}.wav"
    if a.clips_dir:
        v = f"{a.clips_dir}/{r.uid}.mp4"
        w = f"{a.clips_dir}/{r.uid}.wav"
        return v, None, None, (w if os.path.exists(w) else None)
    return r.url, r.start, r.dur, None


def detect(det, frames, scale=0.25):
    boxes = []
    for fr in frames:
        b = det.detect_faces(fr, conf_th=0.9, scales=[scale])
        if len(b) == 0:
            boxes.append(None)
            continue
        areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        boxes.append(b[int(np.argmax(areas)), :4])
    return boxes


def crop(frames, boxes, cs=0.4):
    """run_pipeline.crop_video on the largest-face track (gaps filled by interpolation)."""
    idx = np.array([i for i, b in enumerate(boxes) if b is not None])
    if len(idx) < 0.9 * len(frames):
        return None, len(idx) / len(frames)
    B = np.stack([boxes[i] for i in idx])
    t = np.arange(len(frames))
    B = np.stack([np.interp(t, idx, B[:, k]) for k in range(4)], 1)
    s = signal.medfilt(np.maximum(B[:, 3] - B[:, 1], B[:, 2] - B[:, 0]) / 2, 13)
    y = signal.medfilt((B[:, 1] + B[:, 3]) / 2, 13)
    x = signal.medfilt((B[:, 0] + B[:, 2]) / 2, 13)
    out = []
    for i, fr in enumerate(frames):
        bs = s[i]
        bsi = int(bs * (1 + 2 * cs))
        img = np.pad(fr[:, :, ::-1], ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=110)
        my, mx = y[i] + bsi, x[i] + bsi
        face = img[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        out.append(cv2.resize(face, (224, 224)))
    return np.stack(out), len(idx) / len(frames)  # BGR, like cv2.imread in SyncNetInstance


@torch.no_grad()
def syncnet_feats(S, crops, audio, device, bs=64):
    import python_speech_features
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, SR))])
    cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
    n = min(len(crops), int(np.floor(len(audio) / 640)))
    last = n - 5
    imtv = torch.from_numpy(crops[:n].astype(np.float32)).permute(3, 0, 1, 2)[None]  # 1,3,T,H,W
    vf, af = [], []
    for i in range(0, last, bs):
        r = range(i, min(last, i + bs))
        vf.append(S.forward_lip(torch.cat([imtv[:, :, j:j + 5] for j in r]).to(device)).cpu())
        af.append(S.forward_aud(torch.cat([cct[:, :, :, j * 4:j * 4 + 20] for j in r]).to(device)).cpu())
    return torch.cat(vf).numpy(), torch.cat(af).numpy()


def save_crops(crops, wav, stem):
    """224x224 BGR crops -> stem.mp4 (x264 crf 16, 25 fps) and the 16 kHz wav -> stem.wav."""
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", "224x224", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "16",
                        "-pix_fmt", "yuv420p", f"{stem}.tmp.mp4"], input=np.ascontiguousarray(crops).tobytes(),
                       timeout=300)
    if p.returncode != 0:
        raise RuntimeError("crop encode failed")
    os.replace(f"{stem}.tmp.mp4", f"{stem}.mp4")
    subprocess.run(["cp", wav, f"{stem}.wav"], check=True)


def roi_motion(crops):
    """Mouth-ROI motion: mean |frame diff| / ROI std, grayscale. Rows 0.50-0.70, cols 0.30-0.70."""
    g = crops[:, 112:157, 67:157].mean(-1).astype(np.float32)
    d = np.abs(np.diff(g, axis=0)).mean((1, 2))
    return float(np.mean(d) / (g.std() + 1e-6)), float(np.median(d) / (g.std() + 1e-6))


_FL = None


def mp_aperture(crops, model_path):
    """MediaPipe FaceLandmarker lip aperture (inner lips 13-14) / mouth width (78-308), per frame."""
    global _FL
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if _FL is None:
            _FL = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path), num_faces=1))
    except Exception as e:
        print("mediapipe unavailable:", repr(e)[:200])
        return None
    ap = []
    for c in crops:
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(c[:, :, ::-1]))
        r = _FL.detect(img)
        if not r.face_landmarks:
            ap.append(np.nan)
            continue
        L = r.face_landmarks[0]
        w = np.hypot(L[78].x - L[308].x, L[78].y - L[308].y)
        ap.append(np.hypot(L[13].x - L[14].x, L[13].y - L[14].y) / (w + 1e-6))
    return np.array(ap, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="", help="CSV with uid (+ url,start,dur in URL mode)")
    ap.add_argument("--clips_dir", default="", help="local mode: DIR/<uid>.mp4 (+ optional <uid>.wav)")
    ap.add_argument("--versions_dir", default="", help="local mode: DIR/<uid>/<version>.mp4 and .wav")
    ap.add_argument("--versions", default="r100", help="comma list, used with --versions_dir")
    ap.add_argument("--resume", action="store_true", help="skip clips whose npz exists")
    ap.add_argument("--out", required=True)
    ap.add_argument("--syncnet_dir", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mp_model", default="face_landmarker.task")
    ap.add_argument("--weights", default="", help="state dict to use instead of data/syncnet_v2.model")
    ap.add_argument("--save_crops", default="", help="also write DIR/<uid>.mp4 (224 crop) and .wav")
    a = ap.parse_args()
    sys.path.insert(0, a.syncnet_dir)
    from SyncNetModel import S
    from detectors import S3FD

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = S(num_layers_in_fc_layers=1024).to(dev).eval()
    sd = torch.load(a.weights or f"{a.syncnet_dir}/data/syncnet_v2.model", map_location=dev)
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    net.load_state_dict(sd if not hasattr(sd, "state_dict") else sd.state_dict())
    cwd = os.getcwd()
    os.chdir(a.syncnet_dir)  # S3FD loads its weights by relative path
    det = S3FD(device=dev)
    os.chdir(cwd)

    if a.manifest:
        m = pd.read_csv(a.manifest, dtype=str)
    else:  # list the local directory
        root = a.versions_dir or a.clips_dir
        names = sorted(os.listdir(root))
        uids = names if a.versions_dir else [n[:-4] for n in names if n.endswith(".mp4")]
        m = pd.DataFrame({"uid": uids})
    for c in ("start", "dur"):
        if c in m:
            m[c] = m[c].astype(float)
    versions = a.versions.split(",") if a.versions_dir else [""]
    m = m.merge(pd.DataFrame({"version": versions}), how="cross")
    if a.versions_dir:
        m = m[[os.path.exists(f"{a.versions_dir}/{u}/{v}.mp4") for u, v in zip(m.uid, m.version)]]
    m = m.iloc[a.shard::a.nshards]
    if a.limit:
        m = m.head(a.limit)
    os.makedirs(a.out, exist_ok=True)
    tmp = f"/tmp/ext_{a.shard}"
    os.makedirs(tmp, exist_ok=True)
    log = f"{a.out}/extract_log_{a.shard}.csv"
    done = set()
    if a.resume and os.path.exists(log):
        old = pd.read_csv(log)
        done = set(old.loc[old.ok.astype(bool), "uid"])
    elif os.path.exists(log):
        os.remove(log)
    for _, r in m.iterrows():
        t0 = time.time()
        key = r.uid if len(versions) <= 1 else f"{r.uid}__{r.version}"
        rec = dict(uid=key, src_uid=r.uid, version=r.version, ok=False, err="")
        npz = f"{a.out}/{key}.npz"
        if key in done:
            continue
        try:
            src, start, dur, asrc = resolve_input(r, a)
            frames, audio = load_clip(src, start, dur, tmp, asrc)
            if frames.shape[1:3] == (224, 224):  # already a SyncNet crop (WORK/versions)
                crops, face_rate = np.ascontiguousarray(frames[:, :, :, ::-1]), 1.0
            else:
                crops, face_rate = crop(frames, detect(det, frames))
            rec["face_rate"] = face_rate
            if crops is None:
                raise RuntimeError(f"face in {face_rate:.2f} of frames")
            if a.save_crops:
                save_crops(crops, f"{tmp}/c.wav", f"{a.save_crops}/{key}")
            v, au = syncnet_feats(net, crops, audio, dev)
            mo_mean, mo_med = roi_motion(crops)
            aper = mp_aperture(crops, a.mp_model)
            np.savez_compressed(npz, v=v.astype(np.float16), a=au.astype(np.float16),
                                aper=aper if aper is not None else np.zeros(0, np.float32))
            rec.update(ok=True, n=len(v), roi_motion=mo_mean, roi_motion_med=mo_med,
                       aper_speed=float(np.nanmean(np.abs(np.diff(aper)))) if aper is not None else np.nan,
                       aper_std=float(np.nanstd(aper)) if aper is not None else np.nan,
                       aper_nan=float(np.isnan(aper).mean()) if aper is not None else np.nan,
                       audio_rms=float(np.sqrt(np.mean(audio.astype(np.float32) ** 2))))
        except Exception as e:  # record and continue; failures are reported, not dropped silently
            rec["err"] = repr(e)[:300]
        rec["sec"] = round(time.time() - t0, 1)
        print(rec, flush=True)
        pd.DataFrame([rec]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)


if __name__ == "__main__":
    main()
