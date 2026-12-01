"""Video/audio preprocessing, stress degradations, and MultiVSR + VTP + MMS feature extraction."""

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torchaudio
from scipy.io import wavfile
from scipy.signal import resample_poly

FPS = 25
SR = 16000
HOP = SR // FPS  # 640 samples per 40 ms video frame
SHIFTS = (0, -5, -3, 3, 5)
MOUTH_BOX = (0.28, 0.72, 0.60, 0.92)


def ffmpeg_bin(work_dir: Path | None = None) -> str:
    if work_dir is not None:
        cand = work_dir / "bin" / "ffmpeg"
        if cand.exists():
            return str(cand)
    return "ffmpeg"


def read_wav_float32(path: Path, work_dir: Path | None = None) -> np.ndarray:
    """Decode audio stream at 16 kHz mono float32 from .wav or directly from .mp4."""
    p = str(path)
    if p.endswith(".wav") and os.path.exists(p):
        sr, a = wavfile.read(p)
        if a.ndim > 1:
            a = a.mean(axis=1)
        x = a.astype(np.float32) / 32768.0 if (a.dtype == np.int16 or np.abs(a).max() > 2.0) else a.astype(np.float32)
        if sr != SR:
            g = math.gcd(int(sr), SR)
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        return x
    cmd = [ffmpeg_bin(work_dir), "-v", "error", "-i", p, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.check_output(cmd)
    if not raw:
        raise RuntimeError(f"Empty audio stream: {p}")
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def shift_audio_f32(wav: np.ndarray, shift_frames: int) -> np.ndarray:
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


def _resample_frames_to_25fps(frames: list[np.ndarray], src_fps: float, max_t: int) -> list[np.ndarray]:
    if src_fps <= 0 or abs(src_fps - FPS) < 0.2:
        return frames[:max_t]
    dur = len(frames) / src_fps
    n_out = min(max_t, max(1, int(round(dur * FPS))))
    idx = np.clip(np.round(np.arange(n_out) * (src_fps / FPS)).astype(int), 0, len(frames) - 1)
    return [frames[i] for i in idx]


def read_video_frames_224(
    mp4_path: Path,
    max_t: int = 160,
    face_crop_if_wide: bool = True,
    mp_detector=None,
) -> np.ndarray:
    """Read video frames normalized to 25 fps and 224x224 face crop."""
    cap = cv2.VideoCapture(str(mp4_path))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
    raw = []
    limit_raw = int(math.ceil(max_t * max(src_fps, FPS) / FPS)) + 4
    while len(raw) < limit_raw:
        ok, fr = cap.read()
        if not ok:
            break
        raw.append(fr)
    cap.release()
    if not raw:
        raise RuntimeError(f"Empty video: {mp4_path}")
    frames = _resample_frames_to_25fps(raw, src_fps, max_t)
    h, w = frames[0].shape[:2]

    # Pre-cropped square face inputs (512x512 or 224x224) resize directly to match vb2_dev
    if abs(w - h) <= 4 or not face_crop_if_wide:
        out = [f if (f.shape[0] == 224 and f.shape[1] == 224) else cv2.resize(f, (224, 224)) for f in frames]
        return np.ascontiguousarray(np.stack(out, axis=0), dtype=np.uint8)

    # Wide / arbitrary videos: crop centered on smoothed MediaPipe face bounding box
    if mp_detector is None:
        raise RuntimeError("Wide video requires mp_detector for face cropping")
    boxes = []
    for fr in frames:
        pts = mp_detector(fr)
        if pts is not None and len(pts) > 0:
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            boxes.append([0.5 * (x0 + x1), 0.5 * (y0 + y1), max(x1 - x0, y1 - y0)])
    if not boxes:
        raise RuntimeError(f"No face detected in wide video: {mp4_path}")
    arr_b = np.array(boxes, dtype=np.float32)
    cx, cy, bw = np.median(arr_b, axis=0)
    side = int(round(float(bw) / 0.56))
    half = max(32, side // 2)
    out = []
    for fr in frames:
        fh, fw = fr.shape[:2]
        x0 = max(0, int(round(cx)) - half)
        y0 = max(0, int(round(cy)) - half)
        x1 = min(fw, x0 + 2 * half)
        y1 = min(fh, y0 + 2 * half)
        crop = fr[y0:y1, x0:x1]
        if crop.size == 0:
            crop = fr
        out.append(cv2.resize(crop, (224, 224)))
    return np.ascontiguousarray(np.stack(out, axis=0), dtype=np.uint8)


class MediaPipeBoxer:
    """Lazy MediaPipe 468-landmark pixel detector matching common.mp_landmarks."""

    def __init__(self, sw_root: Path):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_py
        from mediapipe.tasks.python import vision

        model_path = sw_root / "face_landmarker.task"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing face_landmarker.task at {model_path}")
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(model_path)),
            num_faces=1,
            min_face_detection_confidence=0.4,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._mp = mp

    def __call__(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(img)
        if not res.face_landmarks:
            return None
        lms = res.face_landmarks[0]
        return np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)


def apply_eval_dose(frames_224: np.ndarray, dose: str, work_dir: Path | None = None) -> np.ndarray:
    """Apply standardized stress degradations to clean 224x224 BGR frames."""
    if dose in ("v_null", "clean"):
        return frames_224
    if dose in ("v_fps8", "fps8"):
        idx = (np.arange(len(frames_224)) // 3) * 3
        return frames_224[idx].copy()
    if dose in ("v_occ75", "occ75"):
        out = frames_224.copy()
        h, w = out.shape[1:3]
        x0, x1 = int(MOUTH_BOX[0] * w), int(MOUTH_BOX[1] * w)
        y0, y1 = int(MOUTH_BOX[2] * h), int(MOUTH_BOX[3] * h)
        out[:, y0:y1, x0 : x0 + int(round(0.75 * (x1 - x0)))] = 128
        return out
    if dose in ("v_crf34", "v_crf40", "crf34", "crf40"):
        crf = "40" if "40" in dose else "34"
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "in.mp4")
            out_p = os.path.join(td, "out.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(in_p, fourcc, FPS, (224, 224))
            for f in frames_224:
                vw.write(f)
            vw.release()
            subprocess.run(
                [ffmpeg_bin(work_dir), "-loglevel", "error", "-y", "-i", in_p, "-c:v", "libx264", "-crf", crf, "-preset", "veryfast", out_p],
                check=True,
            )
            cap = cv2.VideoCapture(out_p)
            dec = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                dec.append(fr)
            cap.release()
            if len(dec) < len(frames_224):
                dec.extend([dec[-1]] * (len(frames_224) - len(dec)))
            return np.ascontiguousarray(np.stack(dec[: len(frames_224)], axis=0), dtype=np.uint8)
    raise ValueError(f"Unknown dose: {dose}")


def low_evidence_pixel_aug(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Timing-preserving training stress augmentation."""
    fr = frames.astype(np.float32)
    mu = fr.mean(axis=0, keepdims=True)
    fr = mu + float(rng.uniform(0.3, 0.75)) * (fr - mu)
    if rng.random() < 0.5:
        st = int(rng.choice([2, 3]))
        idx = (np.arange(len(fr)) // st) * st
        fr = fr[idx]
    out = np.clip(fr, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        sz = int(rng.integers(56, 112))
        out = np.stack([cv2.resize(cv2.resize(f, (sz, sz), interpolation=cv2.INTER_AREA), (224, 224)) for f in out])
    if rng.random() < 0.25:
        h, w = out.shape[1:3]
        x0, x1 = int(MOUTH_BOX[0] * w), int(MOUTH_BOX[1] * w)
        y0, y1 = int(MOUTH_BOX[2] * h), int(MOUTH_BOX[3] * h)
        f_occ = float(rng.uniform(0.45, 0.80))
        out[:, y0:y1, x0 : x0 + int(round(f_occ * (x1 - x0)))] = 128
    return out


def resample_rows(x: np.ndarray, T: int) -> np.ndarray:
    x = np.asarray(x)
    if len(x) == T:
        return x
    idx = np.clip(np.floor((np.arange(T) + 0.5) * len(x) / T).astype(int), 0, len(x) - 1)
    return x[idx]


class MVSRWrapper:
    """Frozen MultiVSR visual encoder + transformer encoder wrapper."""

    def __init__(self, sw_root: Path, dev: str):
        mvsr_dir = sw_root / "multivsr"
        if not mvsr_dir.exists():
            mvsr_dir = sw_root / "modern/multivsr"
        pylib = sw_root / "pylib"
        if not pylib.exists():
            pylib = sw_root / "modern/pylib"
        for p in (str(pylib), str(mvsr_dir)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from models import build_model, build_visual_encoder

        self.dev = dev
        self.model = build_model().to(dev).eval()
        sd = torch.load(str(mvsr_dir / "checkpoints/model.pth"), map_location="cpu")["state_dict"]
        self.model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
        self.enc = build_visual_encoder().to(dev).eval()
        sd_fe = torch.load(str(mvsr_dir / "checkpoints/feature_extractor.pth"), map_location="cpu")["state_dict"]
        self.enc.load_state_dict({k.replace("module.face_encoder.", ""): v for k, v in sd_fe.items() if "face_encoder" in k})

    @torch.no_grad()
    def __call__(self, fr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.stack([cv2.resize(f, (160, 160))[:, :, ::-1] for f in fr]).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(3, 0, 1, 2)[None]
        o = (160 - 96) // 2
        x = x[:, :, :, o : o + 96, o : o + 96].contiguous().to(self.dev)
        T = x.shape[2]
        with torch.autocast("cuda", dtype=torch.float16, enabled=(self.dev == "cuda")):
            vtp = self.enc(x)
            mask = torch.ones(1, 1, vtp.shape[1], dtype=torch.long, device=self.dev)
            mem, _ = self.model.encode(vtp, mask)
        vtp_np = resample_rows(vtp[0].float().cpu().numpy(), T).astype(np.float16)
        mem_np = resample_rows(mem[0].float().cpu().numpy(), T).astype(np.float16)
        return vtp_np, mem_np


class MMSWrapper:
    """Frozen MMS-300M layer-15 acoustic encoder wrapper (downsampled 50 Hz -> 25 Hz)."""

    def __init__(self, dev: str, layer: int = 15):
        self.dev = dev
        self.layer = layer
        self.model = torchaudio.pipelines.MMS_FA.get_model(with_star=False).to(dev).eval()

    @torch.no_grad()
    def __call__(self, wav: np.ndarray, T: int) -> np.ndarray:
        need = min(len(wav), T * HOP)
        w = torch.from_numpy(wav[:need]).to(self.dev)[None]
        with torch.autocast("cuda", dtype=torch.float16, enabled=(self.dev == "cuda")):
            hs, _ = self.model.extract_features(w, num_layers=self.layer)
        h = hs[-1][0].float()
        n = min(h.shape[0] // 2, T)
        z = h[: 2 * n].reshape(n, 2, -1).mean(1)
        if n < T:
            z = torch.cat([z, z[-1:].expand(T - n, -1)], dim=0)
        return z.cpu().numpy().astype(np.float16)


def delta_rms_f32(x: np.ndarray) -> np.ndarray:
    """Per-clip normalisation: unit length per frame, subtract the clip mean, divide by the clip RMS.
    Ablation switch ARTICSYNC_NORM: "none" (raw features) or "l2" (unit length per frame only)."""
    x = np.asarray(x, dtype=np.float32)
    mode = os.environ.get("ARTICSYNC_NORM", "delta_rms")
    if mode == "none":
        return x
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    if mode == "l2":
        return x
    x = x - x.mean(axis=0, keepdims=True)
    rms = np.sqrt((x ** 2).sum(axis=1).mean()) + 1e-6
    return x / rms


def delta_rms_fp16(x: np.ndarray) -> np.ndarray:
    return delta_rms_f32(x).astype(np.float16)


def atomic_save_npz(path: Path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(str(tmp), **kw)
    os.replace(tmp, path)
