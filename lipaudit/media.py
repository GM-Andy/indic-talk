"""Decode video and audio with ffmpeg into the format SyncNet expects (25 fps, 16 kHz mono)."""

import os
import shutil
import subprocess

import cv2
import numpy as np

FPS = 25
SR = 16000
SAMPLES_PER_FRAME = SR // FPS  # 640


def ffmpeg_exe():
    """System ffmpeg, else $FFMPEG, else the static binary shipped with imageio-ffmpeg."""
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(path):
    cap = cv2.VideoCapture(path)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not w or not h:
        raise RuntimeError(f"cannot read video size: {path}")
    return {"width": w, "height": h}


def _seek_args(start, duration):
    args = []
    if start is not None:
        args += ["-ss", f"{start:.3f}"]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    return args


def load_frames(path, start=None, duration=None, max_side=None):
    """Return BGR uint8 frames, shape (T, H, W, 3), resampled to 25 fps."""
    info = probe(path)
    w, h = info["width"], info["height"]
    vf = f"fps={FPS}"
    if max_side and max(w, h) > max_side:
        scale = max_side / max(w, h)
        w, h = int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)
        vf += f",scale={w}:{h}"
    cmd = [ffmpeg_exe(), "-v", "error", *_seek_args(start, duration), "-i", path,
           "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def load_audio(path, start=None, duration=None):
    """Return int16 mono samples at 16 kHz (SyncNet's MFCC front end was trained on int16 scale)."""
    cmd = [ffmpeg_exe(), "-v", "error", *_seek_args(start, duration), "-i", path,
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16)


def voiced_frames(audio, rel_db=-30.0):
    """Per video frame: True if its RMS energy is within `rel_db` of the clip's 95th percentile frame."""
    n = len(audio) // SAMPLES_PER_FRAME
    x = audio[: n * SAMPLES_PER_FRAME].astype(np.float64).reshape(n, SAMPLES_PER_FRAME)
    rms_db = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-6)
    return rms_db > np.percentile(rms_db, 95) + rel_db
