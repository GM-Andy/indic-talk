"""One-stream, timing-preserving edits shared by 24_streams.py (3 core judges, scored in memory)
and 29_materialise.py (writes the edited clips as versions for the six extra judges).
Prereg: research/backlog/PREREG_STREAMS.md. Audio: int16 16 kHz in and out. Video: BGR frames.
"""
import hashlib, os, subprocess
import cv2
import numpy as np
from scipy import signal

SR, FPS = 16000, 25.0
SEED = int(os.environ.get("SEED", "0"))


def seed_of(*k):
    return int(hashlib.md5(":".join(map(str, (SEED,) + k)).encode()).hexdigest()[:8], 16)


try:
    import librosa
except Exception:
    librosa = None
try:
    import pyworld
except Exception:
    pyworld = None


def seed_of(*k):
    return int(hashlib.md5(":".join(map(str, (SEED,) + k)).encode()).hexdigest()[:8], 16)


# ------------------------------------------------------------------ audio edits (int16 in, int16 out)
def _f(x):
    return x.astype(np.float64) / 32768.0


def _i(y, ref=None):
    y = np.nan_to_num(y)
    if ref is not None:                       # keep the original RMS so only the edit changes
        r0, r1 = np.sqrt(np.mean(_f(ref) ** 2)) + 1e-9, np.sqrt(np.mean(y ** 2)) + 1e-9
        y = y * (r0 / r1)
    return (np.clip(y, -1, 1 - 1e-6) * 32768).astype(np.int16)


def a_lib_pitch(x, n):
    if librosa is None:
        raise RuntimeError("librosa missing")
    return _i(librosa.effects.pitch_shift(_f(x), sr=SR, n_steps=n), x)


def _world(x, f0_fn=None, warp=1.0):
    if pyworld is None:
        raise RuntimeError("pyworld missing (run hpcq/login/streams_setup.sh)")
    y = _f(x)
    f0, t = pyworld.harvest(y, SR, frame_period=5.0)
    sp = pyworld.cheaptrick(y, f0, t, SR)
    ap = pyworld.d4c(y, f0, t, SR)
    if f0_fn is not None:
        f0 = f0_fn(f0)
    if warp != 1.0:                           # formant shift: resample the envelope frequency axis
        nb = sp.shape[1]
        src = np.clip(np.arange(nb) / warp, 0, nb - 1)
        sp = np.stack([np.interp(src, np.arange(nb), row) for row in sp])
    z = pyworld.synthesize(f0, np.ascontiguousarray(sp), ap, SR, frame_period=5.0)
    z = np.pad(z, (0, max(0, len(y) - len(z))))[:len(y)]
    return _i(z, x)


def _flat(f0):
    v = f0 > 0
    return np.where(v, np.median(f0[v]) if v.any() else 0.0, 0.0)


def vocoder(x, nb, uid):
    y = _f(x)
    edges = np.geomspace(100, 7000, nb + 1)
    noise = np.random.default_rng(seed_of("voc", uid)).standard_normal(len(y))
    env_lp = signal.butter(4, 50, "low", fs=SR, output="sos")
    out = np.zeros_like(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        bp = signal.butter(4, [lo, hi], "band", fs=SR, output="sos")
        env = np.maximum(signal.sosfiltfilt(env_lp, np.abs(signal.hilbert(signal.sosfiltfilt(bp, y)))), 0)
        out += env * signal.sosfiltfilt(bp, noise)
    return _i(out, x)


def bandlimit(x, kind, fc):
    sos = signal.butter(8, fc, kind, fs=SR, output="sos")
    return _i(signal.sosfiltfilt(sos, _f(x)), x)


def pink_noise(x, snr_db, uid):
    y = _f(x)
    w = np.fft.rfft(np.random.default_rng(seed_of("noise", uid)).standard_normal(len(y)))
    f = np.fft.rfftfreq(len(y), 1 / SR); f[0] = f[1]
    n = np.fft.irfft(w / np.sqrt(f), len(y))
    n *= np.sqrt(np.mean(y ** 2) / (np.mean(n ** 2) * 10 ** (snr_db / 10)))
    return _i(y + n)


AUDIO = {
    "a_null": lambda x, u: x.copy(),
    "a_pitch_dn4": lambda x, u: a_lib_pitch(x, -4),        # pitch and formants together
    "a_pitch_up4": lambda x, u: a_lib_pitch(x, 4),
    "a_pl_dn2": lambda x, u: a_lib_pitch(x, -2),          # pitch ladder (not in the default condition list)
    "a_pl_dn6": lambda x, u: a_lib_pitch(x, -6),
    "a_pl_up2": lambda x, u: a_lib_pitch(x, 2),
    "a_pl_up6": lambda x, u: a_lib_pitch(x, 6),
    "a_pv_null": lambda x, u: a_lib_pitch(x, 0.01),        # phase-vocoder round trip control
    "a_world_null": lambda x, u: _world(x),               # WORLD analysis-resynthesis control
    "a_f0_dn4": lambda x, u: _world(x, lambda f: f * 2 ** (-4 / 12)),   # F0 only
    "a_f0_up4": lambda x, u: _world(x, lambda f: f * 2 ** (4 / 12)),
    "a_f0_flat": lambda x, u: _world(x, _flat),           # monotone: no pitch accent or intonation
    "a_formant_dn": lambda x, u: _world(x, warp=0.88),    # formants only
    "a_formant_up": lambda x, u: _world(x, warp=1.12),
    "a_voc8": lambda x, u: vocoder(x, 8, u),              # envelope in 8 bands, no pitch
    "a_voc1": lambda x, u: vocoder(x, 1, u),              # broadband envelope only
    "a_lp3400": lambda x, u: bandlimit(x, "low", 3400),
    "a_hp1000": lambda x, u: bandlimit(x, "high", 1000),
    "a_snr10": lambda x, u: pink_noise(x, 10, u),
    "a_gain_m12": lambda x, u: _i(_f(x) * 10 ** (-12 / 20)),
}


# ------------------------------------------------------------------ video edits (BGR frames)
def _jitter(fr, uid):
    rng = np.random.default_rng(seed_of("jit", uid))
    h, w = fr[0].shape[:2]
    out = []
    for f in fr:
        dx, dy = rng.integers(-4, 5, 2)
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        out.append(cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REFLECT))
    return out


def _res(fr, s):
    h, w = fr[0].shape[:2]
    return [cv2.resize(cv2.resize(f, (s, s), interpolation=cv2.INTER_AREA), (w, h),
                       interpolation=cv2.INTER_LINEAR) for f in fr]


VIDEO = {
    "v_null": (lambda fr, u: fr, 18),
    "v_res112": (lambda fr, u: _res(fr, 112), 18),
    "v_res56": (lambda fr, u: _res(fr, 56), 18),
    "v_blur2": (lambda fr, u: [cv2.GaussianBlur(f, (0, 0), 2.0) for f in fr], 18),
    "v_crf40": (lambda fr, u: fr, 40),
    "v_fps12": (lambda fr, u: [fr[i - (i % 2)] for i in range(len(fr))], 18),
    "v_gray": (lambda fr, u: [cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) for f in fr], 18),
    "v_flip": (lambda fr, u: [f[:, ::-1].copy() for f in fr], 18),
    "v_dark": (lambda fr, u: [(f.astype(np.float32) * 0.5).astype(np.uint8) for f in fr], 18),
    "v_jitter4": (_jitter, 18),
    # channel swap: 08_judges feeds cv2 BGR frames to StableSyncNet, which LatentSync trains on
    # RGB; this condition shows that judge the RGB order (Synchformer converts itself, so for it
    # this is a colour swap)
    "v_rgb": (lambda fr, u: [np.ascontiguousarray(f[:, :, ::-1]) for f in fr], 18),
}


def write_mp4(frames, dst, crf):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", str(int(FPS)), "-i", "-", "-c:v", "libx264",
                          "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")


