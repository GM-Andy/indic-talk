"""PREREG_SELECTIVE Part B: evidence-dose-augmented fine-tune (EDA-FT).

Wraps speedup/train_fix_fast.py unchanged (same arguments, same base random draws, same batches) and adds one
option, --aug {0,1}. With --aug 0 it is exactly train_fix_fast. With --aug 1, each training item is degraded
with probability 0.5 by one of (uniform):
  fps   10 or 12   sample-and-hold frame repeat at 25 fps timing
  crf   30 or 36   libx264 re-encode of the segment (ffmpeg pipe, done online instead of precomputed: see LEDGER)
  blur  1 or 2     Gaussian blur, sigma in pixels, on the lower half of the 224 x 224 face crop (mouth region)
  slow  0.8, 0.7 or 1.0   both streams slowed: video by linear frame blending, audio by ffmpeg atempo (pitch kept);
                   1.0 runs the same pipeline unchanged (processing-matched twin, so "processed" is not a cue)
The augmentation draw uses its own generator seeded on (seed, epoch, item, 7), so the base draws (segment start)
match the --aug 0 arm item for item. Validation items are never augmented. The softmax objective's negatives
are the other offsets of the same segment, so they share the item's augmentation.
Held out from training (test only): fps 8, crf 40, slow 0.62 / 0.5, mouth occlusion, forehead occlusion.
"""
import os, subprocess, sys, tempfile
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "speedup"))
import train_fix_fast as T  # noqa: E402

AUG = 0
if "--aug" in sys.argv:
    i = sys.argv.index("--aug")
    AUG = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
SR, FPS = 16000, 25


def x264(frames, crf):
    h, w = frames.shape[1:3]
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as d:
        f = f"{d}/s.mp4"
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", str(crf), "-pix_fmt", "yuv420p", f], input=frames.tobytes(), capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr.decode()[-200:])
        cap, out = cv2.VideoCapture(f), []
        while len(out) < len(frames):
            ok, x = cap.read()
            if not ok:
                break
            out.append(x)
    while len(out) < len(frames):
        out.append(out[-1])
    return np.stack(out)


def atempo(x, s):
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-filter:a", f"atempo={s}", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-"],
                       input=x.astype(np.int16).tobytes(), capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-200:])
    return np.frombuffer(p.stdout, np.int16)


class AugClips(T.Clips):
    def __init__(self, *a, aug=False, **k):
        super().__init__(*a, **k)
        self.aug = aug

    def __getitem__(self, i):
        v, m, lm = super().__getitem__(i)
        if not self.aug:
            return v, m, lm
        r = np.random.default_rng([self.seed, self.epoch, i, 7])
        if r.random() >= 0.5:
            return v, m, lm
        kind = ["fps", "crf", "blur", "slow"][int(r.integers(4))]
        v = v.numpy()
        if kind == "fps":
            f = [10, 12][int(r.integers(2))]
            k = np.arange(len(v))
            v = v[np.floor(np.floor(k * f / FPS) * FPS / f).astype(int)]
        elif kind == "crf":
            v = x264(np.ascontiguousarray(v), [30, 36][int(r.integers(2))])
        elif kind == "blur":
            s = [1.0, 2.0][int(r.integers(2))]
            v = v.copy()
            h = v.shape[1] // 2
            for j in range(len(v)):
                v[j, h:] = cv2.GaussianBlur(v[j, h:], (0, 0), s)
        else:
            s = [0.8, 0.7, 1.0][int(r.integers(3))]
            v, m = self._slow(i, s)
        return torch.from_numpy(np.ascontiguousarray(v)), torch.as_tensor(m), lm

    def _slow(self, i, s):
        """Re-cut the segment from the source so output frame k sits at source time t0 + k*s and output audio
        window j at t0 + (j - VS)*s. Same t0 draw as the base item."""
        rng = np.random.default_rng([self.seed, self.epoch, i])
        nfr, nau, mf = self.meta[self.stems[i]] if self.meta is not None else (None, None, None)
        if self.meta is None:
            fr, au = T.load_crops(self.stems[i]); nfr, nau, mf = len(fr), len(au), T.mfcc(au)
        n = min(nfr, nau // 640, (mf.shape[1] - 20) // 4 + 1) - 4
        t0 = int(rng.integers(T.VS, n - self.L - T.VS + 1))
        L, VS = self.L, T.VS
        need = int(np.ceil(t0 + (L + 4) * s)) + 2
        src = T.read_prefix(self.stems[i], min(need, nfr))
        pos = t0 + np.arange(L + 4) * s
        lo = np.clip(np.floor(pos).astype(int), 0, len(src) - 1)
        hi = np.clip(lo + 1, 0, len(src) - 1)
        w = (pos - np.floor(pos))[:, None, None, None]
        v = np.clip((1 - w) * src[lo].astype(np.float32) + w * src[hi].astype(np.float32), 0, 255).astype(np.uint8)
        from scipy.io import wavfile
        _, au = wavfile.read(f"{self.stems[i]}.wav")
        au = au[:, 0] if au.ndim > 1 else au
        a_start = int(round((t0 - VS * s) * 640))
        a_len = int(np.ceil(((L + 2 * VS + 4) * s) * 640)) + 3200
        seg = au[max(0, a_start):a_start + a_len]
        if a_start < 0:
            seg = np.concatenate([np.zeros(-a_start, seg.dtype), seg])
        st = atempo(seg, s)
        mm = T.mfcc(st)
        need_m = (L + 2 * VS - 1) * 4 + 20
        if mm.shape[1] < need_m:
            mm = np.pad(mm, ((0, 0), (0, need_m - mm.shape[1])), mode="edge")
        return v, mm[:, :need_m].astype(np.float32)


_Base = T.Clips


def _factory(stems, motion, L, seed, meta=None):
    return AugClips(stems, motion, L, seed, meta, aug=bool(AUG) and seed < 10_000)  # val set uses seed 10_000


T.Clips = _factory

if __name__ == "__main__":
    print("EDA-FT aug", AUG, flush=True)
    T.main()
