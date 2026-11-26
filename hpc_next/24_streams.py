"""Stream perturbations (prereg: research/backlog/PREREG_STREAMS.md).

Each in-sync r100 clip is scored by the three judges after a perturbation of ONE stream that
keeps the timing: audio-only edits (pitch, formants, F0 contour, vocoding, band limits, noise,
gain) leave the video untouched; video-only edits (resolution, blur, compression, frame rate,
colour, flip, brightness, jitter) leave the audio untouched. Each clip is also scored against
one same-language, other-speaker donor audio with the same edit (swap negative), so every
condition reports both the en-ja confidence gap and how much sync information is left.

Run by 24_streams.sbatch, which extracts the judge code from 08_judges.sbatch into JUDGE_LIB.
Env: CONDS (comma list, default all), SHARD (i/k over clips), LIMIT (clips per language, 0 = all),
N_SWAP (1), SEED (0), VERSION (r100), SAMPLE, STREAM_TMP, RESULTS.
Output: RESULTS/streams.csv, one row per (uid, cond, audio_uid, judge). Resumable.
"""
import csv, hashlib, os, subprocess
from pathlib import Path

exec(open(os.environ["JUDGE_LIB"]).read())      # synch_*, stable_*, syncnet_score, read_frames, ...

import cv2
import numpy as np, pandas as pd
from scipy import signal
from scipy.io import wavfile

SR = 16000
V = os.environ.get("VERSION", "r100")
LIMIT, SEED, N_SWAP = int(os.environ.get("LIMIT", "0")), int(os.environ.get("SEED", "0")), int(os.environ.get("N_SWAP", "1"))
TMP = Path(os.environ["STREAM_TMP"]); TMP.mkdir(parents=True, exist_ok=True)
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
OUTF = Path(os.environ["RESULTS"]) / f"streams{'' if sk == 1 else f'_{si}of{sk}'}.csv"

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
ALL = list(AUDIO) + list(VIDEO)
CONDS = [c for c in os.environ.get("CONDS", ",".join(ALL)).split(",") if c]
bad = [c for c in CONDS if c not in ALL]
assert not bad, f"unknown conditions: {bad}"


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


@torch.no_grad()
def synch_probs(prep):
    """Synchformer class probabilities at shift 0 (same construction as synch_score)."""
    v, a, info = prep
    item = dict(video=v, audio=a, meta={"video": {"fps": [info["video_fps"]]}, "audio": {"framerate": [info["audio_fps"]]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.autocast("cuda", enabled=bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV), b["audio"].to(DEV))
    return torch.softmax(logits[0].float(), -1).cpu().numpy()


I0 = int(np.argmin(np.abs(GRID)))                   # true class (offset 0)
IC = int(np.argmin(np.abs(GRID - 5 / FPS)))         # +0.2 s, the measured zero point on our inputs

s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
s = s[[(VER / u / f"{V}.mp4").exists() and (VER / u / f"{V}.wav").exists() for u in s.uid]].reset_index(drop=True)
s["speaker_id"] = s.speaker_id.astype(str)
rows = s if LIMIT <= 0 else s.groupby("group").head(LIMIT)
rows = rows.iloc[si::sk]
print("clips:", len(rows), rows.groupby("group").size().to_dict(), "conds:", len(CONDS),
      "librosa:", librosa is not None, "pyworld:", pyworld is not None, flush=True)


def donors(r):
    rng = np.random.default_rng(seed_of("donor", r.uid))
    pool = s[(s.group == r.group) & (s.speaker_id != r.speaker_id)].uid.values
    return list(rng.choice(pool, min(N_SWAP, len(pool)), replace=False))


cols = ["uid", "lang", "speaker_id", "cond", "pair", "audio_uid", "judge", "score", "pred_offset",
        "p_true", "p_corr", "error"]
done = set()
if OUTF.exists():
    prev = pd.read_csv(OUTF, dtype=str, on_bad_lines="skip")
    done = {(a, b, c, d) for a, b, c, d, e in zip(prev.uid, prev.cond, prev.audio_uid, prev.judge, prev.score)
            if str(e) not in ("", "nan", "None")}
    fo = open(OUTF, "a", newline="")
else:
    fo = open(OUTF, "w", newline=""); csv.writer(fo).writerow(cols)
w = csv.writer(fo)
JUDGES = [j for j in os.environ.get("JUDGES", "syncnet_v2,stable_syncnet,synchformer").split(",") if j]
fmt = lambda v, k: f"{v:.{k}g}" if v is not None and np.isfinite(v) else ""

for n, r in enumerate(rows.itertuples(), 1):
    video, own = VER / r.uid / f"{V}.mp4", VER / r.uid / f"{V}.wav"
    pairs = [(r.uid, "pos")] + [(d, "swap") for d in donors(r)]
    todo = [c for c in CONDS if any((r.uid, c, au, j) not in done for au, _ in pairs for j in JUDGES)]
    if not todo:
        continue
    try:
        frames0 = read_frames(video)
        wavs = {au: wavfile.read(VER / au / f"{V}.wav")[1] for au, _ in pairs}
        wavs = {k: (x.mean(axis=1).astype(np.int16) if x.ndim > 1 else x) for k, x in wavs.items()}
        n0 = len(wavs[r.uid])
        for k in list(wavs):                         # donor cut to the clip's length, tiled if short
            x = wavs[k]
            wavs[k] = np.tile(x, int(np.ceil(n0 / max(1, len(x)))))[:n0]
    except Exception as e:
        print("clip load failed:", r.uid, type(e).__name__, e, flush=True)
        continue
    for c in todo:
        tag = f"{r.uid}__{c}"
        try:
            if c in AUDIO:
                vpath, frames = video, frames0
            else:
                fn, crf = VIDEO[c]
                vpath = TMP / f"{tag}.mp4"
                write_mp4(fn(frames0, r.uid), vpath, crf)
                frames = read_frames(vpath)
            sp = stable_prep(frames)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:100]
            for au, pair in pairs:
                for j in JUDGES:
                    w.writerow([r.uid, r.group, r.speaker_id, c, pair, au, j, "", "", "", "", err])
                    done.add((r.uid, c, au, j))
            fo.flush()
            continue
        for au, pair in pairs:
            wav = TMP / f"{tag}__{au}.wav"
            try:
                x = AUDIO[c](wavs[au], au) if c in AUDIO else wavs[au]
                wavfile.write(wav, SR, x.astype(np.int16))
                err0 = ""
            except Exception as e:
                err0 = f"{type(e).__name__}: {e}"[:100]
            for j in JUDGES:
                if (r.uid, c, au, j) in done:
                    continue
                score = pred = pt = pc = np.nan
                err = err0
                if not err:
                    try:
                        if j == "syncnet_v2":
                            score, _, pred = syncnet_score(str(vpath), str(wav))
                        elif j == "stable_syncnet":
                            score, pred = stable_score(sp, wav)[:2] if sp else (np.nan, np.nan)
                        else:
                            p = synch_probs(synch_prep(frames, wav))
                            pt, pc = float(p[I0]), float(p[IC])
                            score, pred = pt, float(GRID[int(p.argmax())]) * FPS
                        err = "" if np.isfinite(score) else "no score"
                    except Exception as e:
                        err = f"{type(e).__name__}: {e}"[:100]
                        torch.cuda.empty_cache()
                w.writerow([r.uid, r.group, r.speaker_id, c, pair, au, j, fmt(score, 6), fmt(pred, 4),
                            fmt(pt, 6), fmt(pc, 6), err])
                done.add((r.uid, c, au, j))
            fo.flush()
            wav.unlink(missing_ok=True)
        if c in VIDEO:
            Path(vpath).unlink(missing_ok=True)
    if n % 20 == 0:
        os.fsync(fo.fileno())
        print(f"[checkpoint] {n}/{len(rows)} clips", flush=True)
fo.close()
d = pd.read_csv(OUTF)
ok = d[d.score.notna()]
print("done; rows:", len(d), "valid:", len(ok), flush=True)
print(ok.groupby(["cond", "judge"]).uid.nunique().unstack().to_string(), flush=True)
print(d[d.error.notna()].groupby(["cond", "error"]).size().head(30).to_string(), flush=True)
print(f"peak GPU memory (torch): {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved", flush=True)
