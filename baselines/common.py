"""Shared definitions for the IndicSync causal study.

Every script imports this module, so clip selection, paths, version names and the
two lip measures are identical everywhere. The measure formulas are copied from
../articulation/run_articulation.py and ../articulation/av_coupling.py.

Paths come from environment variables, never from a hard-coded ../ team file:
  CLIP_TABLE  csv with the clip rows        (default: <repo>/team_per_clip.csv)
  WORK        scratch root                  (default: /scratch/$USER/indicsync_v2)
  RESULTS     output dir                    (default: <repo>/results)
  CLIP_SET    "main" or "multitalk"         (default: main; only changes file tags)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("en", "ja", "ko", "zh", "hi")
FPS = 25.0           # every version is written at 25 fps
SHIFTS = (0, -1, -2, -5, 1, 2, 5)   # offset probes, in frames
RATES = (0.76, 0.87, 1.00, 1.15, 1.32)
KS = (0.7, 1.0, 1.4)
VERSIONS = [f"r{int(round(r * 100)):03d}" for r in RATES] + ["r1null"] \
           + [f"k{int(round(k * 100)):03d}" for k in KS] + ["k1null"]
# Run-time overrides (the Kaggle run used VERSIONS=r076,r100,r132,r1null,k070,k100,k140,k1null
# and SHIFTS=0,-2,2). Comma separated; unset keeps the full pre-registered grid.
if os.environ.get("VERSIONS"):
    VERSIONS = [v.strip() for v in os.environ["VERSIONS"].split(",") if v.strip()]
if os.environ.get("SHIFTS"):
    SHIFTS = tuple(int(x) for x in os.environ["SHIFTS"].split(",") if x.strip())


# ---------------------------------------------------------------- paths
def repo_root():
    return Path(__file__).resolve().parent.parent


def work_dir():
    return Path(os.environ.get("WORK", f"/scratch/{os.environ.get('USER', 'me')}/indicsync_v2"))


def results_dir():
    return Path(os.environ.get("RESULTS", str(Path(__file__).resolve().parent.parent / "results" / "baselines_raw")))


def clip_table():
    return Path(os.environ.get("CLIP_TABLE", str(repo_root() / "team_per_clip.csv")))


def clips_dir():
    return Path(os.environ.get("CLIPS", str(work_dir() / "clips")))


def tag():
    return "_multitalk" if os.environ.get("CLIP_SET", "main") == "multitalk" else ""


def res_path(name, results=None):
    """results/<name><tag>.csv, where tag is _multitalk for the replication set."""
    return Path(results or results_dir()) / f"{name}{tag()}.csv"


# ---------------------------------------------------------------- selection
def select_clips(table=None, langs=LANGS, clips=None, require_file=True):
    """The pre-registered selection: group in LANGS, annotation not N or U, file on disk.

    Used by 06, 07, 08, 09, 10 and 05. Nothing else may filter clips.
    """
    d = pd.read_csv(table or clip_table(), dtype={"uid": str})
    d = d[d["group"].isin(langs)].copy()
    ann = d["annotation"].fillna("").astype(str).str.strip().str.upper()
    d = d[~ann.isin(["N", "U"])]
    if require_file:
        cdir = Path(clips or clips_dir())
        keep = d["uid"].map(lambda u: (cdir / f"{u}.mp4").exists()
                            and (cdir / f"{u}.mp4").stat().st_size > 10000)
        d = d[keep]
    return d.sort_values("uid").reset_index(drop=True)


def judge_sample(sel, n_per_lang=None, seed=0, results=None):
    """Deterministic per-language sample for the judge job (runtime budget).

    Writes results/judge_sample.csv once and reuses it, so 07 and 08 always see
    the same clips. Set MAX_PER_LANG=0 to score every clip.
    """
    n = int(os.environ.get("MAX_PER_LANG", "30")) if n_per_lang is None else n_per_lang
    path = res_path("judge_sample", results)
    if path.exists():
        keep = set(pd.read_csv(path, dtype={"uid": str})["uid"])
        sub = sel[sel["uid"].isin(keep)]
        if len(sub):
            return sub.reset_index(drop=True)
    if n <= 0 or n >= sel.groupby("group").size().max():
        sub = sel
    else:
        sub = pd.concat([g.sample(min(n, len(g)), random_state=seed)
                         for _, g in sel.groupby("group")])
    sub = sub.sort_values("uid").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub[["uid", "group", "speaker_id"]].to_csv(path, index=False)
    print(f"judge sample: {len(sub)} clips "
          f"({sub.groupby('group').size().to_dict()}) -> {path}", flush=True)
    return sub


# ---------------------------------------------------------------- lip measures
def interp_missing(a):
    return pd.Series(a, dtype="float64").interpolate(limit_direction="both").values


_MP_LANDMARKER = None


def _get_mp_landmarker():
    global _MP_LANDMARKER
    if _MP_LANDMARKER is None:
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        model_path = os.environ.get("MP_TASK", "/kaggle/tmp/face_landmarker.task")
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        _MP_LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
    return _MP_LANDMARKER


def mp_landmarks(frames):
    """MediaPipe FaceMesh landmarks per frame, pixel coords of that frame, or None."""
    import cv2
    import mediapipe as mp

    if hasattr(mp, "solutions"):
        fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
        out = []
        for fr in frames:
            res = fm.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if not res.multi_face_landmarks:
                out.append(None)
                continue
            L = res.multi_face_landmarks[0].landmark
            out.append(np.array([[p.x * fr.shape[1], p.y * fr.shape[0]] for p in L]))
        fm.close()
        return out

    lm = _get_mp_landmarker()
    out = []
    for fr in frames:
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = lm.detect(mp_img)
        if not res.face_landmarks:
            out.append(None)
            continue
        L = res.face_landmarks[0][:468]
        out.append(np.array([[p.x * fr.shape[1], p.y * fr.shape[0]] for p in L]))
    return out


def aperture_mp(lm):
    """|p13-p14| / |p61-p291|: inner-lip gap over mouth width (run_articulation.py)."""
    return np.linalg.norm(lm[13] - lm[14]) / max(np.linalg.norm(lm[61] - lm[291]), 1e-6)


def mp_aperture(frames):
    return np.array([np.nan if lm is None else aperture_mp(lm) for lm in mp_landmarks(frames)])


# face_alignment returns the 68 iBUG points 0-based: 62/66 are the inner upper and
# lower lip centre, 48/54 the mouth corners. (61/65 is the 1-based reading.)
FAN_INNER, FAN_CORNERS = (62, 66), (48, 54)


_FAN = None


def _fan(device):
    """One FAN instance per process: building it reloads weights and is slow."""
    global _FAN
    if _FAN is None:
        import face_alignment, face_alignment.utils as _fau
        if not getattr(_fau.transform, "_indicsync_safe", False):
            _orig_tf = _fau.transform
            def _safe_tf(point, center, scale, resolution, invert=False):
                return _orig_tf(point, [float(center[0]), float(center[1])], float(scale), float(resolution), invert)
            _safe_tf._indicsync_safe = True
            _fau.transform = _safe_tf
        _FAN = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=device)
    return _FAN


def fan_landmarks(frames, device="cuda"):
    """68-point FAN landmarks on already face-aligned crops in fixed batches of 16
    (padded on the tail chunk so torch.compile compiles once). Returns None for any empty crop."""
    import torch
    if not len(frames):
        return []
    fa = _fan(device)
    arr_all = np.asarray(frames)
    out, h, w = [], arr_all.shape[1], arr_all.shape[2]
    box = [0.0, 0.0, float(w - 1), float(h - 1), 1.0]
    b_tens = torch.from_numpy(arr_all[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float()
    bs = 16
    boxes_bs = [[box] for _ in range(bs)]
    with torch.no_grad():
        for s0 in range(0, len(b_tens), bs):
            ch = b_tens[s0:s0 + bs]
            n_ch = len(ch)
            if n_ch < bs:
                ch = torch.cat([ch, ch[-1:].expand(bs - n_ch, -1, -1, -1)], dim=0)
            res_b = fa.get_landmarks_from_batch(ch, detected_faces=boxes_bs)
            for b_item in res_b[:n_ch]:
                if b_item is None or len(b_item) == 0:
                    out.append(None)
                else:
                    lm = np.asarray(b_item, dtype=np.float32)
                    out.append(lm[0] if lm.ndim == 3 else lm)
    return out


def aperture_fan(lm):
    a, b = FAN_INNER
    c, d = FAN_CORNERS
    return np.linalg.norm(lm[a] - lm[b]) / max(np.linalg.norm(lm[c] - lm[d]), 1e-6)


def fan_aperture(frames, device="cuda"):
    return np.array([np.nan if lm is None else aperture_fan(lm)
                     for lm in fan_landmarks(frames, device)])


def wav_env(path, fps, n):
    """Log-RMS voice envelope, one value per video frame (av_coupling.py)."""
    import subprocess

    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", "16000",
                          "-f", "s16le", "-"], capture_output=True).stdout
    return env_from_samples(np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768, fps, n)


def env_from_samples(x, fps, n):
    if len(x) < 16000:
        return None
    hop = 16000 / fps
    out, prev = [], 1e-6
    for i in range(n):
        seg = x[int(i * hop):int((i + 1) * hop)]
        if len(seg) > 0:
            prev = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        out.append(prev)
    return np.array(out, dtype=np.float64)


def bandpass(v, fps, lo=2.0, hi=7.0):
    from scipy.signal import butter, filtfilt

    b, a = butter(2, [lo / (fps / 2), min(hi / (fps / 2), 0.95)], btype="band")
    return filtfilt(b, a, v)


def coupling(ap, env, fps):
    """max Pearson r of band-passed (2-7 Hz) aperture and log envelope over lags -5..+5."""
    a, e = bandpass(ap, fps), bandpass(np.log(env), fps)
    best, lag_best = -1.0, 0
    for lag in range(-5, 6):                     # positive lag: lips lead audio
        if lag >= 0:
            c = np.corrcoef(a[:len(a) - lag], e[lag:])[0, 1]
        else:
            c = np.corrcoef(a[-lag:], e[:len(e) + lag])[0, 1]
        if np.isfinite(c) and c > best:
            best, lag_best = c, lag
    return float(best), int(lag_best)


def measure_series(ap, env, fps):
    """The four pre-registered lip numbers from one aperture series and one envelope."""
    ap = np.asarray(ap, dtype="float64")
    ok = np.isfinite(ap)
    if ok.mean() < 0.6 or ok.sum() < 20 or env is None or len(env) < 20:
        return None
    ap = interp_missing(ap)
    c, lag = coupling(ap, np.asarray(env, dtype="float64"), fps)
    return dict(face_rate=float(ok.mean()),
                lip_speed=float(np.mean(np.abs(np.diff(ap))) * fps),
                opening_size=float(np.percentile(ap, 95) - np.percentile(ap, 5)),
                coupling=c, coupling_lag=lag)


def measure_frames(frames, wav_path, fps):
    """MediaPipe and FAN measures for one version. Returns None if unusable."""
    n = len(frames)
    env = wav_env(wav_path, fps, n)
    mp = measure_series(mp_aperture(frames), env, fps)
    fan = measure_series(fan_aperture(frames), env, fps)
    if mp is None and fan is None:
        return None
    return dict(lip_speed_mp=(mp or {}).get("lip_speed"), coupling_mp=(mp or {}).get("coupling"),
                lip_speed_fan=(fan or {}).get("lip_speed"),
                coupling_fan=(fan or {}).get("coupling"),
                face_rate_mp=(mp or {}).get("face_rate"))
