"""Experiment 3: does lip motion follow the sound less tightly in Japanese?

Idea (Chandrasekaran et al. 2009, PLoS Comp Bio): in natural speech, mouth opening rises and falls
with the loudness envelope of the voice, mostly at 2-7 Hz (syllable rate). SyncNet can only lock on
when this coupling is strong. If Japanese lips track the voice envelope less tightly, the judge has
less evidence even when lips move.

Per clip we compute, on the same 236 talking clips as Experiment 2:
  - lip aperture a(t) per video frame (MediaPipe, same landmarks as before)
  - voice envelope e(t): RMS loudness of 16 kHz audio, one value per video frame
  - coupling = max Pearson correlation of band-passed (2-7 Hz) a(t) and e(t) over lags -5..+5 frames
  - lag_at_max (frames), syllable_rate (envelope peaks per second)

Usage: python av_coupling.py <out_dir>   (needs selected.csv + articulation_features.csv next to it)
"""
import os, sys, subprocess, concurrent.futures as cf
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

OUT = sys.argv[1]
os.makedirs(f"{OUT}/clips", exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sel = pd.read_csv(f"{HERE}/selected.csv")
done = pd.read_csv(f"{HERE}/articulation_features.csv")
sel = sel[sel.uid.isin(done[done.face_rate > 0.6].uid)]
PY = sys.executable


def download(row):
    out = f"{OUT}/clips/{row.uid}.mp4"
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        return row.uid, True
    cmd = [PY, "-m", "yt_dlp", "-q", "--no-warnings", "--extractor-args", "youtube:player_client=android",
           "-f", "b[height<=480]/b", "--download-sections", f"*{row.seg_start:.2f}-{row.seg_end:.2f}",
           "--force-keyframes-at-cuts", "-o", out, row.url]
    try:
        subprocess.run(cmd, timeout=150, capture_output=True)
    except subprocess.TimeoutExpired:
        pass
    return row.uid, os.path.exists(out) and os.path.getsize(out) > 10000


def audio_env(path, fps, n):
    wav = subprocess.run(["ffmpeg", "-v", "quiet", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(wav, dtype=np.int16).astype(np.float32) / 32768
    if len(x) < 16000:
        return None
    hop = 16000 / fps
    env = np.array([np.sqrt(np.mean(x[int(i * hop):int((i + 1) * hop)] ** 2) + 1e-12) for i in range(n)])
    return env


def bandpass(v, fps, lo=2.0, hi=7.0):
    b, a = butter(2, [lo / (fps / 2), min(hi / (fps / 2), 0.95)], btype="band")
    return filtfilt(b, a, v)


def measure(uid):
    import cv2, mediapipe as mp
    path = f"{OUT}/clips/{uid}.mp4"
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
    ap = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        res = fm.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            ap.append(np.nan); continue
        L = res.multi_face_landmarks[0].landmark
        p = lambda i: np.array([L[i].x * fr.shape[1], L[i].y * fr.shape[0]])
        ap.append(np.linalg.norm(p(13) - p(14)) / max(np.linalg.norm(p(61) - p(291)), 1e-6))
    fm.close(); cap.release()
    ap = np.array(ap)
    if np.isnan(ap).mean() > 0.4 or len(ap) < 60:
        return None
    ap = pd.Series(ap).interpolate(limit_direction="both").values
    env = audio_env(path, fps, len(ap))
    if env is None:
        return None
    env = np.log(env)
    a, e = bandpass(ap, fps), bandpass(env, fps)
    best, lag_best = -1, 0
    for lag in range(-5, 6):  # positive lag: lips lead audio
        if lag >= 0:
            c = np.corrcoef(a[:len(a) - lag], e[lag:])[0, 1]
        else:
            c = np.corrcoef(a[-lag:], e[:len(e) + lag])[0, 1]
        if c > best:
            best, lag_best = c, lag
    pk, _ = find_peaks(e, distance=max(1, int(fps / 8)), prominence=np.std(e) * 0.5)
    return dict(uid=uid, coupling=best, lag_at_max=lag_best, syll_rate=len(pk) / (len(e) / fps),
                coupling_raw=np.corrcoef(ap, env)[0, 1], fps_av=fps)


if __name__ == "__main__":
    rows = list(sel.itertuples())
    with cf.ThreadPoolExecutor(8) as ex:
        got = dict(ex.map(download, rows))
    print("downloaded", sum(got.values()), "/", len(got), flush=True)
    feats = []
    with cf.ProcessPoolExecutor(6) as ex:
        for r in ex.map(measure, [u for u, ok in got.items() if ok]):
            if r:
                feats.append(r)
    pd.DataFrame(feats).to_csv(f"{HERE}/av_coupling_features.csv", index=False)
    print("measured", len(feats), flush=True)
