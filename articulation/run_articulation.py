"""Articulation test (H1'): does visible mouth movement explain the Japanese rejection gap?

Steps:
1. Pick talking clips per language from team_per_clip.csv (annotated T, or accepted and not annotated).
   All rejected-but-talking clips are kept; the rest are sampled.
2. Re-download the exact 8 s segment from YouTube (yt-dlp, 360p).
3. MediaPipe FaceMesh per frame: lip aperture = inner-lip gap / mouth width,
   mouth width = lip-corner distance / face width.
4. Per clip: aperture range (p95-p5), aperture std, aperture speed, width std.
5. Stats in analyse.py.

Usage: python run_articulation.py <team_per_clip.csv> <out_dir> [per_lang]
"""
import os, sys, subprocess, json, concurrent.futures as cf
import numpy as np, pandas as pd

CSV, OUT = sys.argv[1], sys.argv[2]
PER_LANG = int(sys.argv[3]) if len(sys.argv) > 3 else 45
LANGS = ["ja", "en", "ko", "hi", "zh"]
os.makedirs(f"{OUT}/clips", exist_ok=True)

d = pd.read_csv(CSV)
d = d[d.group.isin(LANGS)].copy()
talk = (d.annotation == "T") | (d.annotation.isna() & ~d.rejected.astype(bool))
d = d[talk]
rng = np.random.default_rng(0)
picks = []
for g, sub in d.groupby("group"):
    rej = sub[sub.rejected.astype(bool)]
    acc = sub[~sub.rejected.astype(bool)]
    n_acc = max(PER_LANG - len(rej), 20)
    acc = acc.sample(min(n_acc, len(acc)), random_state=0)
    picks.append(pd.concat([rej, acc]))
sel = pd.concat(picks)
sel.to_csv(f"{OUT}/selected.csv", index=False)
print(sel.groupby(["group", "rejected"]).size().to_string(), flush=True)

PY = sys.executable
def download(row):
    out = f"{OUT}/clips/{row.uid}.mp4"
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        return row.uid, True
    # android client avoids YouTube's anonymous "not a bot" block (checked 7 Nov 2026)
    cmd = [PY, "-m", "yt_dlp", "-q", "--no-warnings", "--extractor-args", "youtube:player_client=android",
           "-f", "b[height<=480]/b",
           "--download-sections", f"*{row.seg_start:.2f}-{row.seg_end:.2f}",
           "--force-keyframes-at-cuts", "-o", out, row.url]
    if os.environ.get("YTCOOKIES"):  # cookies.txt from a logged-in browser; YouTube blocks anonymous downloads
        cmd[1:1] = ["--cookies", os.environ["YTCOOKIES"]]
    try:
        subprocess.run(cmd, timeout=150, capture_output=True)
    except subprocess.TimeoutExpired:
        pass
    return row.uid, os.path.exists(out) and os.path.getsize(out) > 10000

import cv2, mediapipe as mp
def measure(uid):
    path = f"{OUT}/clips/{uid}.mp4"
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
    ap, wd, n = [], [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1
        res = fm.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            ap.append(np.nan); wd.append(np.nan); continue
        L = res.multi_face_landmarks[0].landmark
        p = lambda i: np.array([L[i].x * fr.shape[1], L[i].y * fr.shape[0]])
        mw = np.linalg.norm(p(61) - p(291))
        fw = np.linalg.norm(p(234) - p(454))
        ap.append(np.linalg.norm(p(13) - p(14)) / max(mw, 1e-6))
        wd.append(mw / max(fw, 1e-6))
    fm.close(); cap.release()
    ap, wd = np.array(ap), np.array(wd)
    ok = ~np.isnan(ap)
    if ok.sum() < 20:
        return None
    a, w = ap[ok], wd[ok]
    vel = np.nanmean(np.abs(np.diff(ap))) * fps
    return dict(uid=uid, frames=n, face_rate=ok.mean(), fps_dl=fps,
                ap_range=np.percentile(a, 95) - np.percentile(a, 5), ap_std=a.std(),
                ap_mean=a.mean(), ap_speed=vel, width_std=w.std(), width_mean=w.mean())

rows = list(sel.itertuples())
with cf.ThreadPoolExecutor(8) as ex:
    got = dict(ex.map(download, rows))
print("downloaded", sum(got.values()), "/", len(got), flush=True)

feats = []
with cf.ThreadPoolExecutor(6) as ex:
    for r in ex.map(measure, [u for u, ok in got.items() if ok]):
        if r:
            feats.append(r)
pd.DataFrame(feats).to_csv(f"{OUT}/articulation_features.csv", index=False)
print("measured", len(feats), flush=True)
