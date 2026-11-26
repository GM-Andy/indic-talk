"""Prepare TalkVid-Bench (public, Hugging Face) en and ja clips as r100 versions for 17_viseme_windows.

Exploratory stand-in for the private 48-clip Kaggle sample. Per clip:
  1. download TalkVid-bench/language/videos_w_audios/<Language>/<id>.mp4 from FreedomIntelligence/TalkVid
  2. official syncnet_python run_pipeline (S3FD + IoU tracker, 25 fps, 224 crop)
  3. keep the track with the highest SyncNet confidence (as syncnet_kaggle_bridge does)
  4. write $WORK/versions/<uid>/r100.mp4 (track frames) and r100.wav (the track's own audio, 16 kHz mono)
Writes $RESULTS/judge_sample.csv (uid, group, speaker_id) and $RESULTS/bench_prep.csv.
Env: WORK, RESULTS, SYNCNET_PY_DIR, BENCH_TABLE, CLIP_DIR (optional), N_CLIPS (0 = all, else per language).
"""
import glob
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
SN = os.environ["SYNCNET_PY_DIR"]
WORK, RESULTS = Path(os.environ["WORK"]), Path(os.environ["RESULTS"])
VER, TMP = WORK / "versions", WORK / "sn_tmp"
for p in (VER, TMP, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

tab = pd.read_csv(os.environ.get("BENCH_TABLE", HERE / "bench_en_ja.csv"))
n = int(os.environ.get("N_CLIPS", "0"))
if n:
    tab = tab.groupby("group").head(n)
sys.path.insert(0, SN)
os.chdir(SN)
import SyncNetInstance  # noqa: E402

sn = SyncNetInstance.SyncNetInstance()
sn.loadParameters(f"{SN}/data/syncnet_v2.model")


class Opt:
    batch_size, vshift = 20, 15


def frames_of(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr if fr.shape[:2] == (224, 224) else cv2.resize(fr, (224, 224)))
    cap.release()
    return out


CLIP_DIR = os.environ.get("CLIP_DIR", "")   # local <uid>.mp4 files instead of Hugging Face
LANG = {"en": "English", "ja": "Japanese"}
rows = []
for r in tab.itertuples():
    dest = VER / r.uid
    mp4, wav = dest / "r100.mp4", dest / "r100.wav"
    if mp4.exists() and wav.exists():
        rows.append(dict(uid=r.uid, ok=True, note="cached"))
        continue
    try:
        src = str(Path(CLIP_DIR) / f"{r.uid}.mp4") if CLIP_DIR else hf_hub_download("FreedomIntelligence/TalkVid", repo_type="dataset",
                              filename=f"TalkVid-bench/language/videos_w_audios/{LANG[r.group]}/{r.uid}.mp4")
        tmp = TMP / r.uid
        shutil.rmtree(tmp, ignore_errors=True)
        sys.argv = ["run_pipeline.py", "--videofile", src, "--reference", r.uid, "--data_dir", str(tmp),
                    "--min_face_size", "40", "--min_track", "25"]
        runpy.run_path(f"{SN}/run_pipeline.py", run_name="__main__")
        tracks = sorted(glob.glob(f"{tmp}/pycrop/{r.uid}/*.avi"))
        if not tracks:
            raise RuntimeError("no face track")
        best, conf = tracks[0], -1e9
        if len(tracks) > 1:
            for tr in tracks:
                o = Opt(); o.tmp_dir, o.reference = str(tmp / "pick"), r.uid
                os.makedirs(o.tmp_dir, exist_ok=True)
                _, c, _ = sn.evaluate(o, videofile=tr)
                if c > conf:
                    best, conf = tr, float(c)
        fr = frames_of(best)
        dest.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25, (224, 224))
        for f in fr:
            vw.write(f)
        vw.release()
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", best, "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav)], check=True)
        src_n = int(cv2.VideoCapture(src).get(cv2.CAP_PROP_FRAME_COUNT))
        rows.append(dict(uid=r.uid, ok=True, tracks=len(tracks), frames=len(fr), src_frames_24fps=src_n))
        print(f"{r.uid}: {len(tracks)} tracks, {len(fr)} frames", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    except Exception as e:
        rows.append(dict(uid=r.uid, ok=False, note=f"{type(e).__name__}: {e}"[:150]))
        print(f"{r.uid}: FAILED {e}"[:200], flush=True)

pd.DataFrame(rows).to_csv(RESULTS / "bench_prep.csv", index=False)
ok = {x["uid"] for x in rows if x["ok"]}
tab[tab.uid.isin(ok)].to_csv(RESULTS / "judge_sample.csv", index=False)
print(f"prepared {len(ok)} / {len(tab)} clips", flush=True)
