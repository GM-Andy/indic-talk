"""Processing-matched speed ladder and stronger mouth warps (red-team fix, research/swarm/redteam_verdict.md).

Why: the old speed null r1null is double-processed (RIFE twice, atempo 2.0 then 0.5) and alone costs
SyncNet -0.51 SD, so r132 vs r1null overstated the speed effect. Here every speed version goes through
ONE RIFE pass and ONE atempo pass, including two near-null rates (r099, r101) that carry the same
processing at almost no speed change. The causal speed slope is then read across single-pass rates only.
Warps k170, k200 extend the mouth-amplitude dose (k140 reached only 1.13x opening); k1null is their null.

Reuses retime / audio_for / warp_mouth / write_video from 07_interventions.py unchanged.
Input:  WORK/preprocessed/<uid>.npy (224 crops) and .wav, uids from SAMPLE (judge_sample.csv).
Output: OUT_VERSIONS/<uid>/<version>.{mp4,wav}; existing WORK/versions files for LINK versions are
symlinked in, so one directory serves every scorer (VERSIONS_DIR=OUT_VERSIONS).
Env: OUT_VERSIONS, SAMPLE, NEW (default r087,r099,r101,r115,k170,k200), LINK (r076,r100,r132,r1null,k1null,k140),
SHARD i/k, LIMIT (clips per language, 0 = all). Resumable.
"""
import importlib.util, os, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("iv", HERE / "07_interventions.py")
iv = importlib.util.module_from_spec(spec); spec.loader.exec_module(iv)
import common  # noqa: E402

WORK = common.work_dir()
SRC, OUT = WORK / "versions", Path(os.environ["OUT_VERSIONS"])
PRE = WORK / "preprocessed"
NEW = [v for v in os.environ.get("NEW", "r087,r099,r101,r115,k170,k200").split(",") if v]
LINK = [v for v in os.environ.get("LINK", "r076,r100,r132,r1null,k1null,k140").split(",") if v]
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
LIMIT = int(os.environ.get("LIMIT", "0"))

s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
if LIMIT > 0:
    s = s.groupby("group").head(LIMIT)
mine = s.iloc[si::sk]
model = iv.load_rife() if any(v.startswith("r") for v in NEW) else None
print(f"shard {si}/{sk}: {len(mine)} clips, new {NEW}, link {LINK}", flush=True)
rows = []
for n, r in enumerate(mine.itertuples(), 1):
    dest = OUT / r.uid; dest.mkdir(parents=True, exist_ok=True)
    npy, wav = PRE / f"{r.uid}.npy", PRE / f"{r.uid}.wav"
    made, err = 0, ""
    try:
        for v in LINK:
            for ext in ("mp4", "wav"):
                src, dst = SRC / r.uid / f"{v}.{ext}", dest / f"{v}.{ext}"
                if src.exists() and not dst.exists():
                    dst.symlink_to(src)
        crops, lm = np.load(npy), None
        for v in NEW:
            mp4, vwav = dest / f"{v}.mp4", dest / f"{v}.wav"
            if mp4.exists() and vwav.exists() and mp4.stat().st_size > 1000:
                made += 1
                continue
            if v.startswith("r"):
                rate = int(v[1:]) / 100
                frames = iv.retime(crops, model, rate)
                iv.audio_for(wav, vwav, int(round(len(frames) / 25 * 16000)), r=rate)
            else:
                k = int(v[1:]) / 100
                if lm is None:
                    lm = common.mp_landmarks(crops)
                frames = iv.warp_mouth(crops, lm, k)
                shutil.copyfile(wav, vwav)
            iv.write_video(mp4, frames)
            made += 1
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:150]
    rows.append(dict(uid=r.uid, group=r.group, made=made, error=err))
    if n % 10 == 0:
        print(f"{n}/{len(mine)}", flush=True)
out = Path(os.environ.get("RESULTS", ".")) / f"speed_ladder_{si}of{sk}.csv"
pd.DataFrame(rows).to_csv(out, index=False)
d = pd.DataFrame(rows)
print("done:", (d.made == len(NEW)).sum(), "of", len(d), "clips complete; errors:", (d.error != "").sum(), flush=True)
print(d[d.error != ""].error.value_counts().head(10).to_string(), flush=True)
if (d.made == len(NEW)).mean() >= 0.95:
    (OUT / f"DONE_{si}of{sk}").write_text("ok\n")
