"""Assemble one tidy per-clip table of official-pipeline judge scores on real (in-sync) clips.

Inputs (RAW dir), all produced earlier by the official syncnet_python maths (LSE-C = median minus
min of the offset-averaged distance over +-15 frames), StableSyncNet and Synchformer:
  TalkVid   tv_lsec.csv (archive/causal-study research/judge/results/tv577), tv_judges.csv
            (hpc_next/results_hpc/judges.csv). r100 = unedited clip, audio_shift 0.
  MultiTalk mt_kaggle_{prev,s0,s1}.csv (Kaggle kernel iztanmaymohan/mt-rep-judges-full and dataset
            mt-rep-prev), mt_sample.csv (replication/mt_sample.csv). Validity rule from
            PREREG_REPLICATION.md: face_rate >= 0.6, n_frames >= 100, first n_target per language.
  VoxBlink2 vbA_*.csv (Split A only; Split B is held out), vb2A_sample.csv.
Output: one row per clip: dataset, uid, lang, cluster (speaker or video id used for bootstrap),
lsec, lsed, sn_offset, ssn (StableSyncNet score), sf (Synchformer score as each pipeline stores it).
Usage: python assemble_scores.py RAW OUT.csv
"""
import sys
from pathlib import Path

import pandas as pd

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])


def wide(j, uid_col="uid"):
    out = {}
    for jd, col in (("syncnet_v2", None), ("stable_syncnet", "ssn"), ("synchformer", "sf")):
        g = j[j.judge == jd].drop_duplicates(uid_col).set_index(uid_col)
        if col is None:
            out["lsec"], out["sn_offset"] = g.score, g.pred_offset
            out["lsed"] = g["dist"] if "dist" in g else float("nan")
        else:
            out[col] = g.score
    return pd.DataFrame(out)


# TalkVid
l = pd.read_csv(RAW / "tv_lsec.csv")
l = l[(l.judge == "lsec_official") & (l.version == "r100") & (l.audio_shift == 0)]
tj = pd.read_csv(RAW / "tv_judges.csv")
tj = tj[(tj.version == "r100") & (tj.audio_shift == 0) & tj.error.isna()]
tw = wide(tj)
tv = l[["uid", "lang", "speaker_id", "raw"]].rename(columns={"speaker_id": "cluster"}).set_index("uid")
tv["lsec"] = tv.pop("raw")  # identical maths to tw.lsec (r = 0.9994); keep the lsec_official file
tv = tv.join(tw.drop(columns=["lsec"]), how="left").reset_index()
tv["cluster"] = "tv_spk" + tv.cluster.astype("Int64").astype(str)
tv["dataset"] = "TalkVid"

# MultiTalk
mj = pd.concat([pd.read_csv(RAW / f) for f in ("mt_kaggle_s0.csv", "mt_kaggle_s1.csv", "mt_kaggle_prev.csv")])
meta = mj[mj.judge == "timing"].drop_duplicates("uid")
valid = set(meta[(meta.face_rate >= 0.6) & (meta.n_frames >= 100)].uid)
s = pd.read_csv(RAW / "mt_sample.csv")
s = s[s.uid.isin(valid)].sort_values(["lang", "rank"])
s = s[s.groupby("lang").cumcount() < s.n_target]
mw = wide(mj[mj.pair == "true"])
mt = s[["uid", "lang", "youtube_id"]].rename(columns={"youtube_id": "cluster"}).set_index("uid").join(mw).reset_index()
mt["cluster"] = "mt_vid" + mt.cluster
mt["dataset"] = "MultiTalk"

# VoxBlink2 Split A
vj = pd.concat([pd.read_csv(p) for p in sorted(RAW.glob("vbA_*.csv"))])
vj = vj[(vj.pair == "true") & vj.error.isna()]
vs = pd.read_csv(RAW / "vb2A_sample.csv")
vw = wide(vj)
vb = vs[["uid", "lang", "youtube_id"]].rename(columns={"youtube_id": "cluster"}).drop_duplicates("uid")
vb = vb.set_index("uid").join(vw, how="inner").reset_index()
vb["cluster"] = "vb_spk" + vb.cluster
vb["dataset"] = "VoxBlink2-A"

cols = ["dataset", "uid", "lang", "cluster", "lsec", "lsed", "sn_offset", "ssn", "sf"]
d = pd.concat([tv[cols], mt[cols], vb[cols]], ignore_index=True)
d = d[d.lsec.notna()]
d.to_csv(OUT, index=False, float_format="%.5g")
print(d.groupby("dataset").agg(clips=("uid", "size"), clusters=("cluster", "nunique"), langs=("lang", "nunique")))
