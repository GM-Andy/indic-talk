"""Independent re-analysis of the 577-clip run (hpc_next/results_hpc, PR #5).

Written from scratch (does not import analysis_core) to check the START_HERE headline numbers.
Usage: python repro_headline.py <results_hpc dir> <team_per_clip.csv> <out dir>
Outputs: headline.csv (one row per judge x version x language) and contrast.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, T, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
B, RNG = 2000, np.random.default_rng(0)
LANGS = ["en", "ja", "hi", "ko", "zh"]


def load(name, tag):
    j = pd.read_csv(R / name, dtype={"uid": str})
    j["score"] = pd.to_numeric(j.score, errors="coerce")
    j = j[j.score.notna()].copy()
    if tag:
        j["judge"] = j.judge + tag
    return j


j = pd.concat([load("judges.csv", ""), load("judges_ft_ja.csv", "_ftja")])
asd = pd.read_csv(R / "asd.csv", dtype={"uid": str})
pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str})
drop = set(asd[asd.label_ai == "not_talking"].uid) | set(pre[pre.face_rate < 0.6].uid)
meta = pd.read_csv(R / "judge_sample.csv", dtype={"uid": str})
j = j[~j.uid.isin(drop)].merge(meta, on="uid", how="inner")
j["speaker_id"] = j.speaker_id.astype(str)
print("excluded clips:", len(drop), "| clips kept:", j.uid.nunique(),
      j.drop_duplicates("uid").group.value_counts().to_dict())


def stats(sub):
    """Rejection at the 10%-English cutoff and gap in English SD, for one judge x version, shift 0."""
    en = sub[sub.group == "en"].score.to_numpy()
    tau, mu, sd = np.quantile(en, 0.10), en.mean(), en.std(ddof=1)
    out = {}
    for L in LANGS:
        s = sub[sub.group == L].score.to_numpy()
        out[L] = ((s < tau).mean(), (mu - s.mean()) / sd)
    return out


rows = []
for (judge, ver), sub in j[j.audio_shift == 0].groupby(["judge", "version"]):
    if sub.group.nunique() < 2:
        continue
    pt = stats(sub)
    spk = {L: sub[sub.group == L].speaker_id.unique() for L in LANGS}
    by = {s: g for s, g in sub.groupby("speaker_id")}
    draws = []
    for _ in range(B):   # resample speakers within language
        idx = [by[s] for L in LANGS for s in RNG.choice(spk[L], len(spk[L]))]
        draws.append(stats(pd.concat(idx)))
    for L in LANGS:
        r = np.array([d[L][0] for d in draws]); g = np.array([d[L][1] for d in draws])
        rows.append(dict(judge=judge, version=ver, lang=L, n=int((sub.group == L).sum()),
                         reject=pt[L][0], reject_lo=np.percentile(r, 2.5), reject_hi=np.percentile(r, 97.5),
                         gap_sd=pt[L][1], gap_lo=np.percentile(g, 2.5), gap_hi=np.percentile(g, 97.5)))
h = pd.DataFrame(rows)
h.to_csv(OUT / "headline.csv", index=False)

# Within-clip contrast: score at true sync minus mean score at +-2 frames (80 ms).
# Separates "the judge cannot tell sync from 80 ms off" from "the judge's scores are just lower".
w = j.pivot_table(index=["judge", "version", "uid", "group", "speaker_id"], columns="audio_shift",
                  values="score").dropna().reset_index()
w["contrast"] = w[0] - (w[-2] + w[2]) / 2
w["win"] = (w[0] > w[-2]) & (w[0] > w[2])
c = (w.groupby(["judge", "version", "group"])
       .agg(n=("uid", "size"), level0=(0, "mean"), contrast=("contrast", "mean"), p_sync_best=("win", "mean"))
       .reset_index())
c.to_csv(OUT / "contrast.csv", index=False)

pd.set_option("display.width", 200)
show = h[h.version.isin(["r1null", "r100"])]
print(show.round(3).to_string(index=False))
print(c[c.version == "r1null"].round(3).to_string(index=False))
