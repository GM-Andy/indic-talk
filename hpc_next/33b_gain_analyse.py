"""Motion-gain transfer function per judge (prereg PREREG_INTERNALS.md, task I4). CPU.

Usage: python 33b_gain_analyse.py RESULTS SAMPLE [BOOT]
Reads from RESULTS (all optional, each judge is analysed if present):
  judges_extra.csv                  20_more_judges on GAIN_DIR (score per uid x g-version)
  stable_gain/<uid>__g*.npz          25_embed_dump on GAIN_DIR (StableSyncNet unit embeddings)
  synch_internals_<exp>.csv          31_synch_internals on GAIN_DIR (cond == stock_reimpl)
  syncnet_gain.csv                   from 30b (internals_gain.csv), SyncNet in-memory gains
Per judge and language: mean score at each gain, and the elasticity d log(score) / d log(alpha)
over alpha in {0.5, 1, 1.5} (per clip, then averaged; Synchformer: d margin / d log alpha, since
its margin is already a log quantity). Speaker bootstrap CIs. Writes RESULTS/gain_summary.csv.
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import internals_lib as L  # noqa: E402

RES, SAMPLE = Path(sys.argv[1]), sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
s = L.headline_keep(pd.read_csv(SAMPLE, dtype={"uid": str})); s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
tabs = []
if (RES / "judges_extra.csv").exists():
    j = pd.read_csv(RES / "judges_extra.csv"); j = j[j.error.isna() & (j.audio_shift == 0)]
    j["gain"] = j.version.str[1:].astype(float) / 100; j["log_score"] = True
    tabs.append(j[["uid", "judge", "gain", "score", "log_score"]])
st = glob.glob(str(RES / "stable_gain" / "*__g*.npz"))
if st:
    rows = []
    for f in st:
        u, g = Path(f).stem.split("__"); z = np.load(f)
        rows.append(dict(uid=u, judge="stable_syncnet", gain=int(g[1:]) / 100, score=L.lse_cos(L.unit(z["v"].astype(np.float32)), L.unit(z["a"].astype(np.float32)))[0], log_score=True))
    tabs.append(pd.DataFrame(rows))
for f in glob.glob(str(RES / "synch_internals_*.csv")):
    d = pd.read_csv(f); d = d[d.cond == "stock_reimpl"].copy()
    d = d[d.version.str.startswith("g")]
    d["gain"] = d.version.str[1:].astype(float) / 100
    for m in ("m0", "mzp"):
        x = d[["uid", "gain"]].copy(); x["score"] = d[m]; x["judge"] = f"synchformer_{d.exp.iloc[0]}_{m}"; x["log_score"] = False
        tabs.append(x)
if (RES / "syncnet_gain.csv").exists():
    d = pd.read_csv(RES / "syncnet_gain.csv"); d["judge"] = "syncnet_v2"; d["score"] = d.conf; d["log_score"] = True
    tabs.append(d[["uid", "judge", "gain", "score", "log_score"]])
T = pd.concat(tabs).merge(s[["uid", "lang", "speaker"]], on="uid")
out = []
for jd, x in T.groupby("judge"):
    logs = bool(x.log_score.iloc[0])
    for (l, g), q in x.groupby(["lang", "gain"]):
        out.append(dict(judge=jd, lang=l, gain=g, mean=float(q.score.mean()), n=len(q)))
    p = x[x.gain > 0].copy(); p["lg"] = np.log(p.gain)
    p["y"] = np.log(p.score.clip(lower=1e-4)) if logs else p.score

    def el(qq):
        sl = [np.polyfit(c.lg, c.y, 1)[0] for _, c in qq.groupby("uid") if c.gain.nunique() >= 2]
        return float(np.mean(sl)) if sl else np.nan
    for l, q in p.groupby("lang"):
        e = L.boot(q, el, B)
        out.append(dict(judge=jd, lang=l, gain="elasticity", mean=e[0], lo=e[1], hi=e[2], n=q.uid.nunique()))
    # does a gain of alpha on English reproduce the Japanese mean? (equivalent-gain)
    m = x.groupby(["lang", "gain"]).score.mean().unstack()
    if "en" in m.index and "ja" in m.index and 1.0 in m.columns:
        ja1 = m.loc["ja", 1.0]; en = m.loc["en"].dropna()
        out.append(dict(judge=jd, lang="ja", gain="en_gain_matching_ja_mean",
                        mean=float(np.interp(ja1, en.values, en.index.values)) if en.is_monotonic_increasing else np.nan))
pd.DataFrame(out).to_csv(RES / "gain_summary.csv", index=False)
print(pd.DataFrame(out).query("gain == 'elasticity'").to_string())
