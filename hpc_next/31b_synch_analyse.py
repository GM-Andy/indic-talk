"""Synchformer internals analysis, CPU (prereg PREREG_INTERNALS.md, I6 to I8).

Usage: python 31b_synch_analyse.py RESULTS SAMPLE [BOOT]
Reads RESULTS/synch_internals_<exp>.csv, synch_lens_<exp>.csv, synch_attn_<exp>.csv (r100 rows).
I6 metric check: en-ja gap (English SD units) for p0 (what judges.csv reports), pzp, m0, mzp,
   entropy and near-mass. A gap that exists in the margin but not in p0 is ceiling or prior masking.
I7 logit lens: the same gaps after the input and after blocks 1 to 3.
I7b attention: OFF-token mass on visual vs audio tokens per layer, per language.
I8 interventions: dgap = gap(condition) - gap(stock) for every condition, and the mean change
   in the margin per language (does visual gain move the margin, i.e. is the judge amplitude sensitive?).
Writes RESULTS/synch_summary.json.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import internals_lib as L  # noqa: E402

RES, SAMPLE = Path(sys.argv[1]), sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
OUTD = Path(sys.argv[4]) if len(sys.argv) > 4 else RES
OUTD.mkdir(parents=True, exist_ok=True)
s = pd.read_csv(SAMPLE, dtype={"uid": str}); s = L.headline_keep(s); s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
METRICS = ["p0", "pzp", "m0", "mzp", "ent", "near"]
L2 = ["ja", "ko", "zh", "hi"]
R = {}
def read_parts(stem):
    """RES/<stem>.csv if present, else the concatenated RES/<stem>.partNN.csv shards (collector output)."""
    f = RES / f"{stem}.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"uid": str})
    ps = sorted(glob.glob(str(RES / f"{stem}.part*.csv")))
    return pd.concat([pd.read_csv(p, dtype={"uid": str}) for p in ps]).drop_duplicates() if ps else None


exps = sorted({Path(f).name[len("synch_internals_"):-4].split(".part")[0]
               for f in glob.glob(str(RES / "synch_internals_*.csv"))})
for exp in exps:
    d = read_parts(f"synch_internals_{exp}")
    d = d[d.version == "r100"].merge(s[["uid", "lang", "speaker"]], on="uid")
    st = d[d.cond == "stock_reimpl"]
    r = {"fidelity_max_abs_dlogit": float(st.fidelity_maxabs.max()), "n": st.groupby("lang").uid.size().to_dict()}
    langs = [l for l in L2 if (st.lang == l).sum() >= 5]
    r["I6_gaps"] = {m: {l: L.fmt(L.boot(st, L.gap(m, l), B)) for l in langs} for m in METRICS}
    r["I6_geometry_means"] = st.groupby("lang")[["v_norm", "v_dyn", "v_stat", "v_aniso", "a_norm", "a_dyn", "a_stat", "a_aniso"]].mean().round(4).to_dict()
    ln = read_parts(f"synch_lens_{exp}")
    if ln is not None:
        ln = ln[ln.version == "r100"].merge(s[["uid", "lang", "speaker"]], on="uid")
        r["I7_lens"] = {int(k): {m: {l: L.fmt(L.boot(x, L.gap(m, l), max(200, B // 5))) for l in langs} for m in ("m0", "mzp", "near")}
                        for k, x in ln.groupby("layer")}
    at = read_parts(f"synch_attn_{exp}")
    if at is not None:
        at = at[at.version == "r100"].merge(s[["uid", "lang"]], on="uid")
        r["I7b_attn"] = at.groupby(["layer", "lang"])[["vis", "aud", "off", "mod"]].mean().round(4).reset_index().to_dict("records")
    I8 = {}
    piv = {m: d.pivot_table(index="uid", columns="cond", values=m) for m in ("m0", "mzp", "near")}
    for cond in sorted(set(d.cond) - {"stock_reimpl"}):
        x = d[d.cond == cond]
        I8[cond] = {f"dgap_{m}_{l}": L.fmt(L.boot(pd.concat([st, x]), lambda q, m=m, l=l, cond=cond: L.gap(m, l)(q[q.cond == cond]) - L.gap(m, l)(q[q.cond == "stock_reimpl"]), max(200, B // 5)))
                    for m in ("mzp",) for l in langs}
        for m in ("m0", "mzp", "near"):
            dd = (piv[m][cond] - piv[m]["stock_reimpl"]).rename("delta").reset_index().merge(s[["uid", "lang"]], on="uid")
            I8[cond][f"mean_delta_{m}"] = dd.groupby("lang").delta.mean().round(4).to_dict()
    r["I8_interventions"] = I8
    R[exp] = r
    print(exp, json.dumps(r["I6_gaps"], indent=0)[:1500], flush=True)
json.dump(R, open(OUTD / "synch_summary.json", "w"), indent=1, default=str)
print("wrote", OUTD / "synch_summary.json")
