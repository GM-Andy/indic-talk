"""Pass rule for fix A (decide.py outputs). Same rule as passrule.py: threshold = 99th pct of English
calibration-speaker swap scores; evaluation half only; paired speaker-clustered bootstrap vs stock.
Usage: python passrule_decide.py DECIDE_DIR EVAL_DIR OUT_CSV
"""
import sys, glob
import numpy as np, pandas as pd
DD, ED, OUT = sys.argv[1:4]
E = pd.concat([pd.read_csv(f, dtype={"speaker": str}) for f in glob.glob(f"{ED}/eval_pretrained_run.csv")])
cal = E.drop_duplicates("uid").set_index("uid").calib
st = E[E.cond.isin(["true", "swap"])].pivot_table(index="uid", columns="cond", values="score")
R = pd.read_csv(f"{DD}/evidence_rate.csv", dtype={"speaker": str})
R["calib"] = R.uid.map(cal)
R = R.dropna(subset=["calib"])
arms = {}
for s, g in R.groupby("seed"):
    g = g.copy(); g["true"], g["swap"] = g.rate_true, g.rate_swap; arms[f"evid_s{s}"] = g
g = R.groupby(["uid", "lang", "speaker", "calib"], as_index=False)[["rate_true", "rate_swap"]].mean()
g["true"], g["swap"] = g.rate_true, g.rate_swap; arms["evid_mean3"] = g
S = st.reset_index().merge(R.drop_duplicates("uid")[["uid", "lang", "speaker", "calib"]], on="uid")
arms["stock"] = S
W = []
for a, d in arms.items():
    tau = np.percentile(d[(d.lang == "en") & (d.calib == 0)].swap, 99)  # no calibration clips scored by decide.py: English eval swaps (no Japanese used)
    e = d[d.calib == 0].copy(); e["arm"] = a; e["rej"] = (e["true"] < tau).astype(float); e["acc"] = (e["true"] > e["swap"]).astype(float)
    W.append(e[["uid", "lang", "speaker", "arm", "rej", "acc"]])
W = pd.concat(W)
spk = {l: sorted(W[W.lang == l].speaker.unique()) for l in ("en", "ja")}
idx = {k: g for k, g in W.groupby(["lang", "speaker"])}
def stat(parts):
    d = pd.concat(parts); o = {}
    for a, g in d.groupby("arm"):
        for l in ("en", "ja"):
            h = g[g.lang == l]; o[(a, f"frr_{l}")] = h.rej.mean() * 100; o[(a, f"acc_{l}")] = h.acc.mean()
        o[(a, "acc_all")] = g.acc.mean()
    return pd.Series(o)
full = stat(list(idx.values())); rng = np.random.default_rng(0); dr = []
for _ in range(2000):
    pick = [(l, s) for l, ss in spk.items() for s in rng.choice(ss, len(ss))]
    dr.append(stat([idx[k] for k in pick if k in idx]))
dr = pd.DataFrame(dr); rows = []
for a in sorted(arms):
    r = {"arm": a}
    for m in ["frr_ja", "frr_en", "acc_all", "acc_ja"]:
        r[m] = full[(a, m)]
        if a != "stock":
            d = dr[(a, m)] - dr[("stock", m)]; r["d_" + m] = full[(a, m)] - full[("stock", m)]
            r["d_" + m + "_lo"], r["d_" + m + "_hi"] = np.nanpercentile(d, [2.5, 97.5])
    rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT, index=False); pd.set_option("display.width", 250)
print({l: len(s) for l, s in spk.items()}); print(T.round(3).to_string(index=False))
