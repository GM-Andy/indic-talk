"""Speed and mouth-amplitude ladders (prereg research/swarm/PREREG_DOSE.md).
Input: DIR with rt-ladder-core-<version>/streams.csv (24_streams on each materialised version, CONDS=v_null).
Speed slope: in-sync score (English-SD of r100) on log(rate) over single-pass rates r076..r132, excluding
r100 (untouched) and r1null (double processed); per-speaker OLS slope, speaker bootstrap B=2000.
Run: python research/swarm/ladder_analyse.py DIR > research/swarm/ladder.out
"""
import sys, glob, os
import numpy as np, pandas as pd
rng = np.random.default_rng(5); B = 2000
RATES = {"r076": .76, "r087": .87, "r099": .99, "r101": 1.01, "r115": 1.15, "r132": 1.32}
K = {"k1null": 1.0, "k140": 1.4, "k170": 1.7, "k200": 2.0}

def auc(p, n):
    r = pd.Series(np.r_[p, n]).rank().to_numpy()
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))

def load(d):
    out = []
    for f in glob.glob(os.path.join(d, "rt-ladder-core-*/streams.csv")):
        v = f.split("rt-ladder-core-")[1].split("/")[0]
        x = pd.read_csv(f, on_bad_lines="skip"); x = x[x.error.isna()]
        s = x[x.judge == "synchformer"]
        x = pd.concat([x[x.judge != "synchformer"], s.assign(score=np.fmax(s.p_true, s.p_corr))])
        out.append(x.assign(version=v))
    d = pd.concat(out); d["spk"] = d.lang + "_" + d.speaker_id.astype(str)
    return d.dropna(subset=["score"])

def boot(s):
    s = np.asarray(s); bs = s[rng.integers(0, len(s), (B, len(s)))].mean(1)
    return s.mean(), *np.percentile(bs, [2.5, 97.5])

def slopes(g, doses, logx=True):
    p = g[(g.pair == "pos") & g.version.isin(doses)].copy()
    p["x"] = np.log(p.version.map(doses)) if logx else p.version.map(doses)
    res = {}
    for spk, h in p.groupby("spk"):
        if h.x.nunique() >= 3:
            res[spk] = np.polyfit(h.x, h.z, 1)[0]
    return pd.Series(res)

d = load(sys.argv[1]); rows = []
for j, g in d.groupby("judge"):
    sd = g[(g.version == "r100") & (g.pair == "pos") & (g.lang == "en")].score.std()
    g = g.assign(z=g.score / sd)
    r = dict(judge=j, n=g[g.pair == "pos"].uid.nunique())
    sl = slopes(g, RATES)
    lang = sl.index.str[:2]
    r["speed_slope"], r["lo"], r["hi"] = boot(sl)
    for L in sorted(set(lang) - {"en"}):
        a, b = sl[lang == L].to_numpy(), sl[lang == "en"].to_numpy()
        if len(a) > 4:
            bi = a[rng.integers(0, len(a), (B, len(a)))].mean(1) - b[rng.integers(0, len(b), (B, len(b)))].mean(1)
            r[f"slope_{L}_m_en"] = a.mean() - b.mean(); r[f"slope_{L}_lo"], r[f"slope_{L}_hi"] = np.percentile(bi, [2.5, 97.5])
    pos = g[g.pair == "pos"].pivot_table(index="spk", columns="version", values="z", aggfunc="mean")
    if {"r099", "r101"} <= set(pos): r["r101_m_r099"], r["r101_lo"], r["r101_hi"] = boot((pos.r101 - pos.r099).dropna())
    if {"r099", "r101", "r100"} <= set(pos): r["proc_cost"], r["proc_lo"], r["proc_hi"] = boot(((pos.r099 + pos.r101) / 2 - pos.r100).dropna())
    if {"r1null", "r100"} <= set(pos): r["r1null_m_r100"] = (pos.r1null - pos.r100).mean()
    ks = slopes(g, K, logx=False)
    if len(ks) > 4: r["warp_slope"], r["warp_lo"], r["warp_hi"] = boot(ks)
    for v in ["r076", "r100", "r132", "k1null", "k200"]:
        gv = g[g.version == v]
        if (gv.pair == "swap").any(): r[f"auc_{v}"] = auc(gv[gv.pair == "pos"].score, gv[gv.pair == "swap"].score)
    rows.append(r)
T = pd.DataFrame(rows); pd.set_option("display.width", 300)
T.round(3).to_csv(os.path.join(os.path.dirname(__file__), "ladder_table.csv"), index=False)
print(T.round(2).T.to_string())
