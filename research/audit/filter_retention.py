"""Experiment 2: who do published SyncNet data filters remove?

LatentSync (arXiv 2412.09262, sec. 4, "Data preprocessing") and VoxDub (arXiv 2610.25259, sec. 3.1)
both shift each clip to SyncNet's best offset and discard clips with SyncNet confidence (LSE-C) < 3.0.
LSE-C is already the confidence at the best offset, so the offset correction is built in.
All clips here are real, unedited talking-face clips, so every removal is a removal of in-sync data.

Per dataset and language: retention at the threshold, excess removal versus English (points),
and a threshold sweep. 95% percentile CIs from a cluster bootstrap (speaker for TalkVid and
VoxBlink2, YouTube video for MultiTalk), resampling clusters within each language, B = 4000.
One-sided bootstrap p for "removal above English", Holm-adjusted within each dataset.
Robustness: the same on clips that StableSyncNet and Synchformer both accept at their own
per-dataset cutoff that rejects 10% of English (clips two newer judges consider fine).

Usage: python filter_retention.py SCORES.csv OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
B, TAU = 4000, 3.0
SWEEP = np.round(np.arange(0, 8.01, 0.25), 2)
rng = np.random.default_rng(20261207)
d = pd.read_csv(D)


def clusters(g):
    """List of per-cluster arrays of LSE-C."""
    return [x.to_numpy() for _, x in g.groupby("cluster").lsec]


def boot_draws(cl, n):
    """n bootstrap resamples, each the concatenation of resampled clusters."""
    k = len(cl)
    for _ in range(n):
        idx = rng.integers(0, k, k)
        yield np.concatenate([cl[i] for i in idx])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def analyse(df, tag):
    rows, sweep_rows = [], []
    for ds, g in df.groupby("dataset"):
        langs = sorted(g.lang.unique(), key=lambda l: (l != "en", l))
        CL = {l: clusters(g[g.lang == l]) for l in langs}
        # bootstrap retention at TAU and median LSE-C per language
        R = {l: np.empty(B) for l in langs}; M = {l: np.empty(B) for l in langs}
        S = {l: np.empty((B, len(SWEEP))) for l in langs}
        for l in langs:
            for b, x in enumerate(boot_draws(CL[l], B)):
                R[l][b] = np.mean(x >= TAU); M[l][b] = np.median(x)
                S[l][b] = (x[:, None] >= SWEEP[None]).mean(0)
        en = R["en"]
        ps = []
        for l in langs:
            x = g[g.lang == l].lsec.to_numpy()
            ret = np.mean(x >= TAU)
            exc = (1 - R[l]) - (1 - en)  # removal above English
            rows.append(dict(set=tag, dataset=ds, lang=l, n=len(x), clusters=len(CL[l]),
                             median_lsec=np.median(x), med_lo=np.quantile(M[l], .025), med_hi=np.quantile(M[l], .975),
                             retained=ret, ret_lo=np.quantile(R[l], .025), ret_hi=np.quantile(R[l], .975),
                             excess_removed=(1 - ret) - (1 - np.mean(g[g.lang == "en"].lsec >= TAU)),
                             exc_lo=np.quantile(exc, .025), exc_hi=np.quantile(exc, .975),
                             p_one_sided=np.nan if l == "en" else (np.sum(exc <= 0) + 1) / (B + 1)))
            for k, t in enumerate(SWEEP):
                v = S[l][:, k]
                sweep_rows.append(dict(set=tag, dataset=ds, lang=l, threshold=t,
                                       retained=np.mean(x >= t), lo=np.quantile(v, .025), hi=np.quantile(v, .975)))
        sub = [r for r in rows if r["dataset"] == ds and r["set"] == tag and r["lang"] != "en"]
        for r, a in zip(sub, holm([r["p_one_sided"] for r in sub])):
            r["p_holm"] = a
    return pd.DataFrame(rows), pd.DataFrame(sweep_rows)


# robustness subset: clips both newer judges accept at their own English-10% cutoff
keep = []
for ds, g in d.groupby("dataset"):
    ok = pd.Series(True, index=g.index)
    for c in ("ssn", "sf"):
        cut = np.nanquantile(g[g.lang == "en"][c], 0.10)
        ok &= g[c] >= cut
    keep.append(g[ok])
dr = pd.concat(keep)

main, sweep = analyse(d, "all_real_clips")
rob, _ = analyse(dr, "newer_judges_accept")
res = pd.concat([main, rob], ignore_index=True)
res.to_csv(OUT / "retention_at_3.csv", index=False, float_format="%.4f")
sweep.to_csv(OUT / "retention_sweep.csv", index=False, float_format="%.4f")

# composition: start from equal clips per language, what share of the filtered set is each language
comp = main.assign(share_after=lambda x: x.retained / x.groupby("dataset").retained.transform("sum"),
                   share_before=lambda x: 1 / x.groupby("dataset").lang.transform("size"))
comp[["dataset", "lang", "share_before", "share_after"]].to_csv(OUT / "composition_equal_start.csv", index=False, float_format="%.4f")

# pooled en/ja/ko/zh/hi across datasets (equal weight per dataset that has the language)
pool = []
for l in ["en", "ja", "zh", "ko", "hi"]:
    g = main[main.lang == l]
    pool.append(dict(lang=l, datasets=len(g), retained_mean=g.retained.mean(), excess_mean=g.excess_removed.mean()))
pd.DataFrame(pool).to_csv(OUT / "pooled_major_langs.csv", index=False, float_format="%.4f")

pd.set_option("display.width", 200)
show = res[["set", "dataset", "lang", "n", "clusters", "median_lsec", "retained", "ret_lo", "ret_hi",
            "excess_removed", "exc_lo", "exc_hi", "p_holm"]]
print(show.round(3).to_string(index=False))
print(pd.DataFrame(pool).round(3).to_string(index=False))
print("robustness subset sizes:", dr.groupby(["dataset", "lang"]).size().to_dict())
