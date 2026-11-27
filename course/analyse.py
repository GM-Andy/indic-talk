"""Course mini-cycle analysis (research/course/PREREG_COURSE.md).

Reads course/diag.py outputs (syncnet.csv, stable.csv, synch.csv) and course/eval_fix.py
outputs (eval_*.csv). Evaluation half only (calib == 0). For every judge x condition:
gap en-ja (SD of en under that condition), change vs stock with a paired speaker bootstrap,
Japanese (and Korean) rejection at the 10th percentile of English, swap AUC all and ja.
Writes OUT/diag_table.csv, OUT/fix_table.csv, OUT/fix_seeds.csv.
Usage: python course/analyse.py --diag DIR[,DIR] --eval DIR --out DIR [--B 2000]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--diag", default="")
ap.add_argument("--eval", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--all_clips", action="store_true", help="include calibration speakers (smoke only)")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stats(d):
    """d: rows of one condition. -> dict of metrics."""
    en, ja, ko = (d[d.lang == l] for l in ("en", "ja", "ko"))
    sd = en.score.std()
    cut = np.nanpercentile(en.score, 10) if len(en) else np.nan
    out = dict(gap_ja=(en.score.mean() - ja.score.mean()) / sd, gap_ko=(en.score.mean() - ko.score.mean()) / sd,
               rej_ja=float((ja.score < cut).mean()), rej_ko=float((ko.score < cut).mean()),
               mean_en=en.score.mean(), sd_en=sd)
    if "score_swap" in d and d.score_swap.notna().any():
        out["auc_all"] = auc(d.score.values, d.score_swap.values)
        out["auc_ja"] = auc(ja.score.values, ja.score_swap.values)
        out["auc_en"] = auc(en.score.values, en.score_swap.values)
    return out


def boot_table(df, ref, group_col="cond"):
    """Speaker bootstrap within language, same draw for every condition (paired)."""
    df = df[df.lang.isin(["en", "ja", "ko", "zh", "hi"])]
    conds = list(df[group_col].unique())
    spk = {l: g.speaker.unique() for l, g in df.groupby("lang")}
    by = {c: {(l, s): g for (l, s), g in d.groupby(["lang", "speaker"])} for c, d in df.groupby(group_col)}
    est = {c: stats(df[df[group_col] == c]) for c in conds}
    rng = np.random.default_rng(0)
    draws = {c: [] for c in conds}
    for _ in range(A.B):
        pick = [(l, s) for l, ss in spk.items() for s in rng.choice(ss, len(ss))]
        for c in conds:
            parts = [by[c][k] for k in pick if k in by[c]]
            draws[c].append(stats(pd.concat(parts)))
    rows = []
    for c in conds:
        D = pd.DataFrame(draws[c]); R = pd.DataFrame(draws[ref]) if ref in draws else None
        row = {group_col: c, "n_en": int((df[(df[group_col] == c)].lang == "en").sum()),
               "n_ja": int((df[(df[group_col] == c)].lang == "ja").sum())}
        for k, v in est[c].items():
            row[k] = v
            row[k + "_lo"], row[k + "_hi"] = np.nanpercentile(D[k], [2.5, 97.5])
            if R is not None and k in R and k in ("gap_ja", "rej_ja", "auc_all", "auc_ja", "gap_ko"):
                dd = D[k].values - R[k].values
                row["d_" + k] = v - est[ref][k]
                row["d_" + k + "_lo"], row["d_" + k + "_hi"] = np.nanpercentile(dd, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


if A.diag:
    tabs = []
    for d in A.diag.split(","):
        for f in sorted(glob.glob(f"{d}/*.csv")):
            name = os.path.basename(f)
            if name not in ("syncnet.csv", "stable.csv", "synch.csv"):
                continue
            df = pd.read_csv(f, dtype={"speaker": str})
            if not A.all_clips:
                df = df[df.calib == 0]
            df = df[np.isfinite(df.score)]
            t = boot_table(df, "stock")
            t.insert(0, "judge", df.judge.iloc[0])
            tabs.append(t)
            print(df.judge.iloc[0], "done", flush=True)
    T = pd.concat(tabs)
    T.to_csv(f"{A.out}/diag_table.csv", index=False)
    cols = ["judge", "cond", "gap_ja", "gap_ja_lo", "gap_ja_hi", "d_gap_ja", "d_gap_ja_lo", "d_gap_ja_hi",
            "rej_ja", "auc_all", "auc_ja"]
    print(T[[c for c in cols if c in T]].round(3).to_string(index=False))

if A.eval:
    fs = sorted(glob.glob(f"{A.eval}/eval_*.csv"))
    E = pd.concat([pd.read_csv(f, dtype={"speaker": str}) for f in fs])
    if not A.all_clips:
        E = E[E.calib == 0]
    W = E.pivot_table(index=["uid", "lang", "speaker", "run"], columns="cond", values="score").reset_index()
    W = W.rename(columns={"true": "score", "swap": "score_swap"})
    W["gain_slope"] = (W["gain2"] - W["gain0.5"]) / np.log(4)  # LSE-C per log unit of motion gain
    t = boot_table(W, "pretrained_run", group_col="run")
    # invariance: mean gain slope in SD of English (own run)
    inv = W.groupby("run").apply(lambda d: d.gain_slope.mean() / d[d.lang == "en"].score.std()).rename("gain_slope_sd")
    t = t.merge(inv.reset_index(), on="run")
    t["arm"] = t.run.str.replace(r"_s\d+$", "", regex=True)
    t.to_csv(f"{A.out}/fix_seeds.csv", index=False)
    num = [c for c in t.columns if c not in ("run", "arm") and t[c].dtype != object]
    agg = t.groupby("arm")[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(f"{A.out}/fix_table.csv", index=False)
    show = ["run", "gap_ja", "gap_ja_lo", "gap_ja_hi", "rej_ja", "auc_all", "auc_ja", "gain_slope_sd"]
    print(t[[c for c in show if c in t]].round(3).to_string(index=False))
