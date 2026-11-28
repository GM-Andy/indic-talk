"""Speaker-bootstrap CIs for the motion-direction erasure (course/erase.py output).

Reads OUT/erase_scores.csv. For each half (calib 1 = the English speakers the eraser was fitted
on plus the other calibration-half speakers; calib 0 = held-out speakers, never seen by the
fit) and each condition: en minus ja (and ko) gap in SD of English, change vs stock (paired
speaker bootstrap within language, same draws for every condition), Japanese rejection at the
10%-English bar, swap AUC (all, ja), Japanese false rejects at the cutoff that accepts 1% of
swapped pairs, and the motion-gain slope (score change from gain 0.5 to 2, per log unit, in SD
of English). Rank selection should use calib 1; calib 0 is the report.
Writes OUT/erase_ci_calib{0,1}.csv.
Usage: python course/erase_ci.py --scores erase_scores.csv --out DIR [--B 2000]
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--conds", default="stock,leace,motion_1,motion_2,motion_4,motion_8,rand_1,rand_2,rand_4,rand_8,"
                "varpc_1,varpc_2,varpc_4,varpc_8")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
LANGS = ["en", "ja", "ko", "zh", "hi"]


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    r = pd.Series(np.r_[pos, neg]).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stats(d):
    en, ja, ko = (d[d.lang == l] for l in ("en", "ja", "ko"))
    sd = en.score.std()
    cut = np.percentile(en.score, 10)
    far1 = np.percentile(d.score_swap, 99)  # accept 1% of swapped pairs (all languages)
    return dict(gap_ja=(en.score.mean() - ja.score.mean()) / sd,
                gap_ko=(en.score.mean() - ko.score.mean()) / sd,
                rej_ja=float((ja.score < cut).mean()),
                frr1_ja=float((ja.score < far1).mean()), frr1_en=float((en.score < far1).mean()),
                auc_all=auc(d.score.values, d.score_swap.values),
                auc_ja=auc(ja.score.values, ja.score_swap.values),
                gain_slope_sd=float(((d.score_g2 - d.score_g05) / np.log(4)).mean() / sd))


D0 = pd.read_csv(A.scores, dtype={"speaker": str})
D0 = D0[D0.lang.isin(LANGS) & D0.cond.isin(A.conds.split(","))]
for half in (1, 0):
    df = D0[D0.calib == half]
    conds = [c for c in A.conds.split(",") if c in set(df.cond)]
    spk = {l: g.speaker.unique() for l, g in df[df.cond == "stock"].groupby("lang")}
    by = {c: {k: g for k, g in d.groupby(["lang", "speaker"])} for c, d in df.groupby("cond")}
    est = {c: stats(df[df.cond == c]) for c in conds}
    rng = np.random.default_rng(0)
    draws = {c: [] for c in conds}
    for _ in range(A.B):
        pick = [(l, s) for l, ss in spk.items() for s in rng.choice(ss, len(ss))]
        for c in conds:
            draws[c].append(stats(pd.concat([by[c][k] for k in pick if k in by[c]])))
    R = pd.DataFrame(draws["stock"])
    rows = []
    for c in conds:
        Dc = pd.DataFrame(draws[c])
        row = {"cond": c, "n_spk_en": len(spk["en"]), "n_spk_ja": len(spk["ja"])}
        for k, v in est[c].items():
            row[k] = v
            row[k + "_lo"], row[k + "_hi"] = np.nanpercentile(Dc[k], [2.5, 97.5])
            dd = Dc[k].values - R[k].values
            row["d_" + k] = v - est["stock"][k]
            row["d_" + k + "_lo"], row["d_" + k + "_hi"] = np.nanpercentile(dd, [2.5, 97.5])
        row["gap_ja_cut_pct"] = 100 * (1 - est[c]["gap_ja"] / est["stock"]["gap_ja"])
        g = (Dc.gap_ja.values / R.gap_ja.values)
        row["gap_ja_cut_pct_lo"], row["gap_ja_cut_pct_hi"] = 100 * (1 - np.nanpercentile(g, [97.5, 2.5]))
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(f"{A.out}/erase_ci_calib{half}.csv", index=False)
    show = ["cond", "gap_ja", "gap_ja_lo", "gap_ja_hi", "d_gap_ja_lo", "d_gap_ja_hi", "gap_ja_cut_pct",
            "gap_ja_cut_pct_lo", "gap_ja_cut_pct_hi", "rej_ja", "frr1_ja", "auc_all", "d_auc_all", "auc_ja",
            "gain_slope_sd"]
    print(f"== calib {half}", flush=True)
    print(T[show].round(3).to_string(index=False), flush=True)
