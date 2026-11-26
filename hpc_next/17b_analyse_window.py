"""Analysis for the Synchformer window sweep, exactly as pre-registered in PREREG_WINDOW.md.

Usage: python 17b_analyse_window.py results/synch_window.csv [--boot 2000]
Writes <csv stem>_summary.md and <csv stem>_summary.csv next to the input. CPU only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--mode", default="native")
args = ap.parse_args()

d = pd.read_csv(args.csv, dtype={"uid": str, "speaker_id": str})
n_err = d.error.notna().sum()
d = d[d.error.isna() & d.p_true.notna()].copy()
d = d[(d["mode"] == args.mode) | (d.S == 14)]
d["exact"] = (d.pred_off.round(2) == d.true_off.round(2)).astype(float)
d["pm1"] = ((d.pred_off - d.true_off).abs() <= 0.2 + 1e-6).astype(float)
d["err_sec"] = d.pred_off - d.true_off
# clip score = logit of the tile-mean probability of the true offset class
g = d.groupby(["uid", "group", "speaker_id", "cond", "S", "win_sec"], as_index=False).agg(
    p=("p_true", "mean"), exact=("exact", "mean"), pm1=("pm1", "mean"), err=("err_sec", "mean"))
g["score"] = np.log(g.p.clip(1e-4, 1 - 1e-4) / (1 - g.p.clip(1e-4, 1 - 1e-4)))
LANGS = [l for l in ("en", "ja", "hi", "ko", "zh") if l in set(g.group)]
WINS = sorted(g.S.unique(), reverse=True)


def stats(t):
    """Primary and secondary outcomes for one table t (rows of cond true+0.0 and swap)."""
    out = {}
    nat = t[t.cond == "true+0.0"]
    for s in WINS:
        x = nat[nat.S == s]
        en = x[x.group == "en"].score.values
        if len(en) < 5:
            continue
        cut = np.quantile(en, 0.10)
        for l in LANGS:
            y = x[x.group == l]
            if l != "en" and len(y):
                ja = y.score.values
                pooled = np.sqrt((en.var(ddof=1) * (len(en) - 1) + ja.var(ddof=1) * (len(ja) - 1))
                                 / (len(en) + len(ja) - 2))
                out[(s, l, "gap_sd")] = (en.mean() - ja.mean()) / pooled
            out[(s, l, "reject_at_en10")] = float((y.score.values < cut).mean()) if len(y) else np.nan
            out[(s, l, "mean_p0")] = y.p.mean()
            out[(s, l, "exact_acc0")] = y.exact.mean()
            out[(s, l, "pm1_acc0")] = y.pm1.mean()
            out[(s, l, "zero_point_sec")] = y.err.mean()
            sw = t[(t.cond == "swap") & (t.S == s) & (t.group == l)].score.values
            if len(sw) and len(y):     # AUC of true-audio vs swapped-audio score
                a = y.score.values
                out[(s, l, "swap_auc")] = ((a[:, None] > sw[None]).mean()
                                           + 0.5 * (a[:, None] == sw[None]).mean())
    sh = t[t.cond.str.startswith("true")]   # offset accuracy over all five offsets
    for s in WINS:
        for l in LANGS:
            y = sh[(sh.S == s) & (sh.group == l)]
            out[(s, l, "exact_acc_all")] = y.exact.mean()
    if ("ja" in LANGS) and len(WINS) > 1:     # trend of the en-ja gap with log window length
        xs = [np.log(float(nat[nat.S == s].win_sec.iloc[0])) for s in WINS if (s, "ja", "gap_sd") in out]
        ys = [out[(s, "ja", "gap_sd")] for s in WINS if (s, "ja", "gap_sd") in out]
        if len(xs) > 1:
            out[(0, "ja", "gap_slope_per_log_sec")] = np.polyfit(xs, ys, 1)[0]
    return out


point = stats(g)
rng = np.random.default_rng(0)
spk = {l: g[g.group == l].speaker_id.unique() for l in LANGS}
byspk = {k: v for k, v in g.groupby(["group", "speaker_id"])}
boots = []
for _ in range(args.boot):     # speaker-clustered bootstrap, resampling speakers within language
    parts = []
    for l in LANGS:
        for i, sp in enumerate(rng.choice(spk[l], len(spk[l]))):
            b = byspk[(l, sp)].copy()
            b["uid"] = b.uid + f"_{i}"
            parts.append(b)
    boots.append(stats(pd.concat(parts)))
rows = []
for k, v in point.items():
    bs = np.array([b.get(k, np.nan) for b in boots], float)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    rows.append(dict(S=k[0], lang=k[1], metric=k[2], value=v, ci_lo=lo, ci_hi=hi))
res = pd.DataFrame(rows)
res["win_sec"] = res.S.map(lambda s: (s + 1) * 8 / 25 if s else np.nan)
stem = Path(args.csv).with_suffix("")
res.to_csv(f"{stem}_summary.csv", index=False)

with open(f"{stem}_summary.md", "w") as f:
    f.write(f"# Synchformer window sweep ({args.mode} positions)\n\n")
    f.write(f"Clips scored: {g.uid.nunique()}; error rows: {n_err}. "
            f"95% CIs: speaker-clustered bootstrap, {args.boot} reps. No zero-point correction.\n\n")
    for m in ("gap_sd", "reject_at_en10", "zero_point_sec", "exact_acc0", "pm1_acc0", "exact_acc_all",
              "swap_auc", "mean_p0"):
        t = res[res.metric == m]
        if not len(t):
            continue
        f.write(f"## {m}\n\n| window (s) | " + " | ".join(LANGS) + " |\n|---|" + "---|" * len(LANGS) + "\n")
        for s in WINS:
            cells = []
            for l in LANGS:
                r = t[(t.S == s) & (t.lang == l)]
                cells.append("" if not len(r) else
                             f"{r.value.iloc[0]:.3g} [{r.ci_lo.iloc[0]:.3g}, {r.ci_hi.iloc[0]:.3g}]")
            f.write(f"| {(s + 1) * 8 / 25:.2f} | " + " | ".join(cells) + " |\n")
        f.write("\n")
    t = res[res.metric == "gap_slope_per_log_sec"]
    if len(t):
        r = t.iloc[0]
        f.write(f"en-ja gap slope per log(window s): {r.value:.3g} [{r.ci_lo:.3g}, {r.ci_hi:.3g}]\n")
print(open(f"{stem}_summary.md").read())
