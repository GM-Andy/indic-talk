"""Speaker-bootstrap summary of course/decide.py outputs (held-out clips as written by decide.py).

Scores are averaged over seeds per clip first (seed spread reported separately).
fixed budget: per N, en minus ja gap (SD of en), ja rejection at the 10%-English bar, swap AUC.
SPRT: per alpha and language, false rejects on true pairs, false accepts on swaps, windows used.
Ponder: per language, accuracy at p_match 0.5 on true and swapped pairs, expected windows.
Evidence rate: per language, mean per-window LLR at the best lag (true pairs).
Usage: python course/decide_ci.py --dir DECIDE_OUT --out DIR [--B 1000]
"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=1000)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
rng = np.random.default_rng(0)


def auc(p, n):
    r = pd.Series(np.r_[p, n]).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def boot(df, f):
    """f(df) -> dict. Speaker bootstrap within language."""
    est = f(df)
    groups = {k: g for k, g in df.groupby(["lang", "speaker"])}
    spk = {l: g.speaker.unique() for l, g in df.groupby("lang")}
    D = []
    for _ in range(A.B):
        pick = [(l, s) for l, ss in spk.items() for s in rng.choice(ss, len(ss))]
        D.append(f(pd.concat([groups[k] for k in pick])))
    D = pd.DataFrame(D)
    out = {}
    for k, v in est.items():
        out[k] = v
        out[k + "_lo"], out[k + "_hi"] = np.nanpercentile(D[k], [2.5, 97.5])
    return out


def fb_stats(d):
    en, ja = d[d.lang == "en"], d[d.lang == "ja"]
    cut = np.percentile(en.score, 10)
    return dict(gap_ja=(en.score.mean() - ja.score.mean()) / en.score.std(), rej_ja=(ja.score < cut).mean(),
                rej_ko=(d[d.lang == "ko"].score < cut).mean(), auc_all=auc(d.score.values, d.score_swap.values),
                auc_ja=auc(ja.score.values, ja.score_swap.values))


fb = pd.read_csv(f"{A.dir}/fixed_budget.csv", dtype={"speaker": str})
rows = []
for N, g in fb.groupby("N"):
    m = g.groupby(["uid", "lang", "speaker"], as_index=False)[["score", "score_swap"]].mean()
    per_seed = [fb_stats(s.groupby(["uid", "lang", "speaker"], as_index=False)[["score", "score_swap"]].mean())["gap_ja"]
                for _, s in g.groupby("seed")]
    rows.append(dict(N=N, n=len(m), gap_ja_seed_sd=np.std(per_seed), **boot(m, fb_stats)))
T = pd.DataFrame(rows)
T.to_csv(f"{A.out}/fixed_budget_ci.csv", index=False)
print(T[["N", "n", "gap_ja", "gap_ja_lo", "gap_ja_hi", "gap_ja_seed_sd", "rej_ja", "rej_ja_lo", "rej_ja_hi",
         "auc_all", "auc_ja"]].round(3).to_string(index=False))

sp = pd.read_csv(f"{A.dir}/sprt.csv", dtype={"speaker": str})
sp["accept"] = sp.accept.astype(str) == "True"
S = sp.groupby(["alpha", "lang", "pair"]).agg(accept=("accept", "mean"), windows=("windows", "mean"),
                                               trunc=("truncated", "mean"), n=("uid", "nunique")).reset_index()
S.to_csv(f"{A.out}/sprt_summary.csv", index=False)
print(S.round(3).to_string(index=False))

po = pd.read_csv(f"{A.dir}/ponder.csv", dtype={"speaker": str})
po["correct"] = np.where(po.pair == "true", po.p_match > 0.5, po.p_match <= 0.5)
P = po.groupby(["lang", "pair"]).agg(correct=("correct", "mean"), exp_windows=("exp_windows", "mean"),
                                     p_match=("p_match", "mean")).reset_index()
P.to_csv(f"{A.out}/ponder_summary.csv", index=False)
print(P.round(3).to_string(index=False))

ev = pd.read_csv(f"{A.dir}/evidence_rate.csv", dtype={"speaker": str})
E = ev.groupby("lang")[["rate_true", "rate_swap"]].mean().reset_index()
E.to_csv(f"{A.out}/evidence_rate_summary.csv", index=False)
print(E.round(2).to_string(index=False))

# Ponder p_match as a clip score (logit), same metrics as the fixed-budget table
po["lg"] = np.log(np.clip(po.p_match, 1e-6, 1 - 1e-6) / (1 - np.clip(po.p_match, 1e-6, 1 - 1e-6)))
w = po.pivot_table(index=["seed", "uid", "lang", "speaker"], columns="pair", values="lg").reset_index()
w = w.rename(columns={"true": "score", "swap": "score_swap"}).dropna()
per_seed = [fb_stats(s)["gap_ja"] for _, s in w.groupby("seed")]
m = w.groupby(["uid", "lang", "speaker"], as_index=False)[["score", "score_swap"]].mean()
R = dict(n=len(m), gap_ja_seed=per_seed, **boot(m, fb_stats))
pd.DataFrame([R]).to_csv(f"{A.out}/ponder_score_ci.csv", index=False)
print("ponder as score:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items()})
