"""PREREG_SELECTIVE Part A analysis: SJ-H1 to SJ-H3 on the dev evaluation half, speaker-clustered bootstrap.

Reads decisions.csv from xwc_judge.py decide (rows with half == 2 are the evaluation half).
Estimands (speaker-weighted: per speaker mean, then mean over speakers):
  routed_ja   share of Japanese in-sync clips rejected by two-way g (1% English FAR) that XWC-M abstains on (SJ-H1)
  gap_two     hard FRR ja - en, two-way g;  gap_two_s  same, two-way raw LSE-C at searched lag
  gap_xwc     hard FRR ja - en, XWC-M;      ratio = gap_xwc / gap_two (SJ-H2: <= 0.5)
  far_ja, far_ko   swap acceptance by XWC-M (SJ-H3: <= 2%);  abst_en  English in-sync abstain (SJ-H3: <= 15%)
Usage: python xwc_analyse.py decisions.csv OUT.md [B]
"""
import sys
import numpy as np, pandas as pd

D = pd.read_csv(sys.argv[1], dtype={"speaker": str, "uid": str})
B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
E = D[D.half == 2].copy()
P = E[E.y == 1].copy()
N = E[E.kind == "swap"].copy()
for df in (P, N):
    df["acc"] = df.dec.eq("accept"); df["rej"] = df.dec.eq("reject"); df["abs"] = df.dec.eq("abstain")
    df["rej2"] = df.two_way.eq("reject"); df["rej2s"] = df.two_way_s.eq("reject")
P["routed"] = np.where(P.rej2, P["abs"], np.nan)
ps = P.groupby(["lang", "speaker"])[["rej", "abs", "rej2", "rej2s", "routed"]].mean().reset_index()
ns = N.groupby(["lang", "speaker"])[["acc", "rej", "abs"]].mean().reset_index()


def est(ps, ns):
    m = ps.groupby("lang").mean(numeric_only=True)
    n = ns.groupby("lang").mean(numeric_only=True)
    g2, g2s, gx = (m.loc["ja", c] - m.loc["en", c] for c in ("rej2", "rej2s", "rej"))
    return dict(routed_ja=m.loc["ja", "routed"], routed_en=m.loc["en", "routed"], gap_two_s=g2s, gap_two=g2, gap_xwc=gx,
                ratio=gx / g2 if g2 > 0 else np.nan, far_ja=n.loc["ja", "acc"], far_ko=n.loc["ko", "acc"],
                far_en=n.loc["en", "acc"], abst_en=m.loc["en", "abs"], abst_ja=m.loc["ja", "abs"],
                negabs_en=n.loc["en", "abs"], negrej_en=n.loc["en", "rej"])


pt = est(ps, ns)
rng = np.random.default_rng(0)
bs = []
spk = {l: ps[ps.lang == l].speaker.unique() for l in ps.lang.unique()}
for _ in range(B):
    pick = {l: rng.choice(s, len(s)) for l, s in spk.items()}
    pp = pd.concat([ps[(ps.lang == l)].set_index("speaker").loc[v].reset_index() for l, v in pick.items()])
    nn = pd.concat([ns[(ns.lang == l)].set_index("speaker").reindex(v).dropna().reset_index() for l, v in pick.items()])
    bs.append(est(pp, nn))
bs = pd.DataFrame(bs)
lines = ["| estimand | value | 95% CI |", "|---|---|---|"]
for k, v in pt.items():
    lo, hi = np.nanpercentile(bs[k], [2.5, 97.5])
    lines.append(f"| {k} | {v:.3f} | {lo:.3f} to {hi:.3f} |")
per = ps.groupby("lang").agg(n_spk=("speaker", "nunique"), frr_two_s=("rej2s", "mean"), frr_two=("rej2", "mean"),
                             hard_frr_xwc=("rej", "mean"), abstain=("abs", "mean")).join(
    ns.groupby("lang").agg(far_xwc=("acc", "mean"), neg_abstain=("abs", "mean"), neg_reject=("rej", "mean")))
out = "\n".join(lines) + "\n\nPer language (speaker-weighted):\n\n" + per.round(3).to_markdown() + "\n"
open(sys.argv[2], "w").write(out)
print(out)
