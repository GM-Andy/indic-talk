"""Experiment 3 analysis: the audit table.

Per dataset and judge, one English operating point: the cutoff tau that rejects 10% of real
English clips (score < tau = reject). Per language, at tau:
  frr          real clips rejected (shift 0)
  det_s        clips with an inserted offset of |s| frames rejected (both signs pooled), s = 1, 3, 5, 10
  rej_os       other-speaker audio rejected;  rej_ss  same-speaker audio rejected
and threshold-free AUCs (real vs each negative). gap_* = language minus English.
Second accept rule, "chk" (the usual sync check): score >= tau AND the judge's own offset estimate
within 1 frame of zero (Synchformer: the zero class). LSE-C-type judges search over offsets, so their
score barely moves with an inserted offset; they flag offsets only through the estimate.
Offset tracking (judges with an offset estimate): share of shifted clips whose estimate moves by the
inserted shift within 1 frame (Synchformer: within half a class, 2.5 frames), relative to the
clip's own unshifted estimate, so real offsets already in the clip cancel.
95% CIs: cluster bootstrap (speaker for TalkVid and VoxBlink2, video for MultiTalk) within each
language, B resamples; tau is re-estimated from the resampled English clips every time.

Usage: python analyze_audit.py OUT_DIR TABLE.csv[,TABLE2.csv] AUDIT.csv [AUDIT2.csv ...] [--B 2000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("tables")
ap.add_argument("audits", nargs="+")
ap.add_argument("--B", type=int, default=2000)
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261213)
SH = [1, 3, 5, 10]

tab = pd.concat([pd.read_csv(t, dtype={"uid": str, "cluster": str}) for t in A.tables.split(",")])
d = pd.concat([pd.read_csv(f, dtype={"uid": str}) for f in A.audits], ignore_index=True)
d = d[~d.cond.eq("meta")].drop_duplicates(["uid", "cond", "shift", "judge"], keep="last")
d = d.merge(tab[["uid", "dataset", "cluster"]].drop_duplicates("uid"), on=["uid", "dataset"], how="left")
d["key"] = np.where(d.cond == "shift", "s" + d["shift"].astype(int).astype(str), d.cond)
W = d.pivot_table(index=["dataset", "judge", "lang", "cluster", "uid"], columns="key", values="score")
WP = d.pivot_table(index=["dataset", "judge", "lang", "cluster", "uid"], columns="key", values="pred_offset")
W = W.join(WP.add_prefix("p_")).reset_index()
P = d.pivot_table(index=["dataset", "judge", "uid"], columns="key", values="pred_offset")


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(g, tau, tol):
    """g: wide frame for one language. Two accept rules: 'score' (score >= tau) and 'chk' (the sync
    check: score >= tau and the judge's own offset estimate within tol of 0)."""
    m = {}
    def rej(col, rule):
        x = g[col].to_numpy()
        ok = np.isfinite(x)
        r = x < tau
        if rule == "chk":
            po = g["p_" + col].to_numpy() if "p_" + col in g else np.full(len(x), np.nan)
            r = r | ~(np.abs(po) <= tol)
        return r[ok]
    for rule, suf in (("score", ""), ("chk", "_chk")):
        if "s0" not in g:
            continue
        r0 = rej("s0", rule)
        m["frr" + suf] = r0.mean() if len(r0) else np.nan
        for s in SH:
            cols = [c for c in (f"s{s}", f"s-{s}") if c in g]
            x = np.concatenate([rej(c, rule) for c in cols]) if cols else np.array([])
            m[f"det_{s}" + suf] = x.mean() if len(x) else np.nan
        for c in ("os", "ss"):
            x = rej(c, rule) if c in g else np.array([])
            m[f"rej_{c}" + suf] = x.mean() if len(x) else np.nan
    real = g["s0"].to_numpy()
    for s in SH:
        cols = [c for c in (f"s{s}", f"s-{s}") if c in g]
        x = np.concatenate([g[c].to_numpy() for c in cols]) if cols else np.array([])
        m[f"auc_{s}"] = auc(real, x) if len(x) else np.nan
    for c in ("os", "ss"):
        x = g[c].to_numpy() if c in g else np.array([])
        x = x[np.isfinite(x)]
        m[f"auc_{c}"] = auc(real, x) if len(x) else np.nan
        m[f"n_{c}"] = len(x)
    m["n"] = int(np.isfinite(real).sum())
    return m


def resample(g):
    cl = g.cluster.to_numpy(); u = np.unique(cl)
    pick = rng.choice(u, len(u))
    idx = np.concatenate([np.flatnonzero(cl == c) for c in pick])
    return g.iloc[idx]


rows = []
for (ds, jd), G in W.groupby(["dataset", "judge"]):
    langs = sorted(G.lang.unique(), key=lambda l: (l != "en", l))
    if "en" not in langs:
        continue
    byl = {l: G[G.lang == l] for l in langs}
    tau = np.nanquantile(byl["en"]["s0"], 0.10)
    tol = 2.5 if jd.startswith("synchformer") else 1.0
    point = {l: metrics(byl[l], tau, tol) for l in langs}
    boots = {l: [] for l in langs}
    for b in range(A.B):
        rs = {l: resample(byl[l]) for l in langs}
        tb = np.nanquantile(rs["en"]["s0"], 0.10)
        for l in langs:
            boots[l].append(metrics(rs[l], tb, tol))
    for l in langs:
        bl = pd.DataFrame(boots[l]); be = pd.DataFrame(boots["en"])
        for k, v in point[l].items():
            if k.startswith("n"):
                continue
            q = bl[k].quantile([.025, .975]).to_numpy()
            gap = (bl[k] - be[k]).quantile([.025, .975]).to_numpy()
            rows.append(dict(dataset=ds, judge=jd, lang=l, metric=k, value=v, lo=q[0], hi=q[1],
                             gap=v - point["en"][k], gap_lo=gap[0], gap_hi=gap[1], n=point[l]["n"],
                             n_neg=point[l].get("n_" + k.split("_")[1], np.nan) if k.startswith(("rej", "auc_os", "auc_ss")) else np.nan,
                             tau=tau))
R = pd.DataFrame(rows)
R.to_csv(OUT / "audit_metrics.csv", index=False, float_format="%.4f")

# offset tracking
tr = []
for (ds, jd), g in P.groupby(level=[0, 1]):
    g = g.droplevel([0, 1])
    if "s0" not in g:
        continue
    lang = W[(W.dataset == ds) & (W.judge == jd)].set_index("uid").lang
    tol = 2.5 if jd.startswith("synchformer") else 1.0
    signs = []
    for s in SH:
        for sg in (1, -1):
            c = f"s{sg * s}"
            if c in g:
                signs.append(np.nanmedian((g[c] - g["s0"]) / (sg * s)))
    sign = np.sign(np.nanmedian(signs)) or 1.0
    for s in SH:
        for l, gl in g.groupby(lang.reindex(g.index)):
            ok = []
            for sg in (1, -1):
                c = f"s{sg * s}"
                if c in gl:
                    mv = (gl[c] - gl["s0"]).to_numpy()
                    ok.append(np.abs(mv - sign * sg * s)[np.isfinite(mv)] <= tol)
            ok = np.concatenate(ok) if ok else np.array([])
            tr.append(dict(dataset=ds, judge=jd, lang=l, shift=s, track_acc=ok.mean() if len(ok) else np.nan,
                           n=len(ok), sign=sign))
pd.DataFrame(tr).to_csv(OUT / "offset_tracking.csv", index=False, float_format="%.4f")

# summary markdown: per dataset, judge x language for the headline metrics
lines = ["# Exp 3 audit table (auto-generated by analyze_audit.py)", "",
         "Cutoff per dataset and judge rejects 10% of real English clips. Cells: value % [95% CI].", ""]
f = lambda r: f"{100 * r.value:.0f} [{100 * r.lo:.0f}, {100 * r.hi:.0f}]"
for ds, gd in R.groupby("dataset"):
    langs = sorted(gd.lang.unique(), key=lambda l: (l != "en", l))
    for met, title in (("frr", "Real clips rejected"), ("det_1", "1-frame offset rejected"),
                       ("det_3", "3-frame offset rejected"), ("det_5", "5-frame offset rejected"),
                       ("det_10", "10-frame offset rejected"), ("rej_os", "Other-speaker audio rejected"),
                       ("rej_ss", "Same-speaker audio rejected"),
                       ("frr_chk", "Real clips rejected, sync check (score and offset within 1 frame)"),
                       ("det_5_chk", "5-frame offset rejected, sync check"),
                       ("det_10_chk", "10-frame offset rejected, sync check")):
        gm = gd[gd.metric == met]
        if gm.value.notna().sum() == 0:
            continue
        lines += [f"## {ds}: {title}", "", "| judge | " + " | ".join(langs) + " |", "|---" * (len(langs) + 1) + "|"]
        for jd, gj in gm.groupby("judge"):
            cells = []
            for l in langs:
                r = gj[gj.lang == l]
                cells.append(f(r.iloc[0]) if len(r) and np.isfinite(r.iloc[0].value) else "")
            lines.append(f"| {jd} | " + " | ".join(cells) + " |")
        lines.append("")
(OUT / "AUDIT_TABLE.md").write_text("\n".join(lines))
print("\n".join(lines[:60]))
