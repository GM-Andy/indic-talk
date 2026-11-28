"""Section 1-3 of PLAN.md: absolute filtering quality on clean clips.
Per judge x dataset (and pooled): swap AUC, FRR at 1% and 5% FAR, calibration (Brier, ECE after Platt on
a random half of speakers, 5 split seeds), offset detection by offset size, combined filter.
Run: python research/benchmark/bench_clean.py  -> research/benchmark/out/clean_*.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import *  # noqa

OUT = os.path.join(os.path.dirname(__file__), "out"); os.makedirs(OUT, exist_ok=True)
B = int(os.environ.get("B", 1000))

tv = load_tv604(conds=["v_null"])
pj = load_pj()
pj["judge"] = pj.judge.replace({"pj_s0": "pj", "pj_s1": "pj", "pj_s2": "pj"})   # seeds pooled per clip below
pj = pj.groupby(["dataset", "uid", "lang", "spk", "judge", "cond", "kind", "shift"], as_index=False).score.mean()
de = load_design()
swapsets = pd.concat([tv, pj, de[de.dataset != "talkvid"][lambda x: x.kind.isin(["pos", "swap"])]], ignore_index=True)
swapsets["kind"] = swapsets.kind.replace({"pos": "pos", "swap": "swap"})


def clean_rows(d, label):
    rows = []
    for j, g in d.groupby("judge"):
        pos, neg = g[g.kind == "pos"], g[g.kind == "swap"]
        neg = neg[neg.uid.isin(pos.uid)]
        if len(pos) < 30 or len(neg) < 30:
            continue
        r = dict(set=label, judge=j, n_pos=len(pos), n_neg=len(neg), n_spk=pos.spk.nunique(),
                 auc=auc(pos.score, neg.score))
        for far in (0.01, 0.05):
            e, lo, hi, t = frr_at_far(pos.score.to_numpy(), pos.spk.to_numpy(), neg.score.to_numpy(),
                                      neg.spk.to_numpy(), far=far, B=B)
            k = f"frr{int(far * 100)}"
            r[k], r[k + "_lo"], r[k + "_hi"], r[k + "_thr"] = e, lo, hi, t
        # EER
        th = np.unique(np.r_[pos.score, neg.score])
        fr = np.searchsorted(np.sort(pos.score), th) / len(pos)
        fa = 1 - np.searchsorted(np.sort(neg.score), th) / len(neg)
        i = np.argmin(abs(fr - fa)); r["eer"] = (fr[i] + fa[i]) / 2
        # calibration: Platt on half the speakers (all languages), Brier and ECE on the other half
        gg = pd.concat([pos, neg]); y = (gg.kind == "pos").astype(float).to_numpy()
        br, ec, brp = [], [], []
        for s in range(5):
            m = half(gg.spk.to_numpy(), s)
            f = platt(gg.score.to_numpy()[m], y[m])
            p = f(gg.score.to_numpy()[~m])
            br.append(np.mean((p - y[~m]) ** 2)); ec.append(ece(p, y[~m]))
            brp.append(np.mean((p[y[~m] == 1] - 1) ** 2))
        r["brier"], r["brier_sd"], r["ece"], r["ece_sd"], r["brier_pos"] = np.mean(br), np.std(br), np.mean(ec), np.std(ec), np.mean(brp)
        rows.append(r)
    return rows


rows = []
for ds, g in swapsets.groupby("dataset"):
    rows += clean_rows(g, ds)
# pooled: one threshold for all three datasets (what a data pipeline does)
rows += clean_rows(swapsets[swapsets.judge.isin(JUDGES)], "pooled")
T = pd.DataFrame(rows)
T.round(4).to_csv(os.path.join(OUT, "clean_swap.csv"), index=False)

# threshold portability: threshold at 1% FAR on VoxBlink2, applied to TalkVid / MultiTalk
port = []
for j in JUDGES:
    src = swapsets[(swapsets.dataset == "voxblink2") & (swapsets.judge == j)]
    if src.empty:
        continue
    t = np.quantile(src[src.kind == "swap"].score, 0.99)
    for ds in ["talkvid", "multitalk"]:
        g = swapsets[(swapsets.dataset == ds) & (swapsets.judge == j)]
        if g.empty:
            continue
        pos, neg = g[g.kind == "pos"], g[g.kind == "swap"]
        port.append(dict(judge=j, target=ds, far_actual=(neg.score > t).mean(),
                         frr=spk_boot((pos.score < t).astype(float).to_numpy(), pos.spk.to_numpy(), B=B)[0]))
pd.DataFrame(port).round(4).to_csv(os.path.join(OUT, "clean_portability.csv"), index=False)

# ------------------------------------------------------------- offsets (design set)
off = []
zp = {}
for j, g in de[de.pred.notna()].groupby("judge"):
    pos = g[g.kind == "pos"]
    zp[j] = float(pos[pos.dataset == "voxblink2"].pred.median())      # zero point from VB2 in-sync clips
    grid = 5 if j.startswith("synchformer") else 1                    # Synchformer predicts on a 0.2 s grid
    tol = 2 if grid == 5 else 1
    for ds, gd in list(g.groupby("dataset")) + [("pooled", g)]:
        for k, gk in gd[gd.kind.isin(["pos", "shift"])].groupby("shift"):
            err = gk.pred - zp[j] + k                      # audio delayed by k moves prediction by -k
            flag = (abs(gk.pred - zp[j]) > tol).astype(float)
            ex = (abs(err) <= tol).astype(float)
            # clip-relative: does the prediction move by -k against the same clip at shift 0?
            p0 = gd[gd.kind == "pos"].set_index("uid").pred
            rel = (gk.pred.to_numpy() - p0.reindex(gk.uid).to_numpy() + k)
            okr = np.isfinite(rel)
            e1 = spk_boot(ex.to_numpy(), gk.spk.to_numpy(), B=300)
            f1 = spk_boot(flag.to_numpy(), gk.spk.to_numpy(), B=300)
            r1 = spk_boot((abs(rel[okr]) <= tol).astype(float), gk.spk.to_numpy()[okr], B=300)
            off.append(dict(judge=j, set=ds, shift=k, n=len(gk), zero_point=zp[j], exact=e1[0], exact_lo=e1[1],
                            exact_hi=e1[2], flagged=f1[0], flagged_lo=f1[1], flagged_hi=f1[2],
                            rel_exact=r1[0], rel_lo=r1[1], rel_hi=r1[2]))
O = pd.DataFrame(off)
O.round(4).to_csv(os.path.join(OUT, "clean_offsets.csv"), index=False)

# combined filter: accept if score >= t(1% swap FAR, per dataset) and |pred - zp| <= tol
comb = []
for (ds, j), g in de[de.judge.isin(zp)].groupby(["dataset", "judge"]):
    tol = 2 if j.startswith("synchformer") else 1
    neg = g[g.kind == "swap"]
    if len(neg) < 30:
        continue
    t = np.quantile(neg.score, 0.99)
    acc = (g.score >= t) & (abs(g.pred - zp[j]) <= tol)
    g = g.assign(acc=acc.astype(float))
    pos = g[g.kind == "pos"]
    r = dict(dataset=ds, judge=j, frr_combined=1 - spk_boot(pos.acc.to_numpy(), pos.spk.to_numpy(), B=300)[0],
             frr_score_only=spk_boot((pos.score < t).astype(float).to_numpy(), pos.spk.to_numpy(), B=300)[0])
    for k in (2, 5, 10):
        sh = g[(g.kind == "shift") & (abs(g["shift"]) == k)]
        r[f"fa_shift{k}_combined"] = sh.acc.mean()
        r[f"fa_shift{k}_score_only"] = (sh.score >= t).mean()
    comb.append(r)
pd.DataFrame(comb).round(4).to_csv(os.path.join(OUT, "clean_combined.csv"), index=False)
print(T[["set", "judge", "n_spk", "auc", "frr1", "frr1_lo", "frr1_hi", "frr5", "eer", "brier", "ece"]].round(3).to_string())
