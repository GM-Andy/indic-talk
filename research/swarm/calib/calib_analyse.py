"""Calibrated-judge re-analysis (research/swarm/calib/PREDICTION.md). Exploratory.

Turns each core judge into P(in sync) with Platt scaling fit on English calibration speakers only (v_null,
in-sync vs swapped audio), then reports Brier, accuracy, Decision Score and a Nuisance Symmetry Score per
language on held-out speakers, with speaker-clustered bootstrap CIs for language minus English.
Run: python research/swarm/calib/calib_analyse.py --tv <streams csvs> --vb2 <streams csvs> --out research/swarm/calib/calib
"""
import argparse, hashlib, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dose_analyse import load_core, auc  # same loading and Synchformer scoring as the dose tables

B = 1000
rng = np.random.default_rng(7)
CONDS = ["v_null", "v_fps8", "v_fps6", "v_crf34", "v_crf40", "v_occ75", "v_blur4", "v_occfh50"]


def platt(x, y, iters=50):
    """1-D logistic regression by Newton's method; returns a function score -> P(in sync)"""
    m, sd = x.mean(), x.std()
    z = (x - m) / sd
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(w[0] + w[1] * z)))
        Z = np.c_[np.ones_like(z), z]
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w -= np.linalg.solve(H, Z.T @ (p - y))
    return lambda s: 1 / (1 + np.exp(-(w[0] + w[1] * (s - m) / sd)))


def is_calib(spk):
    return int(hashlib.md5(str(spk).encode()).hexdigest(), 16) % 2 == 0


def boot_diff(a, b):
    """speaker means a (language) minus b (English): estimate and 95% CI"""
    if len(a) < 5 or len(b) < 5:
        return np.nan, np.nan, np.nan
    d = a[rng.integers(0, len(a), (B, len(a)))].mean(1) - b[rng.integers(0, len(b), (B, len(b)))].mean(1)
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5])


def analyse(d, dataset):
    d = d[d.cond.isin(CONDS)].drop_duplicates(["uid", "cond", "pair", "judge"]).copy()  # shards overlap across reruns
    d["spk"] = d.lang + "_" + d.speaker_id.astype(str)
    d["calib"] = (d.lang == "en") & d.spk.map(is_calib)
    rows, sym_rows = [], []
    for j, g in d.groupby("judge"):
        n0 = g[(g.cond == "v_null") & g.calib]
        f = platt(n0.score.to_numpy(), (n0.pair == "pos").astype(float).to_numpy())
        g = g[~g.calib].copy()
        g["p"] = f(g.score.to_numpy())
        g["y"] = (g.pair == "pos").astype(int)
        g["brier"] = (g.p - g.y) ** 2
        g["acc"] = ((g.p >= 0.5).astype(int) == g.y).astype(float)
        g["dscore"] = 50 * (1 + g.acc - g.brier)
        langs = [L for L in sorted(g.lang.unique()) if g[g.lang == L].spk.nunique() >= 5]
        for c, gc in g.groupby("cond"):
            for part, gp in [("pos", gc[gc.pair == "pos"]), ("swap", gc[gc.pair == "swap"]), ("all", gc)]:
                spk = {L: gp[gp.lang == L].groupby("spk")[["brier", "acc", "dscore"]].mean() for L in langs}
                for L in langs:
                    r = dict(dataset=dataset, judge=j, cond=c, part=part, lang=L, n_spk=len(spk[L]),
                             n_clips=int((gp.lang == L).sum()),
                             auc=auc(gc[(gc.lang == L) & (gc.pair == "pos")].score, gc[(gc.lang == L) & (gc.pair == "swap")].score))
                    for m in ["brier", "acc", "dscore"]:
                        r[m] = spk[L][m].mean()
                        if L != "en":
                            r[f"{m}_minus_en"], r[f"{m}_lo"], r[f"{m}_hi"] = boot_diff(spk[L][m].to_numpy(), spk["en"][m].to_numpy())
                    rows.append(r)
        # Nuisance Symmetry Score, in-sync clips, clean vs edit
        pos = g[g.pair == "pos"].set_index(["uid", "cond"]).p.unstack()
        if "v_null" not in pos:
            continue
        meta = g.drop_duplicates("uid").set_index("uid")[["lang", "spk"]]
        p0 = pos["v_null"]
        for c in [c for c in pos.columns if c != "v_null"]:
            p1 = pos[c]
            ok = p0.notna() & p1.notna()
            a, b = p0[ok], p1[ok]
            q0, q1 = np.maximum(a, 1 - a), np.maximum(b, 1 - b)
            flip = (a >= 0.5) != (b >= 0.5)
            s = pd.DataFrame({"sym": np.where(flip, 0.0, 1 - np.abs(q1 - q0) / 0.5), "flip": flip.astype(float),
                              "dp": b - a}, index=a.index).join(meta)
            ss = s.groupby("spk").agg(sym=("sym", "mean"), flip=("flip", "mean"), dp=("dp", "mean"), lang=("lang", "first"))
            en = ss[ss.lang == "en"]
            for L in langs:
                sl = ss[ss.lang == L]
                r = dict(dataset=dataset, judge=j, cond=c, lang=L, n_spk=len(sl), sym=sl.sym.mean(),
                         flip=sl.flip.mean(), dp=sl.dp.mean())
                if L != "en":
                    for m in ["sym", "flip", "dp"]:
                        r[f"{m}_minus_en"], r[f"{m}_lo"], r[f"{m}_hi"] = boot_diff(sl[m].to_numpy(), en[m].to_numpy())
                sym_rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(sym_rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tv", nargs="*", default=[])
    ap.add_argument("--vb2", nargs="*", default=[])
    ap.add_argument("--out", default="research/swarm/calib/calib")
    a = ap.parse_args()
    R, S = [], []
    for name, paths in [("talkvid", a.tv), ("vb2", a.vb2)]:
        if paths:
            r, s = analyse(load_core(paths), name)
            R.append(r); S.append(s)
    R, S = pd.concat(R), pd.concat(S)
    R.round(4).to_csv(a.out + "_brier.csv", index=False)
    S.round(4).to_csv(a.out + "_symmetry.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    k = ["dataset", "judge", "cond", "lang", "n_spk", "auc", "brier", "brier_minus_en", "brier_lo", "brier_hi", "acc", "dscore", "dscore_minus_en"]
    print(R[(R.part == "pos") & (R.cond == "v_null")][k].round(3).to_string(index=False))
    print(R[(R.part == "all") & (R.cond == "v_null")][k].round(3).to_string(index=False))
    k2 = ["dataset", "judge", "cond", "lang", "n_spk", "sym", "sym_minus_en", "sym_lo", "sym_hi", "flip", "flip_minus_en"]
    print(S[S.cond.isin(["v_fps8", "v_crf34", "v_crf40", "v_occ75", "v_occfh50"])][k2].round(3).to_string(index=False))
