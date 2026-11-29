"""Metrics for PREREG_MODERN.md from score.py output (and zipa_ev.py output), speaker as the unit.

python analyse.py scores.csv OUTDIR [--zipa zipa_dev.csv] [--B 1000]
Per judge and dose:
  thr      score at which 1% of ENGLISH swaps (clean dose) are accepted (fixed operating point)
  frr_L    speaker-weighted share of in-sync clips of language L (pos) scoring below thr
  auc_L    pos vs same-language swaps under the same dose (discrimination)
  gap_L    frr_L - frr_en; nonen = mean over ja, ko, zh (prereg primary); hi reported separately
  shiftfa  share of +-8/+-12 shifted pairs accepted at thr
Head judges h_<feat>_s<seed>: metrics per seed, then the seed mean (arm h_<feat>).
Speaker bootstrap within language (B draws, same draws for every judge, so arm differences are paired);
the English threshold is re-estimated in each draw.
Tests: M1 = gap_nonen(h_mvsr) - gap_nonen(h_sn) and - gap_nonen(h_vtp) at clean;
       M2 = frr(occ75) - frr(null18) and frr(occfh75) - frr(null18) per judge (pooled languages), and gap_nonen at clean;
       M3/M4 from zipa: vis_rate by language, within-language Spearman of vis_rate with the stock SyncNet pos score,
       FRR gap before and after reweighting on vis_rate tertiles, judge-free closure lag agreement with SyncNet.
"""
import argparse, json, os

import numpy as np
import pandas as pd

LANGS = ["en", "ja", "ko", "zh", "hi"]
NONEN = ["ja", "ko", "zh"]


def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    if not len(p) or not len(n):
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().to_numpy()
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def spk_rate(df, mask_col):
    return df.groupby("speaker")[mask_col].mean().mean() if len(df) else np.nan


def metrics(D, w, min_sw=50):
    """D: rows of one judge (all doses); w: speaker -> bootstrap multiplicity (None = 1)."""
    if w is not None:
        D = D[D.speaker.isin(w)]
        D = D.loc[D.index.repeat(D.speaker.map(w).fillna(0).astype(int))]
        D = D.assign(speaker=D.speaker + "#" + D.groupby(["speaker", "partner", "kind", "dose", "shift", "uid"]).cumcount().astype(str))
    en_sw = D[(D.lang == "en") & (D.kind == "swap") & (D.dose == "clean")].score.dropna()
    if len(en_sw) < min_sw:                 # too few English swaps for a 1% operating point
        return {}
    thr = float(np.quantile(en_sw, 0.99))
    out = {"thr": thr}
    for dose, g in D.groupby("dose"):
        pos = g[g.kind == "pos"].assign(rej=lambda x: (x.score < thr) | x.score.isna())
        sh = g[g.kind == "shift"]
        out[f"{dose}|shiftfa"] = float((sh.score >= thr).mean()) if len(sh) else np.nan
        out[f"{dose}|frr_all"] = spk_rate(pos, "rej")
        for L in LANGS:
            pl = pos[pos.lang == L]
            if not len(pl):
                continue
            out[f"{dose}|frr_{L}"] = spk_rate(pl, "rej")
            out[f"{dose}|auc_{L}"] = auc(pl.score, g[(g.kind == "swap") & (g.lang == L)].score)
        for L in LANGS[1:]:
            if f"{dose}|frr_{L}" in out and f"{dose}|frr_en" in out:
                out[f"{dose}|gap_{L}"] = out[f"{dose}|frr_{L}"] - out[f"{dose}|frr_en"]
        gs = [out.get(f"{dose}|gap_{L}") for L in NONEN if f"{dose}|gap_{L}" in out]
        if gs:
            out[f"{dose}|gap_nonen"] = float(np.mean(gs))
    return out


def arm_of(j):
    return j.rsplit("_s", 1)[0] if j.startswith("h_") else j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores"); ap.add_argument("out"); ap.add_argument("--zipa", default="")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--min_en_swaps", type=int, default=50, help="smoke runs only lower this")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = pd.read_csv(a.scores, dtype={"uid": str, "speaker": str, "partner": str})
    judges = sorted(S.judge.unique())
    by_j = {j: S[S.judge == j] for j in judges}
    spk_lang = S.drop_duplicates("speaker").set_index("speaker").lang
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(a.B):                       # resample speakers within language
        w = {}
        for L, sp in spk_lang.groupby(spk_lang):
            pick = rng.choice(sp.index.values, len(sp), replace=True)
            for s, c in zip(*np.unique(pick, return_counts=True)):
                w[s] = c
        draws.append(w)
    point = {j: metrics(by_j[j], None, a.min_en_swaps) for j in judges}
    boot = {j: [metrics(by_j[j], w, a.min_en_swaps) for w in draws] for j in judges}
    # arm = mean over seeds
    arms = sorted({arm_of(j) for j in judges})
    def arm_val(arm, key, b=None):
        js = [j for j in judges if arm_of(j) == arm]
        src = [point[j] for j in js] if b is None else [boot[j][b] for j in js]
        v = [s.get(key, np.nan) for s in src]
        return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    keys = sorted({k for j in judges for k in point[j]})
    rows = []
    for arm in arms:
        for k in keys:
            pv = arm_val(arm, k)
            bv = np.array([arm_val(arm, k, b) for b in range(a.B)])
            bv = bv[np.isfinite(bv)]
            lo, hi = (np.quantile(bv, [0.025, 0.975]) if len(bv) > 20 else (np.nan, np.nan))
            dose, met = (k.split("|") + [""])[:2] if "|" in k else ("", k)
            rows.append(dict(arm=arm, dose=dose, metric=met, value=pv, lo=lo, hi=hi,
                             n_seeds=sum(arm_of(j) == arm for j in judges)))
    T = pd.DataFrame(rows, columns=["arm", "dose", "metric", "value", "lo", "hi", "n_seeds"])
    if T.empty:
        print("no metrics: every judge has fewer than", a.min_en_swaps, "English clean swaps")
    T.to_csv(os.path.join(a.out, "metrics.csv"), index=False)
    # paired contrasts
    def diff(arm1, arm2, k1, k2=None):
        k2 = k2 or k1
        pv = arm_val(arm1, k1) - arm_val(arm2, k2)
        bv = np.array([arm_val(arm1, k1, b) - arm_val(arm2, k2, b) for b in range(a.B)])
        bv = bv[np.isfinite(bv)]
        lo, hi = (np.quantile(bv, [0.025, 0.975]) if len(bv) > 20 else (np.nan, np.nan))
        return dict(a=arm1, b=arm2, k1=k1, k2=k2, diff=pv, lo=lo, hi=hi)
    tests = []
    for other in ("h_sn_v", "h_vtp", "sn"):
        if "h_mvsr" in arms and other in arms:
            tests.append(dict(test="M1 gap_nonen mvsr minus " + other, **diff("h_mvsr", other, "clean|gap_nonen")))
            tests.append(dict(test="M1 frr_all mvsr minus " + other, **diff("h_mvsr", other, "clean|frr_all")))
    for arm in arms:
        for d in ("occ75", "occfh75", "fps8", "crf40"):
            if any(f"{d}|frr_all" in point[j] for j in judges if arm_of(j) == arm):
                tests.append(dict(test=f"M2 {d} minus null18 frr_all", **diff(arm, arm, f"{d}|frr_all", "null18|frr_all")))
    pd.DataFrame(tests).to_csv(os.path.join(a.out, "tests.csv"), index=False)
    # compact table for the summary
    piv = T[T.metric.isin(["frr_all", "frr_en", "gap_nonen", "gap_hi", "auc_en", "auc_ja", "shiftfa"])].copy()
    if len(piv):
      piv["cell"] = piv.apply(lambda r: f"{r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if np.isfinite(r.lo) else f"{r.value:.3f}", axis=1)
      piv.pivot_table(index=["arm", "dose"], columns="metric", values="cell", aggfunc="first").to_csv(os.path.join(a.out, "table.csv"))
    # zipa
    if a.zipa and os.path.exists(a.zipa):
        Z = pd.read_csv(a.zipa, dtype={"uid": str})
        Z = Z[Z.ok.astype(str) == "True"]
        P = S[(S.judge == "sn") & (S.dose == "clean") & (S.kind == "pos")][["uid", "lang", "speaker", "score", "best_lag"]]
        J = P.merge(Z, on="uid")
        out = {}
        out["vis_rate_by_lang"] = J.groupby("lang")[["vis_rate", "vis_share", "phone_rate", "bil_rate", "rnd_rate"]].mean().round(3).to_dict()
        rs = []
        for L, g in J.groupby("lang"):
            if len(g) > 20:
                rs.append(dict(lang=L, n=len(g), rho=float(g.vis_rate.rank().corr(g.score.rank()))))
        out["spearman_visrate_score"] = rs
        thr = point.get("sn", {}).get("thr", np.nan)
        J["rej"] = (J.score < thr).astype(float)
        J["tert"] = pd.qcut(J.vis_rate, 3, labels=False, duplicates="drop")
        raw = J.groupby("lang").apply(lambda g: g.groupby("speaker").rej.mean().mean())
        en_mix = J[J.lang == "en"].tert.value_counts(normalize=True)
        def rew(g):
            m = g.tert.value_counts(normalize=True)
            ww = g.tert.map(lambda t: en_mix.get(t, 0) / m.get(t, np.nan))
            return float(np.average(g.rej, weights=ww.fillna(0))) if ww.fillna(0).sum() > 0 else np.nan
        adj = J.groupby("lang").apply(rew)
        out["frr_sn_raw_vs_visrate_reweighted"] = pd.DataFrame({"raw": raw, "reweighted_to_en_visrate": adj}).round(3).to_dict()
        if "closure_lag" in J:
            R = J[J.closure_r >= 0.2]
            out["closure_reliable_share"] = J.assign(rel=J.closure_r >= 0.2).groupby("lang").rel.mean().round(3).to_dict()
            out["closure_agree_sn_within1"] = R.assign(ag=(R.closure_lag - R.best_lag).abs() <= 1).groupby("lang").ag.mean().round(3).to_dict()
            out["closure_offset_ge2"] = R.assign(o=R.closure_lag.abs() >= 2).groupby("lang").o.mean().round(3).to_dict()
            out["sn_offset_ge2"] = J.assign(o=J.best_lag.abs() >= 2).groupby("lang").o.mean().round(3).to_dict()
        json.dump(out, open(os.path.join(a.out, "zipa.json"), "w"), indent=1, default=float)
    print(pd.DataFrame(tests).to_string()); print("written", a.out)


if __name__ == "__main__":
    main()
