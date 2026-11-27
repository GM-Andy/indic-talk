"""F1 to F3 of research/fix/PREREG_FIX.md on saved SyncNet embeddings (CPU).

python fix/analyse.py --feats DIR --manifest fix/manifest.csv --log DIR/extract_log.csv --out fix/results
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from scores import cohort_z, curve_z, dist_curve, lse

MAIN = ["en", "ja", "zh", "es", "ko", "hi"]


def load(feats, uid):
    z = np.load(f"{feats}/{uid}.npz")
    return z["v"], z["a"]


def score_pair(V, A):
    c, _ = dist_curve(V, A)
    conf, dmin, off = lse(c)
    return conf, dmin, off, curve_z(c)


def boot_ci(df, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    spk = df.speaker.unique()
    if len(spk) < 2:
        return np.array([np.nan, np.nan])
    g = {s: d for s, d in df.groupby("speaker")}
    out = []
    for _ in range(n):
        out.append(stat(pd.concat([g[s] for s in rng.choice(spk, len(spk))])))
    return np.nanpercentile(out, [2.5, 97.5])


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = pd.Series(np.r_[pos, neg]).rank().values
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def slope(df, col):
    """OLS of col (SD units of English) on log motion with language fixed effects."""
    d = df.dropna(subset=[col, "logm"])
    X = pd.get_dummies(d.lang, drop_first=False).astype(float)
    X["logm"] = d.logm.values
    b, *_ = np.linalg.lstsq(X.values, d[col].values, rcond=None)
    return float(b[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--cohort_seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = pd.read_csv(a.manifest, dtype=str)
    # accept the HPC sample table too (uid, group|language, speaker_id)
    m = m.rename(columns={"group": "lang", "language": "lang", "speaker_id": "speaker"})
    if "lang" not in m:
        m["lang"] = m.uid.str.split("_").str[0]
    if "speaker" not in m or m.speaker.isna().all():
        print("WARNING: no speaker ids; bootstrap resamples clips, not speakers")
        m["speaker"] = m.uid
    m["speaker"] = m.speaker.fillna(m.uid).astype(str)
    lg = pd.concat([pd.read_csv(f) for f in a.log.split(",")])
    lg["ok"] = lg.ok.astype(str).eq("True")
    if "src_uid" in lg:  # versions mode with one version: npz is named by uid
        lg = lg.drop(columns=["src_uid", "version"])
    d = m.merge(lg, on="uid")
    excl = d[~d.ok]
    d = d[d.ok].reset_index(drop=True)
    E = {u: load(a.feats, u) for u in d.uid}
    rng = np.random.default_rng(a.cohort_seed)

    en = d[d.lang == "en"]
    rows, negs = [], []
    for _, r in d.iterrows():
        V, A = E[r.uid]
        conf, dmin, off, cz = score_pair(V, A)
        # cohort: K English audios from other speakers
        pool = en[en.speaker != r.speaker].uid.values
        coh = rng.choice(pool, a.K, replace=False)
        imp = [score_pair(V, E[u][1]) for u in coh]
        z = cohort_z(conf, [x[0] for x in imp])
        zc = cohort_z(cz, [x[3] for x in imp])
        rows.append(dict(uid=r.uid, conf=conf, dmin=dmin, off=off, curve_z=cz, cohort_z=z, cohort_curve_z=zc,
                         imp_mean=np.mean([x[0] for x in imp]), imp_sd=np.std([x[0] for x in imp], ddof=1),
                         vmotion=float(np.linalg.norm(np.diff(V.astype(np.float32), axis=0), axis=1).mean())))
        # evaluation negatives: 5 same-language audios from other speakers, disjoint from cohort
        same = d[(d.lang == r.lang) & (d.speaker != r.speaker) & (~d.uid.isin(coh))].uid.values
        for u in rng.choice(same, min(5, len(same)), replace=False):
            c2, _, o2, cz2 = score_pair(V, E[u][1])
            imp_c = [x[0] for x in imp]
            negs.append(dict(uid=r.uid, lang=r.lang, conf=c2, curve_z=cz2, cohort_z=cohort_z(c2, imp_c),
                             cohort_curve_z=cohort_z(cz2, [x[3] for x in imp])))
    s = d.merge(pd.DataFrame(rows), on="uid")
    neg = pd.DataFrame(negs)
    s["logm"] = np.log(s.roi_motion)

    # motion-residualised LSE-C (fit on English)
    e = s[s.lang == "en"]
    b = np.polyfit(e.logm, e.conf, 1)
    s["resid"] = s.conf - np.polyval(b, s.logm)
    neg = neg.merge(s[["uid", "logm"]], on="uid")
    neg["resid"] = neg.conf - np.polyval(b, neg.logm)

    cols = ["conf", "curve_z", "cohort_z", "cohort_curve_z", "resid"]
    for c in cols:  # SD units of English in-sync clips
        mu, sd = s.loc[s.lang == "en", c].mean(), s.loc[s.lang == "en", c].std()
        s[c + "_sd"] = (s[c] - mu) / sd
    s.to_csv(f"{a.out}/clip_scores.csv", index=False)
    neg.to_csv(f"{a.out}/swap_scores.csv", index=False)

    res = {"n_ok": int(len(s)), "n_excluded": int(len(excl)), "excluded_by_lang": excl.lang.value_counts().to_dict(),
           "offset_acc_by_lang": s.assign(acc=s.off.abs() <= 1).groupby("lang").acc.mean().round(3).to_dict()}
    sub = s[s.lang.isin(MAIN)]
    for c in cols:
        thr = np.percentile(s.loc[s.lang == "en", c], 10)
        rej = {}
        for L in MAIN:
            dl = s[s.lang == L]
            if len(dl) == 0:
                continue
            r_ = float((dl[c] < thr).mean())
            ci = boot_ci(dl, lambda x: (x[c] < thr).mean()) if L != "en" else [np.nan, np.nan]
            rej[L] = [round(r_, 3), round(float(ci[0]), 3), round(float(ci[1]), 3), int(dl.speaker.nunique())]
        sl = slope(sub, c + "_sd")
        sl_ci = boot_ci(sub, lambda x: slope(x, c + "_sd"), n=1000)
        gap = lambda x: x.loc[x.lang == "en", c + "_sd"].mean() - x.loc[x.lang == "ja", c + "_sd"].mean()
        res[c] = dict(threshold=float(thr), reject_at_10pct_en=rej,
                      motion_slope_sd=[round(sl, 3)] + [round(float(v), 3) for v in sl_ci],
                      en_minus_ja_sd=[round(gap(s), 3)] + [round(float(v), 3) for v in boot_ci(s[s.lang.isin(["en", "ja"])], gap)],
                      swap_auc={L: round(auc(s.loc[s.lang == L, c], neg.loc[neg.lang == L, c]), 3) for L in MAIN if (neg.lang == L).any()},
                      swap_auc_all=round(auc(s[c], neg[c]), 3))
    # mechanism check: does the cohort mean track motion?
    res["corr_logm"] = {k: round(float(np.corrcoef(sub.logm, sub[k])[0, 1]), 3)
                        for k in ["conf", "imp_mean", "imp_sd", "vmotion", "cohort_z", "curve_z"]}
    json.dump(res, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
