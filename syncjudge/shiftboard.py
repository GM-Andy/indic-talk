"""Shift-aware leaderboard from existing judge score CSVs (eval_harness.COLS format). CPU only, no model runs.

python -m syncjudge.shiftboard --csv_dirs DIR[,DIR...] --out DIR [--judges REGEX] [--n_boot 1000]

Zero-lag score s0 (higher = more in sync), one per judge, chosen so that a 5-frame shift lowers it:
  synchformer*  : coherence column = softmax probability of the zero-offset class (not the best of classes -1..+1)
  lagj_*        : dist0 column = logit at lag 0 of the trained head
  all others    : -dist0 (distance at lag 0 of the lag sweep; SyncNet family, delta_cos, AV-HuBERT, FactorSync, fine-tunes)
The legacy score conf_local (best lag within +-3 frames) is reported for reference: it accepts 5-frame shifts by design.

Two operating points per judge, thresholds from calib=1 English v_null pairs (99th percentile, so 1% accepted):
  swap  : threshold on same-language cross-speaker swaps      -> FRR_swap  = share of in-sync clips below it
  shift : threshold on 5-frame shifts (-5 and +5 pooled)       -> FRR_shift = share of in-sync clips below it
Extra columns: frr_swap_fa5 and frr_shift_fa5 = same FRRs with thresholds at 5% false accept (more stable); shift5_acc_at_swap = share of 5-frame shifts accepted at the swap threshold (eval clips),
swap_acc_at_shift = share of swaps accepted at the shift threshold, AUC in sync vs 5-frame shift, AUC in sync vs swap.
Metrics on calib=0 clips. 95% CI: speaker bootstrap within (dataset, lang, calib), thresholds re-estimated per draw,
same draws for every judge. Judges named <arm>_s<k> are seeds of one arm; the arm value is the mean over seeds.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def s0_of(df, judge):
    if judge.startswith("synchformer"):
        return pd.to_numeric(df.coherence, errors="coerce").values
    d = pd.to_numeric(df.dist0, errors="coerce").values
    return d if judge.startswith("lagj_") else -d


def auc(p, n):
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    if len(p) == 0 or len(n) == 0:
        return np.nan
    r = rankdata(np.r_[p, n])
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def wq(x, w, q):
    ok = np.isfinite(x)
    x, w = x[ok], w[ok]
    if len(x) == 0 or w.sum() <= 0:
        return np.nan
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[min(np.searchsorted(c, q * c[-1]), len(x) - 1)])


class Pre:
    def __init__(self, df, spk_index, score):
        df = df.reset_index(drop=True)
        self.sp = df.spk.map(spk_index).values.astype(int)
        self.s = score
        c1 = (df.calib == "1").values & (df.cond == "v_null").values
        en = (df.lang == "en").values
        sh5 = df.pair.str.startswith("shift").values & (df.sf.abs() == 5).values
        self.cal_sw = np.where(c1 & en & (df.pair == "swap").values)[0]
        self.cal_sh = np.where(c1 & en & sh5)[0]
        ev = (df.calib == "0").values
        self.m = {}
        for cond in df.cond.unique():
            cm = (df.cond == cond).values & ev
            d = {"pooled": np.where(cm & (df.pair == "pos").values)[0],
                 "sh5": np.where(cm & sh5)[0], "swap": np.where(cm & (df.pair == "swap").values)[0]}
            for lang in df.lang.unique():
                d[lang] = np.where(cm & (df.pair == "pos").values & (df.lang == lang).values)[0]
            self.m[cond] = d


def wmean(flag, ix, w):
    ww = w[ix]
    return float(np.dot(flag[ix], ww) / ww.sum()) if len(ix) and ww.sum() > 0 else np.nan


def metrics(P, wv):
    w = wv[P.sp]
    ts, th = wq(P.s[P.cal_sw], w[P.cal_sw], 0.99), wq(P.s[P.cal_sh], w[P.cal_sh], 0.99)
    th5 = wq(P.s[P.cal_sh], w[P.cal_sh], 0.95)
    ts5 = wq(P.s[P.cal_sw], w[P.cal_sw], 0.95)
    out = {}
    for cond, d in P.m.items():
        if len(d["pooled"]) == 0:
            continue
        out[(cond, "frr_shift_fa5")] = wmean((P.s < th5).astype(float), d["pooled"], w)
        out[(cond, "frr_swap_fa5")] = wmean((P.s < ts5).astype(float), d["pooled"], w)
        for lbl, tau in (("swap", ts), ("shift", th)):
            rej = (P.s < tau).astype(float)
            out[(cond, f"frr_{lbl}")] = wmean(rej, d["pooled"], w)
            for lang in ("en", "ja", "ko", "zh", "hi"):
                if lang in d and len(d[lang]):
                    out[(cond, f"frr_{lbl}_{lang}")] = wmean(rej, d[lang], w)
        acc = (P.s >= ts).astype(float)
        out[(cond, "shift5_acc_at_swap")] = wmean(acc, d["sh5"], w)
        out[(cond, "swap_acc_at_shift")] = wmean((P.s >= th).astype(float), d["swap"], w)
    return out


USE = ["uid", "lang", "speaker_id", "calib", "cond", "pair", "shift_frames", "judge", "coherence", "dist0"]


def find_files(dirs):
    files = []
    for d in dirs.split(","):
        files += sorted(glob.glob(os.path.join(d, "*_talkvid.csv")) + glob.glob(os.path.join(d, "*_vb2.csv")) + glob.glob(os.path.join(d, "*_vb2_dev.csv")))
    out = {}
    for f in files:
        b = os.path.basename(f)
        if b.startswith("clipmeta_"):
            continue
        ds = "talkvid" if b.endswith("_talkvid.csv") else "vb2_dev"
        name = re.sub(r"_(talkvid|vb2_dev|vb2)\.csv$", "", b)
        out.setdefault((name, ds), f)  # first dir wins
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_dirs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--judges", default=""); ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = {k: f for k, f in find_files(a.csv_dirs).items() if not a.judges or re.search(a.judges, k[0])}
    # pass 1: speakers per dataset (union over judges)
    spk_tab, bad = {}, set()
    for (name, ds), f in sorted(files.items()):
        try:
            t = pd.read_csv(f, usecols=["lang", "speaker_id", "calib"], dtype=str).drop_duplicates()
        except (pd.errors.EmptyDataError, ValueError) as e:
            print("skip unreadable", f, e, flush=True); bad.add(f); continue
        t["spk"] = t.lang + "|" + t.speaker_id
        spk_tab[ds] = pd.concat([spk_tab[ds], t]) if ds in spk_tab else t
        spk_tab[ds] = spk_tab[ds].drop_duplicates("spk")
    draws, sidx = {}, {}
    for ds, t in spk_tab.items():
        sidx[ds] = {s: i for i, s in enumerate(t.spk)}
        strata = {k: g.spk.values for k, g in t.groupby(["lang", "calib"])}
        rng = np.random.default_rng(12345)
        dr = [np.ones(len(sidx[ds]))]
        for _ in range(a.n_boot):
            w = np.zeros(len(sidx[ds]))
            for sp in strata.values():
                ix = np.array([sidx[ds][s] for s in sp])
                w[ix] = rng.multinomial(len(sp), np.ones(len(sp)) / len(sp))
            dr.append(w)
        draws[ds] = dr
    # pass 2: one file at a time (memory), keep only per-draw metrics
    per, aucs = {}, {}
    for (name, ds), f in sorted(files.items()):
        if f in bad:
            continue
        df = pd.read_csv(f, usecols=USE, dtype={"uid": str, "speaker_id": str, "calib": str, "judge": str, "lang": str, "cond": str, "pair": str})
        df["sf"] = pd.to_numeric(df.shift_frames, errors="coerce").fillna(0)
        df["spk"] = df.lang + "|" + df.speaker_id
        for j, g in df.groupby("judge"):
            if a.judges and not re.search(a.judges, j):
                continue
            g = g.reset_index(drop=True)
            sc = s0_of(g, j)
            P = Pre(g, sidx[ds], sc)
            per[(j, ds)] = [metrics(P, w) for w in draws[ds]]
            ev = g.assign(s=sc)[(g.calib == "0").values]
            sh5 = ev.pair.str.startswith("shift") & (ev.sf.abs() == 5)
            r = {}
            for cond, ge in ev.groupby("cond"):
                p = ge[ge.pair == "pos"].s.values
                r[(cond, "auc_shift5")] = auc(p, ge[sh5.loc[ge.index]].s.values)
                r[(cond, "auc_swap")] = auc(p, ge[ge.pair == "swap"].s.values)
            aucs[(j, ds)] = r
        print("scored", name, ds, flush=True)
        del df
    arm_of = lambda j: re.sub(r"_s\d+$", "", j)
    rows = []
    for ds in sorted(draws):
        js = sorted(j for j, d in per if d == ds)
        for arm in sorted(set(arm_of(j) for j in js)):
            ja = [j for j in js if arm_of(j) == arm]
            keys = set().union(*[per[(j, ds)][0].keys() for j in ja])
            for k in sorted(keys):
                v = np.array([np.nanmean([per[(j, ds)][b].get(k, np.nan) for j in ja]) for b in range(len(draws[ds]))])
                rows.append(dict(dataset=ds, judge=arm, n_seeds=len(ja), cond=k[0], metric=k[1], value=v[0],
                                 lo=np.nanpercentile(v[1:], 2.5), hi=np.nanpercentile(v[1:], 97.5)))
            for k in sorted(set().union(*[aucs[(j, ds)].keys() for j in ja])):
                v = [aucs[(j, ds)].get(k, np.nan) for j in ja]
                rows.append(dict(dataset=ds, judge=arm, n_seeds=len(ja), cond=k[0], metric=k[1], value=float(np.nanmean(v)), lo=np.nan, hi=np.nan))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(a.out, "shiftboard_full.csv"), index=False)
    key = ["frr_swap", "frr_shift", "frr_swap_fa5", "frr_shift_fa5", "shift5_acc_at_swap", "swap_acc_at_shift", "auc_shift5", "auc_swap"]
    H = S[(S.cond == "v_null") & S.metric.isin(key)].copy()
    H["cell"] = H.apply(lambda r: f"{r.value:.3f}" if r.metric.startswith("auc") else f"{100*r.value:.1f} ({100*r.lo:.1f} to {100*r.hi:.1f})", axis=1)
    T = H.pivot_table(index=["dataset", "judge"], columns="metric", values="cell", aggfunc="first").reindex(columns=[k for k in key if k in set(H.metric)])
    T.to_csv(os.path.join(a.out, "shiftboard_clean.csv"))
    print(T.to_string(), flush=True)
    print("DONE_SHIFTBOARD", flush=True)


if __name__ == "__main__":
    main()
