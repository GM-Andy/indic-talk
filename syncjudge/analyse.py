"""Metrics for LagJudge vs baselines on the FactorSync dev pairs (speaker is the unit).

python -m syncjudge.analyse --csv_dir DIR --out DIR [--ref avhz_en_L3] [--n_boot 1000]
Reads <judge>_<dataset>.csv (eval_harness.COLS) and clipmeta_<dataset>.csv (lip speed).
Rule (as factorsync.analyse): threshold = 99th percentile of calib=1 English v_null swap scores (conf_local),
so 1% of English swaps are accepted; metrics on calib=0 clips. Judges named <arm>_s<k> are seeds of one arm;
an arm's metric is the mean over its seeds (per-seed values written too).
Metrics per dataset and dose: FRR pooled over languages (clip mean), FRR per language, gap_<l> = FRR_l - FRR_en,
gap_nonen = mean(gap_ja, gap_ko, gap_zh), artic_gap = FRR(lowest lip-speed tercile) - FRR(highest), terciles
within each language, FAR on calib=0 English swaps, swap AUC, +-3/+-5 shift AUC (conf_loc2).
95% CIs: speaker bootstrap within (dataset, lang, calib), threshold re-estimated each draw, the same draws for
every judge, so paired differences against --ref share draws. "both" = mean of the two datasets' metrics.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

NONEN = ("ja", "ko", "zh")


def auc(p, n):
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    if len(p) == 0 or len(n) == 0:
        return np.nan
    r = rankdata(np.r_[p, n])
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def wq(x, w, q):
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return np.nan
    return float(x[min(np.searchsorted(c, q * c[-1]), len(x) - 1)])


def prep(df, meta):
    df = df.copy()
    df["calib"] = df.calib.astype(str)
    for c in ("conf_local", "conf_loc2"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["spk"] = df.lang + "|" + df.speaker_id.astype(str)
    ls = meta.set_index("uid").lip_speed
    pos = df[(df.pair == "pos") & (df.calib == "0")][["uid", "lang"]].drop_duplicates()
    pos["ls"] = pos.uid.map(ls)
    pos["tert"] = pos.groupby("lang").ls.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False) if s.notna().sum() >= 6 else np.nan)
    df["tert"] = df.uid.map(pos.set_index("uid").tert)
    return df


class Pre:
    """Numpy view of one judge x dataset, so bootstrap draws are cheap."""
    def __init__(self, df, spk_index):
        self.sp = df.spk.map(spk_index).values.astype(int)
        self.score = df.conf_local.values
        cal = (df.calib == "1").values & (df.cond == "v_null").values & (df.pair == "swap").values
        self.cal = np.where(cal)[0]
        isp = (df.pair == "pos").values & (df.calib == "0").values
        self.masks = {}
        for cond in df.cond.unique():
            mc = isp & (df.cond == cond).values
            d = {"pooled": np.where(mc)[0]}
            for lang in df.lang.unique():
                d[lang] = np.where(mc & (df.lang == lang).values)[0]
            d["lo"] = np.where(mc & (df.tert == 0).values)[0]
            d["hi"] = np.where(mc & (df.tert == 2).values)[0]
            d["sw_en"] = np.where((df.cond == cond).values & (df.calib == "0").values & (df.lang == "en").values & (df.pair == "swap").values)[0]
            self.masks[cond] = d


def metrics(P, wv):
    """P: Pre for one judge and dataset. wv: weight per speaker index (bootstrap counts)."""
    w = wv[P.sp]
    tau = wq(P.score[P.cal], w[P.cal], 0.99)
    rej = (P.score < tau).astype(float)
    out = {}

    def avg(ix):
        ww = w[ix]
        return float(np.dot(rej[ix], ww) / ww.sum()) if len(ix) and ww.sum() > 0 else None

    for cond, d in P.masks.items():
        v = avg(d["pooled"])
        if v is None:
            continue
        out[(cond, "frr_pooled")] = v
        fl = {}
        for lang, ix in d.items():
            if lang in ("pooled", "lo", "hi", "sw_en"):
                continue
            x = avg(ix)
            if x is not None:
                fl[lang] = x; out[(cond, f"frr_{lang}")] = x
        if "en" in fl:
            for l in fl:
                if l != "en":
                    out[(cond, f"gap_{l}")] = fl[l] - fl["en"]
            g = [fl[l] - fl["en"] for l in NONEN if l in fl]
            if g:
                out[(cond, "gap_nonen")] = float(np.mean(g))
        lo, hi = avg(d["lo"]), avg(d["hi"])
        if lo is not None and hi is not None:
            out[(cond, "artic_gap")] = lo - hi
        x = avg(d["sw_en"])
        if x is not None:
            out[(cond, "far_en")] = 1 - x
    return out


def point_aucs(df):
    out = {}
    ev = df[df.calib == "0"]
    for cond, g in ev.groupby("cond"):
        p, s = g[g.pair == "pos"], g[g.pair == "swap"]
        out[(cond, "auc_swap")] = auc(p.conf_local.values, s.conf_local.values)
        for k in (3, 5):
            sh = g[g.pair.isin([f"shift_{k}", f"shift_-{k}"])]
            out[(cond, f"auc_sh{k}")] = auc(p.conf_loc2.values, sh.conf_loc2.values)
        for lang, gl in g.groupby("lang"):
            out[(cond, f"auc_swap_{lang}")] = auc(gl[gl.pair == "pos"].conf_local.values, gl[gl.pair == "swap"].conf_local.values)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="avhz_en_L3"); ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--judges", default="", help="regex filter on judge names")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.csv_dir, "*_talkvid.csv")) + glob.glob(os.path.join(a.csv_dir, "*_vb2_dev.csv")))
    data = {}
    for f in files:
        b = os.path.basename(f)
        if b.startswith("clipmeta_"):
            continue
        ds = "talkvid" if b.endswith("_talkvid.csv") else "vb2_dev"
        j = b[: -len(f"_{ds}.csv")]
        if a.judges and not re.search(a.judges, j):
            continue
        mf = os.path.join(a.csv_dir, f"clipmeta_{ds}.csv")
        meta = pd.read_csv(mf, dtype={"uid": str}) if os.path.exists(mf) else pd.DataFrame(columns=["uid", "lip_speed"])
        data[(j, ds)] = prep(pd.read_csv(f, dtype={"uid": str, "speaker_id": str, "calib": str}), meta)
        print("loaded", j, ds, len(data[(j, ds)]), flush=True)
    judges = sorted({j for j, _ in data}); dsets = sorted({d for _, d in data})
    arm_of = {j: re.sub(r"_s\d+$", "", j) for j in judges}
    arms = sorted(set(arm_of.values()))

    rows, seed_rows, diff_rows = [], [], []
    for ds in dsets:
        js = [j for j in judges if (j, ds) in data]
        # common speaker strata from the first judge's clips
        spk_tab = pd.concat([data[(j, ds)][["spk", "lang", "calib"]] for j in js]).drop_duplicates("spk")
        strata = {k: g.spk.values for k, g in spk_tab.groupby(["lang", "calib"])}
        spk_index = {s: i for i, s in enumerate(spk_tab.spk)}
        rng = np.random.default_rng(12345)
        draws = [np.ones(len(spk_index))]
        for _ in range(a.n_boot):
            w = np.zeros(len(spk_index))
            for _, sp in strata.items():
                ix = np.array([spk_index[s] for s in sp])
                w[ix] = rng.multinomial(len(sp), np.ones(len(sp)) / len(sp))
            draws.append(w)
        per = {}
        for j in js:
            P = Pre(data[(j, ds)], spk_index)
            per[j] = [metrics(P, w) for w in draws]
        aucs = {j: point_aucs(data[(j, ds)]) for j in js}
        for j in js:
            for k, v in per[j][0].items():
                seed_rows.append(dict(dataset=ds, judge=j, arm=arm_of[j], cond=k[0], metric=k[1], value=v))
            for k, v in aucs[j].items():
                seed_rows.append(dict(dataset=ds, judge=j, arm=arm_of[j], cond=k[0], metric=k[1], value=v))
        for arm in arms:
            ja = [j for j in js if arm_of[j] == arm]
            if not ja:
                continue
            keys = set().union(*[per[j][0].keys() for j in ja])
            ref = [j for j in js if arm_of[j] == a.ref]
            for k in keys:
                vals = np.array([np.nanmean([per[j][b].get(k, np.nan) for j in ja]) for b in range(len(draws))])
                rows.append(dict(dataset=ds, arm=arm, n_seeds=len(ja), cond=k[0], metric=k[1], value=vals[0],
                                 lo=np.nanpercentile(vals[1:], 2.5), hi=np.nanpercentile(vals[1:], 97.5)))
                if ref and arm != a.ref:
                    rv = np.array([np.nanmean([per[j][b].get(k, np.nan) for j in ref]) for b in range(len(draws))])
                    d = vals - rv
                    diff_rows.append(dict(dataset=ds, arm=arm, ref=a.ref, cond=k[0], metric=k[1], diff=d[0],
                                          lo=np.nanpercentile(d[1:], 2.5), hi=np.nanpercentile(d[1:], 97.5)))
            akeys = set().union(*[aucs[j].keys() for j in ja])
            for k in akeys:
                v = [aucs[j].get(k, np.nan) for j in ja]
                rows.append(dict(dataset=ds, arm=arm, n_seeds=len(ja), cond=k[0], metric=k[1], value=float(np.nanmean(v)),
                                 lo=float(np.nanmin(v)), hi=float(np.nanmax(v))))  # AUC: seed range, not a CI
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    pd.DataFrame(seed_rows).to_csv(os.path.join(a.out, "per_judge.csv"), index=False)
    D = pd.DataFrame(diff_rows); D.to_csv(os.path.join(a.out, "diff_vs_ref.csv"), index=False)
    # compact headline table: clean dose
    key = ["frr_pooled", "frr_en", "frr_ja", "frr_ko", "frr_zh", "frr_hi", "gap_nonen", "artic_gap", "far_en", "auc_swap", "auc_sh3", "auc_sh5"]
    H = S[(S.cond == "v_null") & S.metric.isin(key)].copy()
    H["cell"] = H.apply(lambda r: f"{100*r.value:.1f} ({100*r.lo:.1f} to {100*r.hi:.1f})" if not r.metric.startswith("auc") else f"{r.value:.3f}", axis=1)
    H.pivot_table(index=["dataset", "arm"], columns="metric", values="cell", aggfunc="first").reindex(columns=[k for k in key if k in set(H.metric)]).to_csv(os.path.join(a.out, "headline_clean.csv"))
    print(H.pivot_table(index=["dataset", "arm"], columns="metric", values="value", aggfunc="first").round(3).to_string(), flush=True)
    print("DONE_ANALYSE", flush=True)


if __name__ == "__main__":
    main()
