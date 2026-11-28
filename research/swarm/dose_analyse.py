"""Analyse the dose ladders (prereg research/swarm/PREREG_DOSE.md).

Inputs (any that exist):
  core judges, in-memory edits:  --core  streams*.csv  (24_streams: uid,lang,speaker_id,cond,pair,audio_uid,judge,score,p_true,p_corr)
  extra judges, materialised:    --extra judges_extra*.csv (20_more_judges: uid,version,audio_shift,judge,score); version = cond or cond_swap
  speed ladder core:             --ladder DIR containing rt-ladder-core-<version>/streams.csv
For every judge x condition, against the matched null (v_null; for the speed ladder the single-pass rates):
  dconf   mean in-sync score change vs null, English-SD of the null's in-sync scores (all langs; en; ja)
  auc     in-sync vs swapped audio at that condition (null AUC alongside)
  frr_fix false rejects at the null's English 5% false-accept threshold (1 swap per clip, so 1% is too noisy)
  frr_own false rejects at that condition's own English 5% FA threshold
Bias rule (prereg): dconf CI below 0 AND frr_fix rises AND auc drop < 0.02. Speaker bootstrap B=1000.
Run: python research/swarm/dose_analyse.py --core a.csv b.csv --extra c.csv --vnull_extra d.csv --out research/swarm/dose
"""
import argparse, glob, os
import numpy as np, pandas as pd

rng = np.random.default_rng(3)
B = 1000


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load_core(paths):
    d = pd.concat([pd.read_csv(p, on_bad_lines="skip") for p in paths], ignore_index=True)
    d = d[d.error.isna() | (d.error.astype(str) == "")]
    out = []
    for j, g in d.groupby("judge"):
        if j == "synchformer":       # D2 thread 28 Nov: p(+5 frames) alone is wrong for most clips;
            # max(p at class 0, p at +5) gives swap AUC 0.94 to 0.99, so it is the main score
            out.append(g.assign(score=np.fmax(g.p_true, g.p_corr), judge="synchformer"))
            out.append(g.assign(score=g.p_true, judge="synchformer_p0"))
        else:
            out.append(g)
    d = pd.concat(out)
    d["pair"] = d.pair.map({"pos": "pos", "swap": "swap"})
    return d[["uid", "lang", "speaker_id", "cond", "pair", "judge", "score"]].dropna(subset=["score"])


def load_extra(paths, sample):
    d = pd.concat([pd.read_csv(p, on_bad_lines="skip") for p in paths], ignore_index=True)
    d["score"] = pd.to_numeric(d.score, errors="coerce")
    d = d[(d.error.isna()) & d.score.notna() & (pd.to_numeric(d.audio_shift, errors="coerce") == 0)]
    d["pair"] = np.where(d.version.str.endswith("_swap"), "swap", "pos")
    d["cond"] = d.version.str.replace("_swap$", "", regex=True)
    d = d[~d.cond.str.startswith("swap")]          # 22_swap_negatives donors are a different design
    d["lang"] = d.uid.map(sample.group).fillna(d.uid.str[:2])   # VB2 uids start with "vb2_"
    d["speaker_id"] = d.uid.map(sample.speaker_id)
    return d[["uid", "lang", "speaker_id", "cond", "pair", "judge", "score"]]


def table(d, null="v_null", fa=0.05):
    d = d.copy()
    d["spk"] = d.lang + "_" + d.speaker_id.astype(str)
    rows = []
    for j, g in d.groupby("judge"):
        n0 = g[g.cond == null]
        if n0.empty:
            continue
        sd = n0[(n0.pair == "pos") & (n0.lang == "en")].score.std()
        base = n0[n0.pair == "pos"].set_index("uid").score
        spk_of = g.drop_duplicates("uid").set_index("uid").spk
        lang_of = g.drop_duplicates("uid").set_index("uid").lang
        for c, gc in g.groupby("cond"):
            pos, neg = gc[gc.pair == "pos"], gc[gc.pair == "swap"]
            dz = ((pos.set_index("uid").score - base) / sd).dropna()
            frame = pd.DataFrame({"dz": dz, "spk": spk_of.reindex(dz.index), "lang": lang_of.reindex(dz.index)})
            res = dict(judge=j, cond=c, n_clips=len(dz))
            for L in ["all", "en", "ja"]:
                f = frame if L == "all" else frame[frame.lang == L]
                s = f.groupby("spk").dz.mean().to_numpy()
                if len(s) < 5:
                    continue
                bs = s[rng.integers(0, len(s), (B, len(s)))].mean(1)
                res[f"dconf_{L}"] = s.mean()
                res[f"dconf_{L}_lo"], res[f"dconf_{L}_hi"] = np.percentile(bs, [2.5, 97.5])
            fe = frame[frame.lang == "en"].groupby("spk").dz.mean().to_numpy()
            for L in sorted(set(frame.lang) - {"en"}):
                fj = frame[frame.lang == L].groupby("spk").dz.mean().to_numpy()
                if len(fe) > 4 and len(fj) > 4:
                    bi = fj[rng.integers(0, len(fj), (B, len(fj)))].mean(1) - fe[rng.integers(0, len(fe), (B, len(fe)))].mean(1)
                    res[f"{L}_minus_en"] = fj.mean() - fe.mean()
                    res[f"{L}_minus_en_lo"], res[f"{L}_minus_en_hi"] = np.percentile(bi, [2.5, 97.5])
            res["auc"] = auc(pos.score, neg.score)
            res["auc_null"] = auc(n0[n0.pair == "pos"].score, n0[n0.pair == "swap"].score)
            LANGS = sorted(set(pos.lang))
            for L in LANGS:
                res[f"auc_{L}"] = auc(pos[pos.lang == L].score, neg[neg.lang == L].score)
            thr_fix = np.quantile(n0[(n0.pair == "swap") & (n0.lang == "en")].score, 1 - fa)
            thr_own = np.quantile(neg[neg.lang == "en"].score, 1 - fa) if (neg.lang == "en").any() else np.nan
            for L in LANGS:
                pl = pos[pos.lang == L].score
                res[f"frr_fix_{L}"] = (pl < thr_fix).mean()
                res[f"frr_own_{L}"] = (pl < thr_own).mean() if np.isfinite(thr_own) else np.nan
                res[f"frr_null_{L}"] = (n0[(n0.pair == "pos") & (n0.lang == L)].score < thr_fix).mean()
                # change in false rejects at the fixed threshold, paired by clip, speaker bootstrap
                pp = pos[pos.lang == L].set_index("uid").score
                ch = ((pp < thr_fix).astype(float) - (base.reindex(pp.index) < thr_fix).astype(float)).dropna()
                sp = ch.groupby(spk_of.reindex(ch.index)).mean().to_numpy()
                if len(sp) > 4:
                    bs2 = sp[rng.integers(0, len(sp), (B, len(sp)))].mean(1)
                    res[f"dfrr_{L}"] = sp.mean()
                    res[f"dfrr_{L}_lo"], res[f"dfrr_{L}_hi"] = np.percentile(bs2, [2.5, 97.5])
            res["bias"] = bool(res.get("dconf_all_hi", 0) < 0 and res["frr_fix_en"] > res["frr_null_en"]
                               and res["auc_null"] - res["auc"] < 0.02)
            rows.append(res)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", nargs="*", default=[])
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--vnull_extra", nargs="*", default=[])
    ap.add_argument("--sample", default="hpc_next/results_hpc/judge_sample.csv")
    ap.add_argument("--out", default="research/swarm/dose")
    a = ap.parse_args()
    sample = pd.read_csv(a.sample).set_index("uid")
    parts = []
    if a.core:
        parts.append(load_core(a.core))
    if a.extra or a.vnull_extra:
        parts.append(load_extra(a.extra + a.vnull_extra, sample))
    d = pd.concat(parts, ignore_index=True)
    T = table(d)
    T.round(4).to_csv(a.out + "_table.csv", index=False)
    cols = ["judge", "cond", "n_clips", "dconf_all", "dconf_all_lo", "dconf_all_hi", "dconf_en", "dconf_ja",
            "ja_minus_en", "ja_minus_en_lo", "ja_minus_en_hi", "auc_null", "auc", "dfrr_en", "dfrr_en_lo", "dfrr_en_hi", "dfrr_ja", "dfrr_ja_lo", "dfrr_ja_hi", "bias"]
    pd.set_option("display.width", 250)
    print(T[[c for c in cols if c in T]].round(3).to_string(index=False))
