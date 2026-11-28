"""Control for the symmetry gap: is it only because non-English clips start nearer the threshold?
Reweights held-out English in-sync clips to match each language's clean-probability distribution
(10 bins of clean P(in sync)), then compares the edit's mean drop in P and flip rate. Exploratory."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import calib_analyse as C

rng = np.random.default_rng(11)
paths = {"talkvid": [p for p in sys.argv[1:] if "rt-dose-core" in p], "vb2": [p for p in sys.argv[1:] if "rt-vb2-dose" in p]}
rows = []
for ds, ps in paths.items():
    d = C.load_core(ps)
    d = d[d.cond.isin(C.CONDS)].drop_duplicates(["uid", "cond", "pair", "judge"]).copy()
    d["spk"] = d.lang + "_" + d.speaker_id.astype(str)
    d["calib"] = (d.lang == "en") & d.spk.map(C.is_calib)
    for j in ["syncnet_v2", "synchformer", "stable_syncnet"]:
        g = d[d.judge == j]
        n0 = g[(g.cond == "v_null") & g.calib]
        f = C.platt(n0.score.to_numpy(), (n0.pair == "pos").astype(float).to_numpy())
        g = g[~g.calib & (g.pair == "pos")].copy()
        g["p"] = f(g.score.to_numpy())
        P = g.set_index(["uid", "cond"]).p.unstack()
        meta = g.drop_duplicates("uid").set_index("uid")[["lang", "spk"]]
        for c in ["v_fps8", "v_crf34", "v_crf40", "v_occ75", "v_occfh50"]:
            if c not in P:
                continue
            t = pd.DataFrame({"p0": P.v_null, "p1": P[c]}).dropna().join(meta)
            t = t[t.p0 >= 0.5]                      # clips accepted when clean
            t["drop"] = t.p0 - t.p1
            t["flip"] = (t.p1 < 0.5).astype(float)
            t["bin"] = pd.cut(t.p0, [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0001], include_lowest=True)
            en = t[t.lang == "en"]
            for L in [L for L in t.lang.unique() if L != "en"]:
                tl = t[t.lang == L]
                # weight English clips so their clean-p bins match language L
                wl = tl.bin.value_counts(normalize=True)
                we = en.bin.value_counts(normalize=True)
                w = en.bin.map(wl / we).astype(float).fillna(0)
                def est(tl_, en_, w_):
                    return tl_.flip.mean() - np.average(en_.flip, weights=w_) if w_.sum() > 0 else np.nan
                obs = est(tl, en, w)
                # speaker bootstrap
                sl, se = tl.spk.unique(), en.spk.unique()
                bs = []
                for _ in range(500):
                    a = tl.set_index("spk").loc[rng.choice(sl, len(sl))].reset_index()
                    b = en.set_index("spk").loc[rng.choice(se, len(se))].reset_index()
                    wb = b.bin.map(a.bin.value_counts(normalize=True) / b.bin.value_counts(normalize=True)).astype(float).fillna(0)
                    bs.append(est(a, b, wb))
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                rows.append(dict(dataset=ds, judge=j, cond=c, lang=L, n=len(tl), flip_L=tl.flip.mean(),
                                 flip_en_raw=en.flip.mean(), flip_en_matched=np.average(en.flip, weights=w) if w.sum() else np.nan,
                                 matched_gap=obs, lo=lo, hi=hi, en_cover=float((w > 0).mean())))
R = pd.DataFrame(rows)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
print(R[R.lang.isin(["ja", "ko"])].round(3).to_string(index=False))
R.round(4).to_csv(os.path.join(os.path.dirname(__file__), "calib_matched.csv"), index=False)
