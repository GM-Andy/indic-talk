"""F4 of research/fix/PREREG_FIX.md: score the trained heads written by train_heads.py.

Per arm (objective x window x seed): Japanese/Korean rejection at the 10%-English bar, MediaPipe
and ROI motion slopes (SD of English, language fixed effects), en minus ja gap, swap AUC, and
rejection at 1% false accepts. Then mean and sd over seeds, and paired seed-level contrasts:
objective effect (softmax minus contrastive, same window and seed) vs window effect (9 minus 1,
same objective and seed). CIs on single seeds are speaker-clustered bootstraps (seed 0 only).
python fix/analyse_heads.py --heads fix/results/heads.csv --scores fix/results/clip_scores.csv --out fix/results
"""
import argparse
import json

import numpy as np
import pandas as pd

from analyse import MAIN, auc, boot_ci, slope


def arm_stats(p, n, ci=False):
    en = p[p.lang == "en"].conf
    mu, sd = en.mean(), en.std()
    p = p.assign(z=(p.conf - mu) / sd)
    thr = np.percentile(en, 10)
    out = {}
    for L in ["ja", "ko"]:
        out[f"rej_{L}"] = float((p.loc[p.lang == L, "conf"] < thr).mean())
    sub = p[p.lang.isin(MAIN)]
    for m in ["aper", "roi"]:
        out[f"slope_{m}"] = slope(sub.assign(logm=sub[f"logm_{m}"]), "z")
    out["gap_en_ja"] = float(p.loc[p.lang == "en", "z"].mean() - p.loc[p.lang == "ja", "z"].mean())
    out["auc_all"] = auc(p.conf, n.conf)
    for L in ["en", "ja"]:
        out[f"auc_{L}"] = auc(p.loc[p.lang == L, "conf"], n.loc[n.lang == L, "conf"])
    t1 = np.percentile(n.conf, 99)  # 1% of swapped pairs pass
    for L in ["en", "ja"]:
        out[f"rej_far1_{L}"] = float((p.loc[p.lang == L, "conf"] < t1).mean())
    if ci:
        dj = p[p.lang == "ja"]
        out["rej_ja_ci"] = [round(float(x), 3) for x in boot_ci(dj, lambda x: (x.conf < thr).mean())]
        out["slope_aper_ci"] = [round(float(x), 3) for x in
                                boot_ci(sub.assign(logm=sub.logm_aper), lambda x: slope(x, "z"), n=1000)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    h = pd.read_csv(a.heads)
    s = pd.read_csv(a.scores, dtype={"speaker": str})
    s["logm_aper"] = np.log(s.aper_speed)
    s["logm_roi"] = np.log(s.roi_motion)
    meta = s[["uid", "lang", "speaker", "logm_aper", "logm_roi"]]
    h = h.merge(meta, on="uid")

    # frozen SyncNet LSE-C as the reference arm, scored by the same code
    sw = pd.read_csv(a.scores.replace("clip_scores", "swap_scores"))
    ref = arm_stats(s.assign(conf=s.conf), sw[["uid", "lang", "conf"]], ci=True)

    rows = []
    cis = {}
    for (obj, win, seed), g in h.groupby(["obj", "win", "seed"]):
        p, n = g[g.kind == "pos"], g[g.kind == "neg"]
        st = arm_stats(p, n, ci=(seed == 0))
        if seed == 0:
            cis[f"{obj}_w{win}"] = {k: st.pop(k) for k in ["rej_ja_ci", "slope_aper_ci"]}
        rows.append(dict(obj=obj, win=win, seed=seed, **st))
    r = pd.DataFrame(rows)
    r.to_csv(f"{a.out}/heads_arms.csv", index=False)
    met = [c for c in r.columns if c not in ("obj", "win", "seed")]
    agg = r.groupby(["obj", "win"])[met].agg(["mean", "std"]).round(3)

    # paired contrasts at seed level
    piv = r.set_index(["obj", "win", "seed"])
    obj_eff = (piv.xs("softmax", level="obj") - piv.xs("contrastive", level="obj"))
    wins = sorted(r.win.unique())
    win_eff = piv.xs(wins[-1], level="win") - piv.xs(wins[0], level="win")
    res = {"reference_lsec": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ref.items()},
           "arms": {f"{o}_w{w}": {m: [agg.loc[(o, w), (m, "mean")], agg.loc[(o, w), (m, "std")]] for m in met}
                    for o, w in agg.index},
           "seed0_ci": cis,
           "objective_effect_softmax_minus_contrastive": {
               m: [round(float(obj_eff[m].mean()), 3), round(float(obj_eff[m].std()), 3), int(len(obj_eff))]
               for m in ["slope_aper", "slope_roi", "rej_ja", "gap_en_ja", "auc_all", "rej_far1_ja"]},
           f"window_effect_w{wins[-1]}_minus_w{wins[0]}": {
               m: [round(float(win_eff[m].mean()), 3), round(float(win_eff[m].std()), 3), int(len(win_eff))]
               for m in ["slope_aper", "slope_roi", "rej_ja", "gap_en_ja", "auc_all", "rej_far1_ja"]}}
    json.dump(res, open(f"{a.out}/summary_heads.json", "w"), indent=1, default=float)
    print(agg[["rej_ja", "slope_aper", "gap_en_ja", "auc_all", "auc_ja", "rej_far1_ja"]].to_string())
    print(json.dumps({k: res[k] for k in res if k != "arms"}, indent=1, default=float))


if __name__ == "__main__":
    main()
