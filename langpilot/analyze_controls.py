"""Amendment 2 controls on wave 2: released Wav2Lip expert fine-tuned on EN vs JA (R1) and tower
fine-tunes from the EN judges (R2). Same metrics and speaker bootstrap as analyze_confirm.py.
Family (Holm): R1:D, R2:full, R2:audio, R2:video.
Usage: analyze_controls.py scores_ctrl.csv --out DIR"""
import argparse, collections, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("scores"); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=4000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = pd.read_csv(a.scores)
df = df[df.ok == 1].copy()
df = df[df.uid.map(df.groupby("uid").run.nunique()) == df.run.nunique()]   # clips scored by every run
langs = ["en", "ja", "ko", "zh"]
runs = sorted(df.run.unique())
spk_by_lang = {L: np.array(sorted(df[df.lang == L].spk.unique())) for L in langs}
piv = {}
for r in runs:
    d = df[df.run == r]
    piv[r] = dict(spk=d.spk.values, lang=d.lang.values, conf=d.conf.values, acc=(d.offset.abs() <= 1).values)


def stats(d, w):
    ww = np.array([w.get(s, 0.0) for s in d["spk"]]); c = d["conf"]; en = d["lang"] == "en"
    mu_en = np.average(c[en], weights=ww[en]); sd_en = np.sqrt(np.average((c[en] - mu_en) ** 2, weights=ww[en]))
    o = np.argsort(c[en]); cw = np.cumsum(ww[en][o]); thr = c[en][o][np.searchsorted(cw, 0.1 * cw[-1])]
    out = {}
    for L in langs:
        k = d["lang"] == L
        out[f"gap_{L}"] = (np.average(c[k], weights=ww[k]) - mu_en) / sd_en
        out[f"frr_{L}"] = np.average(c[k] < thr, weights=ww[k])
        out[f"acc1_{L}"] = np.average(d["acc"][k], weights=ww[k])
    return out


def group(r):  # run name without seed
    return r.rsplit("_s", 1)[0] if "_s" in r else r


def all_stats(w):
    per = {r: stats(piv[r], w) for r in runs}
    g = collections.defaultdict(list)
    for r, s in per.items():
        g[group(r)].append(s)
    gm = {k: {m: float(np.mean([s[m] for s in v])) for m in v[0]} for k, v in g.items()}
    G = lambda k: gm[k]["gap_ja"]
    if "ls_EN" in gm:    # amendment 2, R1 for LatentSync's StableSyncNet
        return per, gm, {"LS:D": G("ls_JA") - G("ls_EN"), "LS:EN_vs_base": G("ls_EN") - G("ls_base"),
                         "LS:JA_vs_base": G("ls_JA") - G("ls_base")}
    if "r1c_EN" in gm:   # amendment 3 (exploratory): R1 rerun at lr 1e-4
        return per, gm, {"R1c:D": G("r1c_JA") - G("r1c_EN"), "R1c:EN_vs_base": G("r1c_EN") - G("r1_base"),
                         "R1c:JA_vs_base": G("r1c_JA") - G("r1_base")}
    con = {"R1:D": G("r1_JA") - G("r1_EN"), "R2:full": G("r2_full") - G("r2_ctrl"),
           "R2:audio": G("r2_audio") - G("r2_ctrl"), "R2:video": G("r2_video") - G("r2_ctrl"),
           "R1:EN_vs_base": G("r1_EN") - G("r1_base"), "R2:ctrl_vs_start": G("r2_ctrl") - G("sn_EN")}
    return per, gm, con


per, gm, con = all_stats({s: 1.0 for L in langs for s in spk_by_lang[L]})
rng = np.random.default_rng(0)
bcon, bgm = collections.defaultdict(list), collections.defaultdict(list)
for _ in range(a.reps):
    w = {}
    for L in langs:
        for k, n in zip(*np.unique(rng.choice(spk_by_lang[L], len(spk_by_lang[L])), return_counts=True)):
            w[k] = float(n)
    _, g, c = all_stats(w)
    for k, v in c.items():
        bcon[k].append(v)
    for k, ms in g.items():
        for m, v in ms.items():
            bgm[(k, m)].append(v)
ci = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]
pval = lambda xs: float(min(1.0, 2 * min(np.mean(np.array(xs) <= 0), np.mean(np.array(xs) >= 0))))
fam = [k for k in ["R1:D", "R2:full", "R2:audio", "R2:video", "R1c:D", "LS:D"] if k in con]
ps = sorted((pval(bcon[k]), k) for k in fam); padj, mx = {}, 0.0
for i, (p, k) in enumerate(ps):
    mx = max(mx, min(1.0, (len(ps) - i) * p)); padj[k] = mx
pairs = {"LS:D": ("ls_JA", "ls_EN"), "R1c:D": ("r1c_JA", "r1c_EN"), "R1:D": ("r1_JA", "r1_EN"), "R2:full": ("r2_full", "r2_ctrl"), "R2:audio": ("r2_audio", "r2_ctrl"),
         "R2:video": ("r2_video", "r2_ctrl")}
seed = {k: [per[f"{x}_s{s}"]["gap_ja"] - per[f"{y}_s{s}"]["gap_ja"] for s in range(3)] for k, (x, y) in pairs.items()
        if k in con}
res = dict(contrasts={k: dict(est=float(v), ci95=ci(bcon[k]), p_boot=pval(bcon[k]), p_holm=padj.get(k),
                              seed_pairs=seed.get(k)) for k, v in con.items()},
           groups={k: {m: dict(est=v, ci95=ci(bgm[(k, m)])) for m, v in ms.items()} for k, ms in gm.items()},
           validity={r: dict(acc1_ko=s["acc1_ko"], valid=bool(s["acc1_ko"] >= 0.40)) for r, s in per.items()},
           n_clips={L: int((piv[runs[0]]["lang"] == L).sum()) for L in langs}, reps=a.reps)
json.dump(res, open(os.path.join(a.out, "controls_analysis.json"), "w"), indent=1)
pd.DataFrame([dict(run=r, **s) for r, s in per.items()]).round(4).to_csv(os.path.join(a.out, "controls_per_run.csv"), index=False)
rows = [dict(contrast=k, est=round(v["est"], 3), lo=round(v["ci95"][0], 3), hi=round(v["ci95"][1], 3),
             p_holm=None if v["p_holm"] is None else round(v["p_holm"], 4),
             seed_pairs=";".join(f"{x:.2f}" for x in v["seed_pairs"]) if v["seed_pairs"] else "")
        for k, v in res["contrasts"].items()]
pd.DataFrame(rows).to_csv(os.path.join(a.out, "controls_contrasts.csv"), index=False)
print(pd.DataFrame(rows).to_string(index=False))
print({k: round(v["gap_ja"]["est"], 3) for k, v in res["groups"].items()})
