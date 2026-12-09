"""Confirmation analysis, fixed in research/langpilot/PREREG_CONFIRM.md before any confirmation run.

usage: python analyze_confirm.py SCORES_CSV [..] --out DIR [--reps 4000] [--permute_lang]
Run names are <NET>_<ARM>_s<seed> with NET in {sn, tf} and ARM in {EN, JA, ZH, MIXa, MIXb}.
Per run and test language L (en, ja, ko, zh):
  gap_L  = (mean conf_L - mean conf_en) / SD(conf_en)       standardized gap against English
  pr_L   = mean percentile rank of L clips among all of the run's clips (no reference language)
  frr_L  = share of L clips below the 10th percentile of English conf
  acc1_L = share of clips judged within 1 frame of sync
Contrasts per NET, on arm means over seeds:
  D      = gap_ja(JA) - gap_ja(EN)        H1 (primary)
  S_ja   = gap_ja(JA) - gap_ja(ZH)        H3: own language, not just "not English"
  S_zh   = gap_zh(ZH) - gap_zh(JA)        H3
  D_null = gap_ja(MIXb) - gap_ja(MIXa)    speaker-sampling control
  secondary: D_frr, D_ko, E_zh = gap_zh(ZH) - gap_zh(EN), R_ja = pr_ja(JA) - pr_ja(EN),
             R_zh = pr_zh(ZH) - pr_zh(JA)
Inference: cluster bootstrap over evaluation speakers (same draws for every run), 95% percentile CIs,
two-sided bootstrap p-values, Holm within each family (H1: D for 2 nets; H3: S_ja, S_zh for 2 nets).
Validity: a run is valid if acc1 on Korean (no arm trains on Korean) is >= 0.40.
"""
import argparse, collections, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("scores", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--reps", type=int, default=4000); ap.add_argument("--permute_lang", action="store_true")
ap.add_argument("--adjust", help="quality_features.py CSV: regress conf on log kbps, log face width and "
                "source height, fit per run on English clips, and analyse the residuals")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = pd.concat([pd.read_csv(s) for s in a.scores])
df = df[df.ok == 1].copy()
m = df.run.str.extract(r"(sn|tf)_(EN|JA|ZH|MIXa|MIXb)_s(\d+)")
df["net"], df["arm"], df["seed"] = m[0], m[1], m[2].astype(int)
df["run"] = df.net + "_" + df.arm + "_s" + df.seed.astype(str)
if a.permute_lang:   # dry run: shuffle speaker labels within en+ja+zh, the languages the arms train on
    rng = np.random.default_rng(12345)
    sp = df[df.lang.isin(["en", "ja", "zh"])].groupby("spk").lang.first()
    perm = dict(zip(sp.index, rng.permutation(sp.values)))
    df["lang"] = [perm.get(s, l) for s, l in zip(df.spk, df.lang)]
r2 = {}
if a.adjust:
    q = pd.read_csv(a.adjust)
    df = df.merge(q, on="uid", how="inner")
    X = np.column_stack([np.log(df.kbps), np.log(df.face_w), df.src_h / 360.0])
    for r in df.run.unique():
        k = (df.run == r).values; e = k & (df.lang == "en").values
        Xe = np.column_stack([np.ones(e.sum()), X[e]]); b, *_ = np.linalg.lstsq(Xe, df.conf.values[e], rcond=None)
        fit = Xe @ b; y = df.conf.values[e]
        r2[r] = float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        df.loc[k, "conf"] = df.conf.values[k] - (X[k] - X[e].mean(0)) @ b[1:]
langs = ["en", "ja", "ko", "zh"]
runs = sorted(df.run.unique())
spk_by_lang = {L: np.array(sorted(df[df.lang == L].spk.unique())) for L in langs}
piv = {}
for r in runs:
    d = df[df.run == r]
    c = d.conf.values
    piv[r] = dict(spk=d.spk.values, lang=d.lang.values, conf=c, acc=(d.offset.abs() <= 1).values,
                  rank=pd.Series(c).rank(pct=True).values)


def stats(d, w):
    ww = np.array([w.get(s, 0.0) for s in d["spk"]])
    out = {}
    en = d["lang"] == "en"; c = d["conf"]
    mu_en = np.average(c[en], weights=ww[en]); sd_en = np.sqrt(np.average((c[en] - mu_en) ** 2, weights=ww[en]))
    o = np.argsort(c[en]); cw = np.cumsum(ww[en][o]); thr = c[en][o][np.searchsorted(cw, 0.1 * cw[-1])]
    for L in langs:
        k = d["lang"] == L
        if ww[k].sum() == 0:
            continue
        mu = np.average(c[k], weights=ww[k])
        out[f"gap_{L}"] = (mu - mu_en) / sd_en
        out[f"pr_{L}"] = np.average(d["rank"][k], weights=ww[k])
        out[f"frr_{L}"] = np.average(c[k] < thr, weights=ww[k])
        out[f"acc1_{L}"] = np.average(d["acc"][k], weights=ww[k])
        out[f"conf_{L}"] = mu
    return out


def contrasts(am):
    con = {}
    for net in ("sn", "tf"):
        g = lambda arm, k: am.get(f"{net}_{arm}", {}).get(k, np.nan)
        con[f"{net}:D"] = g("JA", "gap_ja") - g("EN", "gap_ja")
        con[f"{net}:S_ja"] = g("JA", "gap_ja") - g("ZH", "gap_ja")
        con[f"{net}:S_zh"] = g("ZH", "gap_zh") - g("JA", "gap_zh")
        con[f"{net}:D_null"] = g("MIXb", "gap_ja") - g("MIXa", "gap_ja")
        con[f"{net}:D_frr"] = g("EN", "frr_ja") - g("JA", "frr_ja")
        con[f"{net}:D_ko"] = g("JA", "gap_ko") - g("EN", "gap_ko")
        con[f"{net}:E_zh"] = g("ZH", "gap_zh") - g("EN", "gap_zh")
        con[f"{net}:R_ja"] = g("JA", "pr_ja") - g("EN", "pr_ja")
        con[f"{net}:R_zh"] = g("ZH", "pr_zh") - g("JA", "pr_zh")
    return {k: v for k, v in con.items() if not np.isnan(v)}


def all_stats(w):
    per_run = {r: stats(piv[r], w) for r in runs}
    arm = collections.defaultdict(list)
    for r, s in per_run.items():
        arm[r.rsplit("_s", 1)[0]].append(s)
    am = {k: {m_: float(np.mean([s[m_] for s in v])) for m_ in v[0]} for k, v in arm.items()}
    return per_run, am, contrasts(am)


w0 = {s: 1.0 for L in langs for s in spk_by_lang[L]}
per_run, am, con = all_stats(w0)
rng = np.random.default_rng(0)
boot_arm, boot_con = collections.defaultdict(list), collections.defaultdict(list)
for _ in range(a.reps):
    w = {}
    for L in langs:
        s = spk_by_lang[L]
        for k, n in zip(*np.unique(rng.choice(s, len(s)), return_counts=True)):
            w[k] = float(n)
    _, bam, bcon = all_stats(w)
    for k, v in bcon.items():
        boot_con[k].append(v)
    for arm_, ms in bam.items():
        for m_, v in ms.items():
            boot_arm[(arm_, m_)].append(v)
ci = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]
pval = lambda xs: float(min(1.0, 2 * min(np.mean(np.array(xs) <= 0), np.mean(np.array(xs) >= 0))))


def holm(keys):
    ps = sorted((pval(boot_con[k]), k) for k in keys if k in boot_con)
    out, run_max = {}, 0.0
    for i, (p, k) in enumerate(ps):
        run_max = max(run_max, min(1.0, (len(ps) - i) * p)); out[k] = run_max
    return out


fam = {"H1": [f"{n}:D" for n in ("sn", "tf")], "H3": [f"{n}:{c}" for n in ("sn", "tf") for c in ("S_ja", "S_zh")]}
padj = {k: v for f in fam.values() for k, v in holm(f).items()}


def seed_pairs(net, a1, a2, key):
    return [per_run[f"{net}_{a1}_s{k}"][key] - per_run[f"{net}_{a2}_s{k}"][key] for k in range(10)
            if f"{net}_{a1}_s{k}" in per_run and f"{net}_{a2}_s{k}" in per_run]


res = dict(
    contrasts={k: dict(est=float(v), ci95=ci(boot_con[k]), p_boot=pval(boot_con[k]), p_holm=padj.get(k))
               for k, v in con.items()},
    seed_pairs={f"{n}:{name}": seed_pairs(n, a1, a2, key) for n in ("sn", "tf") for name, a1, a2, key in
                (("D", "JA", "EN", "gap_ja"), ("S_ja", "JA", "ZH", "gap_ja"), ("S_zh", "ZH", "JA", "gap_zh"))},
    validity={r: dict(acc1_ko=s.get("acc1_ko"), valid=bool(s.get("acc1_ko", 0) >= 0.40)) for r, s in per_run.items()},
    arms={arm_: {m_: dict(est=float(v), ci95=ci(boot_arm[(arm_, m_)])) for m_, v in ms.items()} for arm_, ms in am.items()},
    runs={r: {m_: float(v) for m_, v in s.items()} for r, s in per_run.items()},
    n_clips={L: int((piv[runs[0]]["lang"] == L).sum()) for L in langs},
    n_speakers={L: int(len(spk_by_lang[L])) for L in langs}, permuted=a.permute_lang, reps=a.reps)
res["adjust_r2_en"] = r2
json.dump(res, open(os.path.join(a.out, "confirm_analysis.json"), "w"), indent=1)
pd.DataFrame([dict(run=r, **s) for r, s in per_run.items()]).to_csv(os.path.join(a.out, "per_run.csv"), index=False)
for k, v in res["contrasts"].items():
    print(f"{k:12s} {v['est']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] p_holm={v['p_holm']}")
print("invalid runs:", [r for r, v in res["validity"].items() if not v["valid"]])
