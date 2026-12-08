"""Pilot analysis, fixed in research/langpilot/PREREG.md before any judge is trained.

usage: python analyze.py SCORES_CSV [SCORES_CSV ..] --out DIR [--reps 4000] [--permute_lang]
Run names are <ARM>_s<seed>. Per run and test language L (en, ja, ko, zh):
  gap_L  = (mean conf_L - mean conf_en) / SD(conf_en)     standardized language gap
  frr_L  = share of L clips below the 10th percentile of English conf (English FRR = 10% by construction)
  acc1_L = share of clips judged within 1 frame of sync
Contrasts, averaged over the seeds of each arm:
  D      = gap_ja(JA) - gap_ja(EN)       primary (H1: D > 0)
  D_null = gap_ja(MIXb) - gap_ja(MIXa)   same language mix, other speakers
  D_frr  = frr_ja(EN) - frr_ja(JA)
CIs: cluster bootstrap over evaluation speakers (the same resample for every run, so arms are
paired), 95% percentile. --permute_lang shuffles speaker language labels within en+ja (a dry run
of the code on null data; done once before the real read).
"""
import argparse, collections, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("scores", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--reps", type=int, default=4000); ap.add_argument("--permute_lang", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
df = pd.concat([pd.read_csv(s) for s in a.scores])
df = df[df.ok == 1].copy()
# run directories may carry a variant tag (mw_JA_s0, EN_s0_mw); keep only <ARM>_s<seed>
df["run"] = df.run.str.extract(r"(EN|JA|MIXa|MIXb)_s(\d+)").agg("_s".join, axis=1)
df["arm"] = df.run.str.rsplit("_s", n=1).str[0]
if a.permute_lang:
    rng = np.random.default_rng(12345)
    sp = df[df.lang.isin(["en", "ja"])].groupby("spk").lang.first()
    perm = dict(zip(sp.index, rng.permutation(sp.values)))
    df["lang"] = [perm.get(s, l) for s, l in zip(df.spk, df.lang)]
runs = sorted(df.run.unique()); langs = ["en", "ja", "ko", "zh"]
spk_by_lang = {L: np.array(sorted(df[df.lang == L].spk.unique())) for L in langs}
# per-run, per-speaker sums so that a bootstrap draw is a weighted sum
piv = {}
for r in runs:
    d = df[df.run == r]
    piv[r] = d


def stats(d, w):
    """d: one run's clips; w: dict spk -> weight (bootstrap multiplicity)."""
    ww = d.spk.map(w).fillna(0).values
    out = {}
    en = d.lang.values == "en"
    c = d.conf.values; acc = (d.offset.abs() <= 1).values
    mu_en = np.average(c[en], weights=ww[en]); sd_en = np.sqrt(np.average((c[en] - mu_en) ** 2, weights=ww[en]))
    # weighted 10th percentile of English conf
    o = np.argsort(c[en]); cw = np.cumsum(ww[en][o]); thr = c[en][o][np.searchsorted(cw, 0.1 * cw[-1])]
    for L in langs:
        m = d.lang.values == L
        if ww[m].sum() == 0:
            continue
        mu = np.average(c[m], weights=ww[m])
        out[f"gap_{L}"] = (mu - mu_en) / sd_en
        out[f"frr_{L}"] = np.average(c[m] < thr, weights=ww[m])
        out[f"acc1_{L}"] = np.average(acc[m], weights=ww[m])
        out[f"conf_{L}"] = mu
    return out


def all_stats(w):
    per_run = {r: stats(piv[r], w) for r in runs}
    arm = collections.defaultdict(list)
    for r, s in per_run.items():
        arm[r.rsplit("_s", 1)[0]].append(s)
    am = {k: {m: np.mean([s[m] for s in v]) for m in v[0]} for k, v in arm.items()}
    con = {}
    if "JA" in am and "EN" in am:
        con["D"] = am["JA"]["gap_ja"] - am["EN"]["gap_ja"]
        con["D_frr"] = am["EN"]["frr_ja"] - am["JA"]["frr_ja"]
        for L in ("ko", "zh"):
            con[f"D_{L}"] = am["JA"][f"gap_{L}"] - am["EN"][f"gap_{L}"]
    if "MIXa" in am and "MIXb" in am:
        con["D_null"] = am["MIXb"]["gap_ja"] - am["MIXa"]["gap_ja"]
    return per_run, am, con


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
        for m, v in ms.items():
            boot_arm[(arm_, m)].append(v)
ci = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]
res = dict(contrasts={k: dict(est=float(v), ci95=ci(boot_con[k])) for k, v in con.items()},
           arms={arm_: {m: dict(est=float(v), ci95=ci(boot_arm[(arm_, m)])) for m, v in ms.items()} for arm_, ms in am.items()},
           runs={r: {m: float(v) for m, v in s.items()} for r, s in per_run.items()},
           seed_pairs_D=[float(per_run[f"JA_s{k}"]["gap_ja"] - per_run[f"EN_s{k}"]["gap_ja"])
                         for k in range(10) if f"JA_s{k}" in per_run and f"EN_s{k}" in per_run],
           n_clips={L: int((df[df.run == runs[0]].lang == L).sum()) for L in langs},
           n_speakers={L: int(len(spk_by_lang[L])) for L in langs}, permuted=a.permute_lang)
json.dump(res, open(os.path.join(a.out, "pilot_analysis.json"), "w"), indent=1)
pd.DataFrame([dict(run=r, **s) for r, s in per_run.items()]).to_csv(os.path.join(a.out, "per_run.csv"), index=False)
print(json.dumps(res["contrasts"], indent=1)); print("seed pairs D:", res["seed_pairs_D"])
