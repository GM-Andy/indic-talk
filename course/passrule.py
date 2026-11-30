"""Pass rule from /mnt/project-files/course/PLAN_FIX.md, applied to eval_fix.py outputs.
Threshold per run: 99th percentile of swapped-audio scores of English calibration speakers (1% false accept).
Metrics on the evaluation half (calib==0): false rejection (true score below threshold) for ja and en,
swap accuracy (true > swap) all and ja. Paired speaker-clustered bootstrap within language (B draws);
seed arms are averaged over seeds inside each draw. Usage: python passrule.py EVAL_DIR OUT_CSV
"""
import glob, re, sys
import numpy as np, pandas as pd
D, OUT = sys.argv[1], sys.argv[2]
B = 2000
E = pd.concat([pd.read_csv(f, dtype={"speaker": str}) for f in glob.glob(f"{D}/eval_*.csv")]).drop_duplicates(["uid", "run", "cond"])
W = E[E.cond.isin(["true", "swap"])].pivot_table(index=["uid", "lang", "speaker", "calib", "run"], columns="cond", values="score").reset_index()
tau = {}
for r, g in W.groupby("run"):
    c = g[(g.lang == "en") & (g.calib == 1)]
    tau[r] = np.nanpercentile(c.swap, 99)
W["rej"] = (W["true"] < W.run.map(tau)).astype(float)
W["acc"] = (W["true"] > W["swap"]).astype(float)
W = W[W.calib == 0]
arm = lambda r: re.sub(r"_s\d+", "", r)
W["arm"] = W.run.map(arm)
W["seed"] = W.run.str.extract(r"_s(\d+)")[0]
spk = {l: sorted(g.speaker.unique()) for l, g in W.groupby("lang") if l in ("en", "ja")}
idx = {(l, s): g for (l, s), g in W.groupby(["lang", "speaker"])}
def stat(parts):
    d = pd.concat(parts)
    out = {}
    for a, g in d.groupby("arm"):
        for l in ("en", "ja"):
            h = g[g.lang == l]
            out[(a, f"frr_{l}")] = h.rej.mean() * 100
            out[(a, f"acc_{l}")] = h.acc.mean()
        out[(a, "acc_all")] = g.acc.mean()
    return pd.Series(out)
full = stat(list(idx.values()))
rng = np.random.default_rng(0)
dr = []
for _ in range(B):
    pick = [(l, s) for l, ss in spk.items() for s in rng.choice(ss, len(ss))]
    dr.append(stat([idx[k] for k in pick if k in idx]))
dr = pd.DataFrame(dr)
arms = sorted({a for a, _ in full.index})
print("speakers eval:", {l: len(s) for l, s in spk.items()})
rows = []
refs = {"run": "pretrained_run", "clip_conv": "pretrained_run", "pretrained_clip_conv": "pretrained_run",
        "run_mt_en": "pretrained_run", "run_mt_enja": "run_mt_en", "clip_conv_mt_en": "pretrained_run"}
for a in arms:
    ref = refs.get(a, "pretrained_run")
    row = {"arm": a, "ref": ref, "n_seeds": W[W.arm == a].seed.nunique()}
    for m in ["frr_ja", "frr_en", "acc_all", "acc_ja"]:
        row[m] = full[(a, m)]
        if ref in arms and a != ref:
            d = dr[(a, m)] - dr[(ref, m)]
            row["d_" + m] = full[(a, m)] - full[(ref, m)]
            row["d_" + m + "_lo"], row["d_" + m + "_hi"] = np.nanpercentile(d, [2.5, 97.5])
    rows.append(row)
R = pd.DataFrame(rows); R.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
print("thresholds", {k: round(v, 3) for k, v in tau.items()})
