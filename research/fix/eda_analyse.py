"""PREREG_SELECTIVE Part B analysis (EDA-H1 to H4) from eda_eval.py outputs of 13 runs (stock + 2x2x3 seeds).

Per run: FRR = s < run threshold (1% FAR on clean English calib negatives), speaker-weighted. Seeds averaged per
clip before speaker means. Held-out doses: v_fps8, v_crf40, v_occ75, r062, r050 (slow only on TalkVid).
Paired speaker bootstrap (same speakers resampled for every arm), B draws.
Usage: python eda_analyse.py DIR_WITH_<run>/ OUT.md [B]   (DIR/<run>/{pos_scores,neg_counts,auc}.csv, thresholds.json)
"""
import glob, json, os, sys
import numpy as np, pandas as pd

root, out = sys.argv[1], sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
HELD = ["v_fps8", "v_crf40", "v_occ75", "r062", "r050"]
P, N, AU = [], [], []
for d in sorted(glob.glob(f"{root}/*")):
    if not os.path.exists(f"{d}/pos_scores.csv"):
        continue
    th = json.load(open(f"{d}/thresholds.json"))
    p = pd.read_csv(f"{d}/pos_scores.csv", dtype={"speaker": str, "uid": str})
    p["rej"] = [s < th[r]["thr"] for s, r in zip(p.s, p.run)]
    P.append(p); N.append(pd.read_csv(f"{d}/neg_counts.csv", dtype={"speaker": str})); AU.append(pd.read_csv(f"{d}/auc.csv"))
P, N, AU = pd.concat(P), pd.concat(N), pd.concat(AU)
P["arm"] = P.run.str.replace(r"-s\d$", "", regex=True).str.replace("eda-", "")
N["arm"] = N.run.str.replace(r"-s\d$", "", regex=True).str.replace("eda-", "")
AU["arm"] = AU.run.str.replace(r"-s\d$", "", regex=True).str.replace("eda-", "")
arms = sorted(P.arm.unique())
# clip-level FRR averaged over seeds, then per speaker
c = P.groupby(["arm", "cond", "lang", "speaker", "uid"]).rej.mean().reset_index()
sp = c.groupby(["arm", "cond", "lang", "speaker"]).rej.mean().unstack("arm")   # rows (cond, lang, speaker), cols arm


def stats(sp, spk):
    """spk: dict lang -> array of speakers (bootstrap draw). Returns per arm: ja held-out mean, en held-out mean, clean pooled."""
    res = {}
    rows = []
    for lang, ss in spk.items():
        rows.append(sp.xs(lang, level="lang").reset_index().set_index("speaker").loc[ss].reset_index().assign(lang=lang))
    S = pd.concat(rows) if rows else sp.reset_index()
    m = S.groupby(["cond", "lang"])[arms].mean()
    for a in arms:
        held = lambda L: np.nanmean([m.loc[(cd, L), a] for cd in HELD if (cd, L) in m.index])
        res[a] = dict(ja_held=held("ja"), en_held=held("en"),
                      clean_pooled=S[S.cond == "clean"].groupby("lang")[a].mean().mean(),
                      ja_clean=m.loc[("clean", "ja"), a], en_clean=m.loc[("clean", "en"), a])
    return res


lang_spk = {l: sp.xs(l, level="lang").reset_index().speaker.unique() for l in sp.index.get_level_values("lang").unique()}
pt = stats(sp, lang_spk)
rng = np.random.default_rng(0)
bs = []
for _ in range(B):
    bs.append(stats(sp, {l: rng.choice(s, len(s)) for l, s in lang_spk.items()}))


def contrast(f):
    v = f(pt); b = np.array([f(x) for x in bs]); lo, hi = np.nanpercentile(b, [2.5, 97.5]); return v, lo, hi


C = {
    "EDA-H1 ja held-out FRR: enja-a1 minus enja-a0": lambda r: r["enja-a1"]["ja_held"] - r["enja-a0"]["ja_held"],
    "EDA-H2 clean pooled FRR: enja-a1 minus enja-a0": lambda r: r["enja-a1"]["clean_pooled"] - r["enja-a0"]["clean_pooled"],
    "EDA-H3 DiD (ja gain minus en gain), enja arms": lambda r: (r["enja-a0"]["ja_held"] - r["enja-a1"]["ja_held"]) - (r["enja-a0"]["en_held"] - r["enja-a1"]["en_held"]),
    "en held-out FRR: enja-a1 minus enja-a0": lambda r: r["enja-a1"]["en_held"] - r["enja-a0"]["en_held"],
    "ja held-out FRR: en-a1 minus en-a0": lambda r: r["en-a1"]["ja_held"] - r["en-a0"]["ja_held"],
    "ja clean FRR: enja-a0 minus en-a0 (language effect)": lambda r: r["enja-a0"]["ja_clean"] - r["en-a0"]["ja_clean"],
    "ja clean FRR: enja-a0 minus stock": lambda r: r["enja-a0"]["ja_clean"] - r["stock"]["ja_clean"],
    "ja-en clean gap, stock": lambda r: r["stock"]["ja_clean"] - r["stock"]["en_clean"],
    "ja-en clean gap, enja-a1": lambda r: r["enja-a1"]["ja_clean"] - r["enja-a1"]["en_clean"],
}
L = ["| contrast | value | 95% CI |", "|---|---|---|"]
for k, f in C.items():
    v, lo, hi = contrast(f); L.append(f"| {k} | {v:+.3f} | {lo:+.3f} to {hi:+.3f} |")
tab = sp.groupby(["cond", "lang"]).mean().round(3)
auc = AU.groupby(["arm", "cond", "lang"]).auc.mean().unstack("arm").round(3)
N["far"] = N.n_acc / N.n_neg.where(N.n_neg > 0)
far = N.groupby(["arm", "cond"]).apply(lambda g: g.n_acc.sum() / max(1, g.n_neg.sum())).unstack("arm").round(4)
txt = ("\n".join(L) + "\n\nFRR per condition and language (speaker-weighted, seeds averaged):\n\n" + tab.to_markdown()
       + "\n\nSwap AUC (seed mean):\n\n" + auc.loc["clean"].to_markdown()
       + "\n\nFalse accept on swap negatives at the clean threshold (EDA-H4):\n\n" + far.to_markdown() + "\n")
open(out, "w").write(txt); print(txt)
