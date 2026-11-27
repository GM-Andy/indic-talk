"""VoxBlink2 split A analysis for PREREG_VOXBLINK2.md section 6 (V1 to V4). Exploratory: split A only.

usage: python vb2_analyse.py JUDGES_CSV SAMPLE_CSV OUT_DIR [B=2000]
JUDGES_CSV: rep_judges.py output (one or several shards concatenated). SAMPLE_CSV: the rep sample
(youtube_id = VoxBlink2 speaker id, so the cluster is the speaker). Exclusion 4 of the prereg: the judge
pipeline's own rule (face_rate < 0.6 or n_frames < 100). Threshold tau_j = 10th percentile of English
true-pair scores, re-estimated inside every bootstrap resample (speakers resampled within language).
FRR = share of a language's true pairs below tau_j. Gap = (mean_en - mean_lang) / SD of all true pairs of that judge.
AUC = P(score_true > score_swap) over the language's pairs. CIs are percentile, 95%; one-sided lower bounds are the 5th percentile.
Writes OUT_DIR/frr.csv, gap.csv, auc.csv, tests.csv, summary.md.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

J, S, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
OUT.mkdir(parents=True, exist_ok=True)
import os
JUDGES = os.environ.get("JUDGES", "syncnet_v2,stable_syncnet,synchformer,synchformer_full").split(",")
LANGS = ["en", "ja", "ko", "zh"]
rng = np.random.default_rng(0)

j = pd.read_csv(J, dtype={"uid": str}); j["score"] = pd.to_numeric(j.score, errors="coerce")
s = pd.read_csv(S, dtype={"uid": str}).rename(columns={"youtube_id": "spk"})
s = s[s.uid.isin(set(j.uid))]          # only the clips of the shards in JUDGES_CSV
t = j[j.judge == "timing"][["uid", "face_rate", "n_frames"]]
ok = set(t[(t.face_rate >= 0.6) & (t.n_frames >= 100)].uid)
fail = s[~s.uid.isin(set(t.uid))].groupby("lang").size()
excl = s[s.uid.isin(set(t.uid) - ok)].groupby("lang").size()
d = j[j.uid.isin(ok) & j.judge.isin(JUDGES) & j.pair.isin(["true", "swap"]) & j.score.notna()].merge(s[["uid", "spk"]], on="uid")
T = d[d.pair == "true"]; W = d[d.pair == "swap"]
spk = {l: sorted(T[T.lang == l].spk.unique()) for l in LANGS}


def stats(Tj, Wj, speakers):
    """One draw. Tj, Wj: frames of one judge. speakers: dict lang -> array of speaker ids (with repeats)."""
    out = {}
    by = {l: Tj[Tj.lang == l] for l in LANGS}
    grp = {l: dict(tuple(by[l].groupby("spk").score)) for l in LANGS}
    gw = {l: dict(tuple(Wj[Wj.lang == l].groupby("spk").score)) for l in LANGS}
    vals = {l: np.concatenate([grp[l][k].values for k in speakers[l] if k in grp[l]]) for l in LANGS}
    wv = {l: np.concatenate([gw[l][k].values for k in speakers[l] if k in gw[l]] or [np.array([])]) for l in LANGS}
    tau = np.quantile(vals["en"], 0.10)
    allv = np.concatenate([vals[l] for l in LANGS]); sd = allv.std()
    for l in LANGS:
        out[("frr", l)] = float((vals[l] < tau).mean())
        out[("gap", l)] = float((vals["en"].mean() - vals[l].mean()) / sd)
        if len(wv[l]) and len(vals[l]):
            a, b = vals[l], wv[l]
            out[("auc", l)] = float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()) if len(a) * len(b) < 4e6 else float(np.mean([(rng.choice(a, 2000)[:, None] > rng.choice(b, 2000)[None, :]).mean()]))
    return out


rows = []
for jd in JUDGES:
    Tj, Wj = T[T.judge == jd], W[W.judge == jd]
    pt = stats(Tj, Wj, {l: np.array(spk[l]) for l in LANGS})
    bs = []
    for _ in range(B):
        bs.append(stats(Tj, Wj, {l: rng.choice(spk[l], len(spk[l])) for l in LANGS}))
    keys = pt.keys()
    for k in keys:
        arr = np.array([b[k] for b in bs if k in b])
        rows.append(dict(judge=jd, metric=k[0], lang=k[1], est=pt[k], lo=np.quantile(arr, .025), hi=np.quantile(arr, .975)))
    # tests
    d1 = np.array([b[("frr", "ja")] - max(b[("frr", "ko")], b[("frr", "zh")]) for b in bs])
    d2 = np.array([b[("frr", "ja")] - b[("frr", "en")] for b in bs])
    rows.append(dict(judge=jd, metric="V1_frr_ja_minus_max_ko_zh", lang="", est=pt[("frr", "ja")] - max(pt[("frr", "ko")], pt[("frr", "zh")]), lo=np.quantile(d1, .05), hi=np.quantile(d1, .95)))
    rows.append(dict(judge=jd, metric="V2_frr_ja_minus_en", lang="", est=pt[("frr", "ja")] - pt[("frr", "en")], lo=np.quantile(d2, .05), hi=np.quantile(d2, .95)))
R = pd.DataFrame(rows)
R.to_csv(OUT / "results.csv", index=False)
# V3: ordering of en-ja pooled-z gap across judges
g = {jd: R[(R.judge == jd) & (R.metric == "gap") & (R.lang == "ja")].est.iloc[0] for jd in JUDGES}
n = T.groupby(["judge", "lang"]).size().unstack().reindex(JUDGES)
nspk = T.groupby("lang").spk.nunique()


def tab(metric, langs=LANGS, fmt="{:.3f}"):
    L = ["| judge | " + " | ".join(langs) + " |", "|---|" + "---|" * len(langs)]
    for jd in JUDGES:
        c = []
        for l in langs:
            r = R[(R.judge == jd) & (R.metric == metric) & (R.lang == l)]
            c.append("" if r.empty else (fmt + " [" + fmt + ", " + fmt + "]").format(r.est.iloc[0], r.lo.iloc[0], r.hi.iloc[0]))
        L.append(f"| {jd} | " + " | ".join(c) + " |")
    return "\n".join(L)


with open(OUT / "summary.md", "w") as f:
    f.write("# VoxBlink2 split A, exploratory\n\n")
    f.write(f"Clips scored (true pairs, valid face track) per language and judge:\n\n{n.to_string()}\n\nSpeakers per language: {nspk.to_dict()}\n")
    f.write(f"Clips in the shards without a timing row (no face track): {fail.to_dict()}; face rule exclusions: {excl.to_dict()}\n\n")
    f.write("## FRR at the English 10th percentile, est [95% speaker-bootstrap CI]\n\n" + tab("frr") + "\n\n")
    f.write("## Gap en minus language, in SD of all true pairs of the judge (positive = lower than English)\n\n" + tab("gap", ["ja", "ko", "zh"]) + "\n\n")
    f.write("## AUC true vs swapped audio\n\n" + tab("auc") + "\n\n")
    f.write("## Prereg tests (one-sided 95%: the interval's lower end is the bound), est [5%, 95%]\n\n")
    for m, lab in (("V1_frr_ja_minus_max_ko_zh", "V1 FRR(ja) - max(FRR(ko), FRR(zh))"), ("V2_frr_ja_minus_en", "V2 FRR(ja) - FRR(en)")):
        f.write(f"### {lab}\n\n")
        for jd in JUDGES:
            r = R[(R.judge == jd) & (R.metric == m)].iloc[0]
            f.write(f"- {jd}: {r.est:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]\n")
        f.write("\n")
    f.write("### V3 ordering of the ja gap (SD units)\n\n" + ", ".join(f"{k} {v:.3f}" for k, v in g.items()) + "\n")
print(open(OUT / "summary.md").read())
