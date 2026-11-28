"""Section 6 of PLAN.md: does reducing the language gap also improve overall filtering?
Pairs (base -> language-targeted fix) scored on the same clips:
  F1 SyncNet LSE-C            -> SyncNet cohort z (same embeddings, score against own cohort)    TalkVid 604
  F2 PJ English-only (3 seeds) -> PJ en+ja                                                        TalkVid 604
  F3 SyncNet fine-tune en (3 seeds) -> fine-tune en+ja (3 seeds), same steps                     TalkVid 604
  F4 AV-HuBERT base trained on English -> trained on Japanese                                     TalkVid, MultiTalk, VB2
One threshold per dataset at 1% FAR on all-language swaps (what a pipeline does). Metrics: English FRR,
non-English FRR (macro over languages), ja-en gap, overall FRR (speaker-weighted, all languages), swap AUC.
Paired speaker bootstrap, thresholds re-estimated per resample, seeds averaged inside each resample.
Also: across all judges, rank correlation between language gap and English FRR.
Run: python research/benchmark/bench_hyp.py -> out/hyp_pairs.csv, out/hyp_crossjudge.csv
"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import *  # noqa

OUT = os.path.join(os.path.dirname(__file__), "out"); os.makedirs(OUT, exist_ok=True)
B = int(os.environ.get("B", 1000))
FAR = 0.01
METRICS = ["frr_en", "frr_nonen", "gap_ja", "gap_macro", "frr_all", "auc"]


def ft_runs():
    fs = sorted(set(glob.glob(os.path.join(R, "*/out/bk-course-eval-mt/eval_*run*.csv"))), key=os.path.basename)
    seen, out = set(), []
    for f in fs:
        b = os.path.basename(f)
        if b in seen:
            continue
        seen.add(b)
        g = pd.read_csv(f)
        g = g[g.cond.isin(["true", "swap"])]
        name = b.replace("eval_", "").replace(".csv", "")
        out.append(pd.DataFrame({"uid": g.uid, "judge": "ft_" + name, "kind": np.where(g.cond == "true", "pos", "swap"),
                                 "score": g.score}))
    d = pd.concat(out).join(tv604_meta(), on="uid").dropna(subset=["spk"])
    d["dataset"] = "talkvid"
    return d


class Arr:
    """one judge variant on one dataset as arrays indexed by speaker"""
    def __init__(self, g, spk_ix):
        p, n = g[g.kind == "pos"], g[g.kind == "swap"]
        self.ps, self.pl, self.psp = p.score.to_numpy(float), p.lang.to_numpy(), p.spk.map(spk_ix).to_numpy()
        o = np.argsort(n.score.to_numpy(float))
        self.ns, self.nsp = n.score.to_numpy(float)[o], n.spk.map(spk_ix).to_numpy()[o]

    def metrics(self, w):                      # w: speaker multiplicity vector
        wn = w[self.nsp]
        cw = np.cumsum(wn); t = self.ns[min(np.searchsorted(cw, (1 - FAR) * cw[-1]), len(self.ns) - 1)]
        rej = (self.ps < t).astype(float); wp = w[self.psp]
        S = len(w)
        num = np.bincount(self.psp, weights=rej, minlength=S); den = np.bincount(self.psp, minlength=S)
        frr_spk = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        lang_spk = {}
        for L in np.unique(self.pl):
            ss = np.unique(self.psp[self.pl == L])
            ww = w[ss]
            lang_spk[L] = (np.nansum(frr_spk[ss] * ww) / ww.sum()) if ww.sum() > 0 else np.nan
        allspk = np.unique(self.psp); ww = w[allspk]
        r = {"frr_all": np.nansum(frr_spk[allspk] * ww) / ww.sum(), "frr_en": lang_spk.get("en", np.nan)}
        non = [lang_spk[L] for L in lang_spk if L != "en"]
        r["frr_nonen"] = np.nanmean(non)
        r["gap_ja"] = lang_spk.get("ja", np.nan) - r["frr_en"]
        r["gap_macro"] = r["frr_nonen"] - r["frr_en"]
        # weighted AUC approximated with repeated clips
        rp = np.repeat(self.ps, wp.astype(int)); rn = np.repeat(self.ns, wn.astype(int))
        r["auc"] = auc(rp, rn) if len(rp) and len(rn) else np.nan
        return r


def compare(d, base, fix, label, dataset):
    d = d[d.judge.isin(base + fix)]
    common = set.intersection(*[set(d[d.judge == j].uid) for j in base + fix])
    d = d[d.uid.isin(common)]
    spks = np.unique(d.spk); ix = {s: i for i, s in enumerate(spks)}
    A = {j: Arr(d[d.judge == j], ix) for j in base + fix}

    def side(js, w):
        ms = [A[j].metrics(w) for j in js]
        return {m: np.mean([x[m] for x in ms]) for m in METRICS}

    w1 = np.ones(len(spks))
    b0, f0 = side(base, w1), side(fix, w1)
    rng = np.random.default_rng(0)
    diffs = {m: [] for m in METRICS}
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(spks), len(spks)), minlength=len(spks)).astype(float)
        b, f = side(base, w), side(fix, w)
        for m in METRICS:
            diffs[m].append(f[m] - b[m])
    rows = []
    for m in METRICS:
        lo, hi = np.nanpercentile(diffs[m], [2.5, 97.5])
        rows.append(dict(pair=label, dataset=dataset, metric=m, base=b0[m], fix=f0[m], diff=f0[m] - b0[m], lo=lo, hi=hi,
                         n_clips=len(common), n_spk=len(spks)))
    return rows


tv = load_tv604(conds=["v_null"])
pj = load_pj()
ft = ft_runs()
de = load_design()
de = de[de.kind.isin(["pos", "swap"])]
rows = []
rows += compare(pd.concat([tv, pj]), ["syncnet_v2"], ["syncnet_cohort"], "F1 SyncNet LSE-C -> cohort z", "talkvid")
rows += compare(pj, ["pj_s0", "pj_s1", "pj_s2"], ["pj_enja"], "F2 PJ en -> PJ en+ja", "talkvid")
en_runs = sorted(j for j in ft.judge.unique() if j.endswith("_mt_en"))
ja_runs = sorted(j for j in ft.judge.unique() if j.endswith("_mt_enja"))
if en_runs and ja_runs:
    rows += compare(ft, en_runs, ja_runs, "F3 SyncNet fine-tune en -> en+ja", "talkvid")
    if "ft_pretrained_run" in set(ft.judge):
        rows += compare(ft, ["ft_pretrained_run"], en_runs, "F3b pretrained -> fine-tune en (control)", "talkvid")
for ds, g in [("talkvid", tv)] + list(de[de.dataset != "talkvid"].groupby("dataset")):
    rows += compare(g, ["avh_base_en"], ["avh_base_ja"], "F4 AV-HuBERT en -> ja", ds)
P = pd.DataFrame(rows)
P.round(4).to_csv(os.path.join(OUT, "hyp_pairs.csv"), index=False)
print(P.assign(ci=P.lo.round(3).astype(str) + ".." + P.hi.round(3).astype(str))[
    ["pair", "dataset", "metric", "base", "fix", "diff", "ci"]].round(3).to_string())

# cross-judge: is a smaller language gap associated with a lower English FRR?
cj = []
alls = pd.concat([tv, pj[pj.judge.isin(["pj_s0", "syncnet_cohort", "pj_enja"])], de[de.dataset != "talkvid"]])
for ds, g in alls.groupby("dataset"):
    spks = np.unique(g.spk); ix = {s: i for i, s in enumerate(spks)}
    for j, gj in g.groupby("judge"):
        if (gj.kind == "swap").sum() < 50 or j == "wav2lip_expert":
            continue
        m = Arr(gj, ix).metrics(np.ones(len(spks)))
        cj.append(dict(dataset=ds, judge=j, **m))
CJ = pd.DataFrame(cj)
CJ.round(4).to_csv(os.path.join(OUT, "hyp_crossjudge.csv"), index=False)
for ds, g in CJ.groupby("dataset"):
    print(ds, "n judges", len(g), "spearman(gap_macro, frr_en) =", round(g.gap_macro.corr(g.frr_en, method="spearman"), 2),
          " spearman(gap_ja, frr_en) =", round(g.gap_ja.corr(g.frr_en, method="spearman"), 2),
          " spearman(gap_macro, auc) =", round(g.gap_macro.corr(g.auc, method="spearman"), 2))
