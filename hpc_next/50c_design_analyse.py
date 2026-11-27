"""DESIGN step 3: ground-truth error rates and the pooled mixed-effects model.

Usage: python 50c_design_analyse.py MANIFEST SCORES_CSV[,more.csv] OUT_DIR [--cov COV.csv] [--B 1000] [--split dev]
SCORES: rows uid, version, audio_shift, judge, score, pred_offset (20_more_judges.py output).
  version r100 = true audio (shift 0 = in sync, shift k = known offset); version swap = other speaker's audio.
Fixed rules (written before any score was looked at, see DESIGN.md section 4):
  cutoff per judge = 10th percentile of ENGLISH true clips at shift 0, pooled over datasets, dev split;
  zero point per judge c = median English pred_offset at shift 0; expected prediction = c - shift;
  false reject = true clip below cutoff; false accept = swap clip at/above cutoff; for r100 at |shift| >= 5 two versions: confidence only (SyncNet confidence ignores a shift inside its search range, so this is expected to be high) and confidence plus predicted offset within 1 frame of the zero point;
  offset hit = |(pred - own shift-0 pred) + shift| <= 1 frame (per clip, so source-video offsets cancel).
Outputs: rates.csv (judge x dataset x lang, speaker-clustered bootstrap 95% CI), roc.csv (AUC true vs swap),
  mixed.csv (language effects per judge, dataset fixed effect, speaker and video random effects, Holm p),
  hetero.csv (per-dataset language effects and Cochran Q across datasets).
"""
import argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("manifest"); ap.add_argument("scores"); ap.add_argument("out")
ap.add_argument("--cov"); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--split", default="dev")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

man = pd.read_csv(a.manifest, dtype=str)
man = man[man.split == a.split] if a.split != "all" else man
sc = pd.concat([pd.read_csv(f, dtype={"uid": str}) for f in a.scores.split(",")])
sc = sc.drop_duplicates(["uid", "version", "audio_shift", "judge"], keep="last")   # later files override earlier ones (reruns)
for c in ("score", "pred_offset", "audio_shift"):
    sc[c] = pd.to_numeric(sc[c], errors="coerce")
d = sc.dropna(subset=["score"]).merge(man, on="uid")
d["video_id"] = d.video_id.fillna(d.uid)
if a.cov:
    d = d.merge(pd.read_csv(a.cov, dtype={"uid": str}), on="uid", how="left")

true0 = d[(d.version == "r100") & (d.audio_shift == 0)]
cut, zp = {}, {}
for j, g in true0[true0.lang == "en"].groupby("judge"):
    cut[j], zp[j] = g.score.quantile(0.10), g.pred_offset.median()
d = d[d.judge.isin(cut)].copy()
d["cut"], d["zp"] = d.judge.map(cut), d.judge.map(zp)
d["role"] = np.select([(d.version == "r100") & (d.audio_shift == 0), (d.version == "swap") & (d.audio_shift == 0),
                       (d.version == "r100") & (d.audio_shift.abs() >= 5)], ["true", "swap", "shifted"], "other")
d["below"] = d.score < d.cut
p0 = true0.set_index(["uid", "judge"]).pred_offset.rename("pred0")
d = d.merge(p0, left_on=["uid", "judge"], right_index=True, how="left")
# offset hit is relative to the clip's own shift-0 prediction, so a per-dataset or per-language zero point cannot bias it
d["hit"] = ((d.pred_offset - d.pred0 + d.audio_shift).abs() <= 1).astype(float)
d.loc[d.pred0.isna() | d.pred_offset.isna(), "hit"] = np.nan


def boot(g, f, B):
    """speaker-clustered bootstrap of f(rows)."""
    sp = g.groupby("speaker_id").indices; keys = list(sp); vals = []
    for _ in range(B):
        idx = np.concatenate([sp[k] for k in rng.choice(keys, len(keys))])
        vals.append(f(g.iloc[idx]))
    return np.nanpercentile(vals, [2.5, 97.5])


rows = []
for (j, ds, lg), g in d.groupby(["judge", "dataset", "lang"]):
    for name, role, f in [("false_reject", "true", lambda x: x.below.mean()),
                          ("false_accept_swap", "swap", lambda x: 1 - x.below.mean()),
                          ("false_accept_shift5_conf", "shifted", lambda x: 1 - x.below.mean()),
                          ("false_accept_shift5_conf_and_offset", "shifted", lambda x: (~x.below & (x.pred_offset - x.zp).abs().le(1)).mean()),
                          ("offset_hit_shift0", "true", lambda x: x.hit.mean()),
                          ("offset_hit_shifted", "shifted", lambda x: x.hit.mean())]:
        x = g[g.role == role]
        if x.speaker_id.nunique() < 5:
            continue
        lo, hi = boot(x, f, a.B)
        rows.append(dict(judge=j, dataset=ds, lang=lg, metric=name, value=f(x), lo=lo, hi=hi,
                         clips=x.uid.nunique(), speakers=x.speaker_id.nunique()))
pd.DataFrame(rows).to_csv(OUT / "rates.csv", index=False)

roc = []
for (j, ds, lg), g in d[d.role.isin(["true", "swap"])].groupby(["judge", "dataset", "lang"]):
    t, s_ = g[g.role == "true"].score, g[g.role == "swap"].score
    if len(t) > 4 and len(s_) > 4:
        roc.append(dict(judge=j, dataset=ds, lang=lg, auc=stats.mannwhitneyu(t, s_).statistic / (len(t) * len(s_)), n_true=len(t), n_swap=len(s_)))
pd.DataFrame(roc).to_csv(OUT / "roc.csv", index=False)

mix, het = [], []
for j, g in true0.groupby("judge"):
    g = g.copy(); g["z"] = (g.score - g.score.mean()) / g.score.std(); g["video_id"] = g.video_id.fillna(g.uid)
    covs = [c for c in (a.cov and pd.read_csv(a.cov, nrows=1).columns or []) if c != "uid" and c in g]
    base = "z ~ C(lang, Treatment('en')) + C(dataset)" + "".join(f" + {c}" for c in covs)
    try:
        m = smf.mixedlm(base, g, groups=g.speaker_id, vc_formula={"video": "0 + C(video_id)"}).fit(reml=True)
        ps = {}
        for k in m.params.index:
            if k.startswith("C(lang"):
                ps[k] = m.pvalues[k]
        order = sorted(ps, key=ps.get); run = 0.0
        for r, k in enumerate(order):                       # Holm within judge
            run = max(run, (len(order) - r) * ps[k])
            mix.append(dict(judge=j, term=k.split("T.")[-1].rstrip("]"), est_sd=m.params[k], lo=m.conf_int().loc[k, 0],
                            hi=m.conf_int().loc[k, 1], p=ps[k], p_holm=min(1, run), speakers=g.speaker_id.nunique(),
                            clips=len(g), covariates=",".join(covs)))
        per = {}                                            # per-dataset language effects, then Cochran Q across datasets
        for ds, gd in g.groupby("dataset"):
            try:
                md = smf.mixedlm("z ~ C(lang, Treatment('en'))", gd, groups=gd.speaker_id).fit(reml=True)
                for k in md.params.index:
                    if k.startswith("C(lang"):
                        per.setdefault(k.split("T.")[-1].rstrip("]"), []).append((ds, md.params[k], md.bse[k]))
            except Exception:                               # noqa: BLE001
                pass
        for lg, v in per.items():
            if len(v) < 2:
                continue
            e, se = np.array([x[1] for x in v]), np.array([x[2] for x in v]); w = 1 / se ** 2
            pooled = (w * e).sum() / w.sum(); Q = (w * (e - pooled) ** 2).sum(); df = len(v) - 1
            het.append(dict(judge=j, lang=lg, datasets=",".join(x[0] for x in v), per_dataset=";".join(f"{x[1]:.2f}" for x in v),
                            Q=Q, df=df, p=stats.chi2.sf(Q, df), I2=max(0, (Q - df) / Q) if Q > 0 else 0))
    except Exception as e:                                  # noqa: BLE001
        mix.append(dict(judge=j, term="ERROR", est_sd=np.nan, lo=np.nan, hi=np.nan, p=np.nan, p_holm=np.nan, speakers=0, clips=0, covariates=str(e)[:80]))
pd.DataFrame(mix).to_csv(OUT / "mixed.csv", index=False)
pd.DataFrame(het).to_csv(OUT / "hetero.csv", index=False)
print("cutoffs", {k: round(v, 3) for k, v in cut.items()})
print(pd.read_csv(OUT / "mixed.csv").round(3).to_string())
