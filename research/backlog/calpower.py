"""Backlog item B1 (CPU): confidence calibration across languages and bootstrap power analysis.

Prereg: research/backlog/PREREG_CALPOWER.md. Input: hpc_next/results_hpc (577-clip run).
Usage: python calpower.py <results_hpc dir> <out dir> [B=1000]
Exclusions as repro_headline.py: ASD not_talking, face rate < 0.6.
Outputs (out dir):
  calib.csv    offset hit rate (|pred + shift| <= 1) by judge x language x score bin (English bins)
  calib_lr.csv logistic hit ~ z(score) + lang, per judge: language effect at equal confidence,
               speaker bootstrap CI. Positive ja coefficient = at equal confidence Japanese
               offsets are MORE often right, i.e. the judge is under-confident on Japanese.
  power.csv    for n speakers per language: P(95% CI of ja-minus-en rejection excludes 0),
               median CI half-width of the gap (English SD), per judge
  noise.csv    test-retest noise (r1null vs r100 within clip) and the minimum detectable
               paired change in the en-ja gap (80% power, two-sided 5%) at n speakers
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
LANGS = ["en", "ja", "hi", "ko", "zh"]
JUDGES = ["syncnet_v2", "stable_syncnet", "synchformer"]

j = pd.read_csv(R / "judges.csv", dtype={"uid": str})
for c in ("score", "pred_offset", "audio_shift"):
    j[c] = pd.to_numeric(j[c], errors="coerce")
j = j[j.score.notna()]
asd = pd.read_csv(R / "asd.csv", dtype={"uid": str})
pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str})
drop = set(asd[asd.label_ai == "not_talking"].uid) | set(pre[pre.face_rate < 0.6].uid)
meta = pd.read_csv(R / "judge_sample.csv", dtype={"uid": str})
j = j[~j.uid.isin(drop)].merge(meta, on="uid")
j["speaker_id"] = j.speaker_id.astype(str)
# Synchformer predicts +5 frames on our inputs (START_HERE zero-point note); correct the offset.
j["pred_c"] = np.where(j.judge == "synchformer", j.pred_offset - 5, j.pred_offset)
j["hit"] = ((j.pred_c + j.audio_shift).abs() <= 1).astype(float)

# ---------------------------------------------------------------- calibration
base = j[j.version.isin(["r100", "r1null"])].copy()
rows, lr = [], []
for judge, g in base.groupby("judge"):
    en = g[(g.group == "en") & (g.audio_shift == 0)].score
    mu, sd = en.mean(), en.std(ddof=1)
    g = g.assign(z=(g.score - mu) / sd)
    edges = np.quantile(g[g.group == "en"].z, np.linspace(0, 1, 6))
    edges[0], edges[-1] = -np.inf, np.inf
    g["bin"] = pd.cut(g.z, edges, labels=False)
    for (L, b), h in g.groupby(["group", "bin"]):
        rows.append(dict(judge=judge, lang=L, en_quintile=int(b) + 1, n=len(h),
                         z_mean=h.z.mean(), hit=h.hit.mean()))
    if judge == "synchformer":
        continue        # its score is p(uncorrected true class); calibration is not defined
    import statsmodels.formula.api as smf

    def fit(d):
        m = smf.logit("hit ~ z + C(group, Treatment('en')) + C(audio_shift)", d).fit(disp=0)
        return {L: m.params.get(f"C(group, Treatment('en'))[T.{L}]", np.nan) for L in LANGS[1:]}
    pt = fit(g)
    spk = {L: g[g.group == L].speaker_id.unique() for L in LANGS}
    by = dict(tuple(g.groupby("speaker_id")))
    draws = []
    for _ in range(min(B, 300)):
        d = pd.concat([by[s] for L in LANGS for s in rng.choice(spk[L], len(spk[L]))])
        try:
            draws.append(fit(d))
        except Exception:
            pass
    for L in LANGS[1:]:
        v = np.array([d[L] for d in draws])
        lr.append(dict(judge=judge, lang=L, logodds_vs_en=pt[L], lo=np.nanpercentile(v, 2.5),
                       hi=np.nanpercentile(v, 97.5), n_boot=len(v)))
pd.DataFrame(rows).to_csv(OUT / "calib.csv", index=False, float_format="%.4f")
pd.DataFrame(lr).to_csv(OUT / "calib_lr.csv", index=False, float_format="%.4f")

# ---------------------------------------------------------------- power
s0 = j[(j.audio_shift == 0) & (j.version == "r100")]
NS = [20, 40, 73, 120, 200, 400]
prow = []
for judge, g in s0.groupby("judge"):
    sp = {L: [h.score.to_numpy() for _, h in g[g.group == L].groupby("speaker_id")] for L in ("en", "ja")}
    for n in NS:
        rej, gap = [], []
        for _ in range(200):                 # simulated studies
            draw = {L: [sp[L][i] for i in rng.integers(0, len(sp[L]), n)] for L in sp}
            def st(dd):
                en, ja = np.concatenate(dd["en"]), np.concatenate(dd["ja"])
                tau = np.quantile(en, 0.1)
                return (ja < tau).mean() - (en < tau).mean(), (en.mean() - ja.mean()) / en.std(ddof=1)
            r0, g0 = st(draw)
            bs = np.array([st({L: [draw[L][i] for i in rng.integers(0, n, n)] for L in draw})
                           for _ in range(100)])
            lo_r, lo_g, hi_g = np.percentile(bs[:, 0], 2.5), np.percentile(bs[:, 1], 2.5), np.percentile(bs[:, 1], 97.5)
            rej.append(lo_r > 0); gap.append(((hi_g - lo_g) / 2, lo_g > 0))
        gap = np.array(gap, dtype=float)
        prow.append(dict(judge=judge, n_speakers_per_lang=n, power_reject_diff=np.mean(rej),
                         gap_ci_halfwidth=np.median(gap[:, 0]), power_gap_gt0=gap[:, 1].mean()))
pd.DataFrame(prow).to_csv(OUT / "power.csv", index=False, float_format="%.3f")

# ---------------------------------------------------------------- paired noise floor
w = j[j.audio_shift == 0].pivot_table(index=["judge", "uid", "group", "speaker_id"], columns="version",
                                        values="score").reset_index()
nrow = []
for judge, g in w.groupby("judge"):
    en = g[g.group == "en"].r100
    d = (g.r1null - g.r100) / en.std(ddof=1)            # retest change in English SD units
    per = g.assign(d=d).groupby(["group", "speaker_id"]).d.mean().reset_index()
    sd_spk = per.groupby("group").d.std(ddof=1)
    for n in NS:
        se = np.sqrt(sd_spk.get("en", np.nan) ** 2 / n + sd_spk.get("ja", np.nan) ** 2 / n)
        nrow.append(dict(judge=judge, n_speakers_per_lang=n, retest_sd_clip=float(d.std(ddof=1)),
                         retest_icc_like=float(np.corrcoef(g.r100, g.r1null)[0, 1]),
                         mde_paired_gap_change_sd=2.80 * se))
pd.DataFrame(nrow).to_csv(OUT / "noise.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
for f in ("calib_lr", "power", "noise"):
    print(f"== {f}"); print(pd.read_csv(OUT / f"{f}.csv").to_string(index=False))
