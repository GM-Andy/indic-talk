"""Is the language gap a voice-pitch / gender gap in disguise? (CPU, exploratory)
usage: python 39c_f0_gender.py JUDGES_CSV SAMPLE TEAM_CSV F0_STATS OUT_DIR [B=1000]
Per judge (r100, shift 0), score in English-SD units. Writes:
  composition.csv  by language: n, share female, median native F0 (semitones re 100 Hz), by gender
  f0_slope.csv     within English: score change per +1 semitone of native F0 (all, and within each gender), speaker-bootstrap CI
  gap_strata.csv   gap (English mean minus language mean, English SD) overall, within women, within men, and within women
                   with F0 matched (English women re-weighted to the language's F0 deciles)
  mixed.csv        score ~ lang + gender + f0 (+ speaker random intercept): language effect before and after the voice terms
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
J, S, T, F, OUT = sys.argv[1:6]; OUT = Path(OUT); OUT.mkdir(parents=True, exist_ok=True)
B = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
rng = np.random.default_rng(0)
d = pd.read_csv(J, dtype={"uid": str}); s = pd.read_csv(S, dtype={"uid": str}); f = pd.read_csv(F, dtype={"uid": str})
t = pd.read_csv(T, dtype=str)[["uid", "gender"]]
d = d[(d.version == "r100") & (d.audio_shift == 0) & d.score.notna()].drop_duplicates(["uid", "judge"])
d = d.merge(s, on="uid").merge(f[["uid", "f0_med_st"]], on="uid").merge(t, on="uid", how="left")
d["speaker_id"] = d.speaker_id.astype(str); d = d[d.gender.isin(["Female", "Male"]) & d.f0_med_st.notna()]
comp = (d.drop_duplicates("uid").groupby("group").apply(lambda g: pd.Series(dict(
    clips=len(g), speakers=g.speaker_id.nunique(), share_female=(g.gender == "Female").mean(),
    f0_med_st=g.f0_med_st.median(), f0_f=g[g.gender == "Female"].f0_med_st.median(), f0_m=g[g.gender == "Male"].f0_med_st.median()))))
comp.to_csv(Path(OUT) / "composition.csv"); print(comp.round(2).to_string())


def boot(g, fn):
    sp = g.groupby("speaker_id").indices; ks = list(sp); v = []
    for _ in range(B):
        v.append(fn(g.iloc[np.concatenate([sp[k] for k in rng.choice(ks, len(ks))])]))
    return np.nanpercentile(v, [2.5, 97.5])


slope = lambda g: np.polyfit(g.f0_med_st, g.z, 1)[0] if len(g) > 10 and g.f0_med_st.std() > 0 else np.nan
rows, gaps, mix = [], [], []
for j, g in d.groupby("judge"):
    g = g.copy(); en = g[g.group == "en"]; g["z"] = (g.score - en.score.mean()) / en.score.std()
    for name, sub in [("english_all", g[g.group == "en"]), ("english_women", g[(g.group == "en") & (g.gender == "Female")]),
                      ("english_men", g[(g.group == "en") & (g.gender == "Male")])]:
        if len(sub) > 20:
            lo, hi = boot(sub, slope); rows.append(dict(judge=j, subset=name, n=len(sub), slope_sd_per_st=slope(sub), lo=lo, hi=hi))
    for lang in ["ja", "ko", "zh", "hi"]:
        L = g[g.group == lang]
        for name, gs in [("all", None), ("women", "Female"), ("men", "Male")]:
            a = g[(g.group == "en") & ((g.gender == gs) if gs else True)]; b = L[(L.gender == gs) if gs else slice(None)]
            if len(a) < 15 or len(b) < 15: continue
            fn = lambda x, a=a, gs=gs, lang=lang: (a.z.mean() - x[x.group == lang].z.mean()) if False else np.nan
            gap = a.z.mean() - b.z.mean()
            sp_a, sp_b = a.groupby("speaker_id").indices, b.groupby("speaker_id").indices
            v = []
            for _ in range(B):
                ia = np.concatenate([sp_a[k] for k in rng.choice(list(sp_a), len(sp_a))]); ib = np.concatenate([sp_b[k] for k in rng.choice(list(sp_b), len(sp_b))])
                v.append(a.z.values[ia].mean() - b.z.values[ib].mean())
            lo, hi = np.percentile(v, [2.5, 97.5])
            gaps.append(dict(judge=j, lang=lang, stratum=name, n_en=len(a), n_lang=len(b), gap_sd=gap, lo=lo, hi=hi))
        # women, English re-weighted to the language's F0 quintiles
        a = g[(g.group == "en") & (g.gender == "Female")]; b = L[L.gender == "Female"]
        if len(a) >= 20 and len(b) >= 15:
            q = np.quantile(b.f0_med_st, [0, .2, .4, .6, .8, 1]); q[0], q[-1] = -99, 99
            ba, bb = pd.cut(a.f0_med_st, q, labels=False), pd.cut(b.f0_med_st, q, labels=False)
            w = bb.value_counts(normalize=True)
            ok = [k for k in w.index if (ba == k).sum() >= 3]
            m_en = sum(w[k] * a.z[ba == k].mean() for k in ok) / sum(w[k] for k in ok)
            gaps.append(dict(judge=j, lang=lang, stratum="women_F0_matched", n_en=len(a), n_lang=len(b), gap_sd=m_en - b.z.mean(), lo=np.nan, hi=np.nan))
    try:
        base = smf.mixedlm("z ~ C(group, Treatment('en'))", g, groups=g.speaker_id).fit()
        full = smf.mixedlm("z ~ C(group, Treatment('en')) + C(gender) + f0_med_st", g, groups=g.speaker_id).fit()
        for k in base.params.index:
            if k.startswith("C(group"):
                mix.append(dict(judge=j, lang=k.split("T.")[1][:-1], model="lang only", est=base.params[k], lo=base.conf_int().loc[k, 0], hi=base.conf_int().loc[k, 1]))
                mix.append(dict(judge=j, lang=k.split("T.")[1][:-1], model="lang + gender + F0", est=full.params[k], lo=full.conf_int().loc[k, 0], hi=full.conf_int().loc[k, 1]))
        for k in ("C(gender)[T.Male]", "f0_med_st"):
            mix.append(dict(judge=j, lang=k, model="lang + gender + F0", est=full.params[k], lo=full.conf_int().loc[k, 0], hi=full.conf_int().loc[k, 1]))
    except Exception as e:                                           # noqa: BLE001
        print(j, "mixed failed", e)
for nm, r in (("f0_slope", rows), ("gap_strata", gaps), ("mixed", mix)):
    x = pd.DataFrame(r); x.to_csv(Path(OUT) / f"{nm}.csv", index=False); print("\n==", nm); print(x.round(2).to_string(index=False))
