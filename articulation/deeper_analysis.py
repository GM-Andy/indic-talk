"""Robustness checks for the 'slow lips' finding (13 Nov 2026).
Uses only files already in the team package: selected.csv + articulation_features.csv.
Usage: python deeper_analysis.py   (run from the articulation/ folder)
"""
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

s = pd.read_csv("selected.csv")
f = pd.read_csv("articulation_features.csv")
d = s.merge(f, on="uid")
d = d[d.face_rate > 0.6].copy()
d = d.rename(columns={"LSE-C": "lsec"})
d["lang"] = pd.Categorical(d.group, categories=["en", "ja", "ko", "hi", "zh"])
d["rhythm"] = d.ap_speed / d.ap_range          # how many 'opening ranges' per second (a frequency-like number)
for c in ["ap_range", "ap_speed", "width_std", "rhythm", "dover", "face_size_rel", "speech_frac", "fps"]:
    d["z_" + c] = (d[c] - d[c].mean()) / d[c].std()
d["male"] = (d.gender == "Male").astype(int)
grp = pd.factorize(d.speaker_id)[0]
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))


def ols(form, data, groups):
    return smf.ols(form, data=data).fit(cov_type="cluster", cov_kwds={"groups": groups})


def ja(m):
    k = "lang[T.ja]"
    lo, hi = m.conf_int().loc[k]
    return f"Japanese gap {m.params[k]:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}, p={m.pvalues[k]:.3f})"


P(f"n clips = {len(d)}, speakers = {d.speaker_id.nunique()}")
P("\n## 1. Japanese score gap vs English under different controls (OLS, speaker-clustered SE)")
models = {
    "A. language only": "lsec ~ lang",
    "B. + lip speed": "lsec ~ lang + z_ap_speed",
    "C. + lip speed + opening size + width": "lsec ~ lang + z_ap_speed + z_ap_range + z_width_std",
    "D. C + video quality, face size, speech share, fps, gender": "lsec ~ lang + z_ap_speed + z_ap_range + z_width_std + z_dover + z_face_size_rel + z_speech_frac + z_fps + male",
    "E. quality controls only (no lip measures)": "lsec ~ lang + z_dover + z_face_size_rel + z_speech_frac + z_fps + male",
}
fits = {}
for name, form in models.items():
    sub = d.dropna(subset=[c for c in ["dover", "face_size_rel", "speech_frac"] if c in form or "z_" + c in form])
    m = ols(form, sub, pd.factorize(sub.speaker_id)[0])
    fits[name] = m
    extra = ""
    if "z_ap_speed" in m.params:
        extra = f" | lip speed b={m.params['z_ap_speed']:+.2f} per SD (p={m.pvalues['z_ap_speed']:.4f})"
    P(f"{name}: {ja(m)}{extra}  [n={int(m.nobs)}]")

P("\n## 2. Share of the Japanese gap explained by lip speed alone (speaker bootstrap, 2000 reps)")
rng = np.random.default_rng(0)
spk = d.speaker_id.unique()
idx = {k: v.index.values for k, v in d.groupby("speaker_id")}
shares, gaps_a, gaps_b = [], [], []
for _ in range(2000):
    pick = rng.choice(spk, len(spk), replace=True)
    b = d.loc[np.concatenate([idx[k] for k in pick])]
    try:
        a_ = smf.ols("lsec ~ lang", data=b).fit().params["lang[T.ja]"]
        b_ = smf.ols("lsec ~ lang + z_ap_speed", data=b).fit().params["lang[T.ja]"]
    except Exception:
        continue
    gaps_a.append(a_); gaps_b.append(b_)
    if a_ < -0.2:
        shares.append(1 - b_ / a_)
q = lambda x: f"{np.median(x):.2f} (95% {np.percentile(x,2.5):.2f} to {np.percentile(x,97.5):.2f})"
P("gap without lip speed:", q(gaps_a))
P("gap with lip speed:   ", q(gaps_b))
P(f"share explained:       {q(shares)}  (from {len(shares)} reps with a real gap)")

P("\n## 3. Is the lip-speed slope the same in every language? (interaction test)")
m_int = ols("lsec ~ lang * z_ap_speed", d, grp)
for k in m_int.params.index:
    if ":" in k:
        P(f"{k:32s} {m_int.params[k]:+.2f} (p={m_int.pvalues[k]:.3f})")
P("Read: no significant interaction means one shared rule: slower lips, lower score, whatever the language.")

P("\n## 4. Within-language slope of score on lip speed (raw units: LSE-C per 0.1 lip-speed)")
for g, x in d.groupby("group"):
    m = smf.ols("lsec ~ ap_speed", data=x).fit()
    P(f"{g}: {m.params['ap_speed']/10:+.2f}  (n={len(x)}, r={np.corrcoef(x.ap_speed, x.lsec)[0,1]:+.2f})")

P("\n## 5. Kept clips only (not over-sampled for rejection)")
k = d[d.rejected == False]
m = ols("lsec ~ lang", k, pd.factorize(k.speaker_id)[0]); P("language only:", ja(m))
m = ols("lsec ~ lang + z_ap_speed", k, pd.factorize(k.speaker_id)[0]); P("+ lip speed:  ", ja(m))
P("lip speed by language (kept only):", k.groupby("group").ap_speed.mean().round(3).to_dict())

P("\n## 6. Lip 'rhythm' (speed / opening size) by language")
P(d.groupby("group").rhythm.agg(["mean", "median"]).round(2).to_string())
m = ols("lsec ~ lang + z_rhythm + z_ap_range", d, grp)
P("with rhythm + size instead of speed:", ja(m), f"| rhythm b={m.params['z_rhythm']:+.2f} p={m.pvalues['z_rhythm']:.4f}")

P("\n## 7. Japanese share of each lip-speed fifth")
d["q5"] = pd.qcut(d.ap_speed, 5, labels=[1, 2, 3, 4, 5])
t = d.groupby("q5", observed=True).agg(n=("lsec", "size"), mean_score=("lsec", "mean"), ja_share=("group", lambda x: (x == "ja").mean()))
P(t.round(2).to_string())

open("deeper_results.md", "w", encoding="utf-8").write("# Deeper checks on the slow-lips result\n\n" + "\n".join(out))
print("\n".join(out))


# ---- 8. Re-weight to the real population (sample over-picks rejected clips) ----
pop = pd.read_csv("../team_per_clip.csv")
pop = pop[pop.group.isin(["en", "ja", "ko", "hi", "zh"])]
pop = pop[~pop.annotation.isin(["N", "U"])]          # drop known non-talking clips
P("\n## 8. Population-weighted estimates (inverse sampling probability per language x kept/rejected)")
cnt_pop = pop.groupby(["group", "rejected"]).size()
cnt_smp = d.groupby(["group", "rejected"]).size()
w = (cnt_pop / cnt_smp).rename("w")
P("weights:", w.round(2).to_dict())
d = d.join(w, on=["group", "rejected"])
for name, form in [("language only", "lsec ~ lang"), ("+ lip speed", "lsec ~ lang + z_ap_speed"),
                   ("+ lip speed + size + width", "lsec ~ lang + z_ap_speed + z_ap_range + z_width_std")]:
    m = smf.wls(form, data=d, weights=d.w).fit(cov_type="cluster", cov_kwds={"groups": grp})
    P(f"{name}: {ja(m)}")
P("weighted mean lip speed:", {g: round(np.average(x.ap_speed, weights=x.w), 3) for g, x in d.groupby("group")})
P("population mean LSE-C (talking clips):", pop.groupby("group")["LSE-C"].mean().round(2).to_dict())
P("population verified-ish rejection rate:", pop.groupby("group").rejected.mean().round(3).to_dict())

ws, wa, wb = [], [], []
for _ in range(1000):
    pick = rng.choice(spk, len(spk), replace=True)
    b = d.loc[np.concatenate([idx[k] for k in pick])]
    try:
        a_ = smf.wls("lsec ~ lang", data=b, weights=b.w).fit().params["lang[T.ja]"]
        b_ = smf.wls("lsec ~ lang + z_ap_speed", data=b, weights=b.w).fit().params["lang[T.ja]"]
    except Exception:
        continue
    wa.append(a_); wb.append(b_)
    if a_ < -0.2:
        ws.append(1 - b_ / a_)
P("weighted gap without lip speed:", q(wa))
P("weighted gap with lip speed:   ", q(wb))
P(f"weighted share explained:       {q(ws)}  ({len(ws)} reps)")

open("deeper_results.md", "w", encoding="utf-8").write("# Deeper checks on the slow-lips result\n\n" + "\n".join(out))
print("\n".join(out[-12:]))
