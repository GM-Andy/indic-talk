"""Stats for the articulation test. Usage: python analyse.py <out_dir>"""
import sys, numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf

OUT = sys.argv[1]
s = pd.read_csv(f"{OUT}/selected.csv")
f = pd.read_csv(f"{OUT}/articulation_features.csv")
d = s.merge(f, on="uid")
d = d[d.face_rate > 0.6].copy()
d["rej"] = d.rejected.astype(int)
d["lang"] = pd.Categorical(d.group, categories=["en", "ja", "ko", "hi", "zh"])
for c in ["ap_range", "ap_std", "ap_speed", "width_std"]:
    d["z_" + c] = (d[c] - d[c].mean()) / d[c].std()
lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))

P("## Clips measured per language (rejected / total)")
P(d.groupby("group").agg(n=("rej", "size"), rejected=("rej", "sum"), speakers=("speaker_id", "nunique")).to_string())
P("\n## Mean articulation per language (talking clips)")
P(d.groupby("group")[["ap_range", "ap_std", "ap_speed", "width_std", "LSE-C"]].mean().round(3).to_string())
P("\n## Articulation, rejected vs kept (all languages)")
P(d.groupby("rej")[["ap_range", "ap_std", "ap_speed", "width_std"]].mean().round(3).to_string())
P("\n## Spearman correlation with LSE-C (all languages)")
for c in ["ap_range", "ap_std", "ap_speed", "width_std"]:
    P(c, round(d[[c, "LSE-C"]].corr("spearman").iloc[0, 1], 3))

# NOTE: the sample over-represents rejected clips by design, so rates here are not population FRR.
# The question is only whether adding articulation shrinks the Japanese coefficient.
P("\n## GEE logistic, rejected ~ language (+ articulation), speaker clusters, ref = English")
for name, form in [("language only", "rej ~ lang"),
                   ("+ aperture range", "rej ~ lang + z_ap_range"),
                   ("+ all articulation", "rej ~ lang + z_ap_range + z_ap_speed + z_width_std")]:
    try:
        m = smf.gee(form, groups="speaker_id", data=d, family=sm.families.Binomial()).fit()
        OR = np.exp(m.params); ci = np.exp(m.conf_int())
        P(f"\n### {name}")
        for k in m.params.index:
            if k == "Intercept":
                continue
            P(f"{k:28s} OR {OR[k]:.2f} ({ci.loc[k,0]:.2f}-{ci.loc[k,1]:.2f}) p={m.pvalues[k]:.3f}")
    except Exception as e:
        P(name, "failed:", e)

P("\n## OLS LSE-C ~ language (+ articulation), cluster-robust SE")
for name, form in [("language only", "Q('LSE-C') ~ lang"), ("+ articulation", "Q('LSE-C') ~ lang + z_ap_range + z_ap_speed + z_width_std")]:
    try:
        m = smf.ols(form, data=d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.speaker_id)[0]})
    except Exception as e:
        P(name, "failed:", e); continue
    P(f"\n### {name}")
    for k in m.params.index:
        if k != "Intercept":
            P(f"{k:28s} b {m.params[k]:+.2f} (p={m.pvalues[k]:.3f})")

P("\n## Rejection share by aperture-range tertile (pooled cut points)")
d["tert"] = pd.qcut(d.ap_range, 3, labels=["low", "mid", "high"])
P(pd.crosstab(d.group, d.tert, values=d.rej, aggfunc="mean").round(2).to_string())
open(f"{OUT}/articulation_results.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
