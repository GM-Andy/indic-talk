"""Minimum detectable language gap (English-SD units, 80% power, two-sided 5%) per design cell.
Between-speaker contrast: SE = sqrt(DEFF * (1/n_a + 1/n_b) / m), DEFF = 1 + (m-1) rho (clips per speaker m,
speaker ICC rho = 0.53 to 0.69 from the 577-clip run, 0.6 used). Pooling k datasets divides the SE by sqrt(k) if
the effect is shared. Same-speaker (bilingual) contrast: SE = sqrt(2 (1 - rho) / n_speakers).
Usage: python design_power.py MANIFEST [split]"""
import sys, numpy as np, pandas as pd
RHO, Z = 0.6, 2.8
m = pd.read_csv(sys.argv[1], dtype=str); sp = sys.argv[2] if len(sys.argv) > 2 else "dev"
if sp != "all": m = m[m.split == sp]
c = m.groupby(["dataset", "lang"]).agg(n=("speaker_id", "nunique"), clips=("uid", "size"))
mm = lambda r: r.clips / r.n
rows = []
for ds in c.index.get_level_values(0).unique():
    en = c.loc[(ds, "en")]
    for lg in ["ja", "ko", "zh", "hi"]:
        if (ds, lg) not in c.index: continue
        x = c.loc[(ds, lg)]; k = (mm(x) + mm(en)) / 2
        se = np.sqrt((1 + (k - 1) * RHO) * (1 / x.n + 1 / en.n) / k)
        rows.append(dict(dataset=ds, lang=lg, speakers=f"{x.n}/{en.n}", mde=Z * se))
t = pd.DataFrame(rows)
pool = t.groupby("lang").apply(lambda g: Z / np.sqrt(sum(1 / (x / Z) ** 2 for x in g.mde)), include_groups=False).rename("mde_pooled")
print(f"split={sp}"); print(t.pivot(index="dataset", columns="lang", values="mde").round(2).to_string())
print("pooled over datasets:", pool.round(2).to_dict())
for n in (50, 100, 200): print(f"bilingual same-speaker, {n} speakers: MDE {Z*np.sqrt(2*(1-RHO)/n):.2f}")
