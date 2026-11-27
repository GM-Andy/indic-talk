"""usage: python 38b_stable_window_analyse.py DIR_OR_CSV... OUT [B=2000]
Gap (en mean - L mean)/en SD per clip length, speaker-clustered 95% CI; ja rejection at the en 10th percentile."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
a = sys.argv[1:]; B = int(a.pop()) if a[-1].isdigit() else 2000
OUT = Path(a.pop()); OUT.mkdir(parents=True, exist_ok=True)
fs = [f for x in a for f in (glob.glob(f"{x}/*stable_window*.csv") if Path(x).is_dir() else [x])]
d = pd.concat([pd.read_csv(f, dtype={"uid": str, "speaker_id": str, "L": str}) for f in fs]).drop_duplicates(["uid", "L"])
d = d[pd.to_numeric(d.score, errors="coerce").notna()].copy(); d["score"] = d.score.astype(float)
rng = np.random.default_rng(0); rows = []
def gap(g, lang):
    e, j = g[g.lang == "en"].score, g[g.lang == lang].score
    return (e.mean() - j.mean()) / e.std(ddof=1), float((j < e.quantile(0.1)).mean())
for L, g in d.groupby("L"):
    for lang in sorted(set(g.lang) - {"en"}):
        sp = {k: v for k, v in g[g.lang.isin(["en", lang])].groupby("speaker_id")}; ids = list(sp); bs = []
        for _ in range(B):
            k = rng.choice(len(ids), len(ids)); bs.append(gap(pd.concat([sp[ids[i]] for i in k]), lang)[0])
        gp, rj = gap(g, lang)
        rows.append(dict(L=L, lang=lang, n_en=int((g.lang == "en").sum()), n_lang=int((g.lang == lang).sum()), gap=gp,
                         lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5), reject_at_en10=rj))
R = pd.DataFrame(rows); R.to_csv(OUT / "stable_window_summary.csv", index=False, float_format="%.4f"); print(R.to_string(index=False, float_format="%.3f"))
