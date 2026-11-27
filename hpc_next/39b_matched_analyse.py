"""E2: how much of each language's gap do lip motion and voice statistics explain? (CPU, PLAN decisive tests)

usage: python 39b_matched_analyse.py JUDGES_CSV SAMPLE F0_STATS OUT [B=1000]
Per judge (r100, shift 0) fit score ~ covariates on ENGLISH clips only, predict each other language's clips, and report
share explained = (mean predicted shortfall) / (mean actual shortfall), for covariate sets: lip (lip_speed_mp, coupling_mp),
voice (f0_med_st, f0_sd_st, syl_rate), all. Speaker-clustered 95% CIs. A share near 0 means the covariates do not
account for the language's lower scores; near 1, they do. Exploratory; covariates are measured, not edited.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
J, S, F, OUT = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]); OUT.mkdir(parents=True, exist_ok=True)
B = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
d = pd.read_csv(J, dtype={"uid": str}); s = pd.read_csv(S, dtype={"uid": str}); f = pd.read_csv(F, dtype={"uid": str})
s["speaker_id"] = s.speaker_id.astype(str)
d = d[(d.version == "r100") & (d.audio_shift == 0) & d.score.notna()].drop_duplicates(["uid", "judge"])
d["lip_speed_mp"] = np.log(d.lip_speed_mp.clip(lower=1e-3))
d = d.merge(s, on="uid").merge(f, on="uid")
SETS = {"lip": ["lip_speed_mp", "coupling_mp"], "voice": ["f0_med_st", "f0_sd_st", "syl_rate"],
        "all": ["lip_speed_mp", "coupling_mp", "f0_med_st", "f0_sd_st", "syl_rate"]}
rng = np.random.default_rng(0)


def share(g, judge, cols, lang):
    e, o = g[g.group == "en"].dropna(subset=cols), g[g.group == lang].dropna(subset=cols)
    if len(e) < 30 or len(o) < 10:
        return np.nan
    X = np.c_[np.ones(len(e)), (e[cols] - e[cols].mean()) / e[cols].std(ddof=0)]
    beta = np.linalg.lstsq(X, e.score.values, rcond=None)[0]
    Xo = np.c_[np.ones(len(o)), (o[cols] - e[cols].mean()) / e[cols].std(ddof=0)]
    pred_short = e.score.mean() - (Xo @ beta).mean()
    act_short = e.score.mean() - o.score.mean()
    return pred_short / act_short if abs(act_short) > 1e-6 else np.nan


rows = []
for judge, g in d.groupby("judge"):
    for lang in sorted(set(g.group) - {"en"}):
        sub = g[g.group.isin(["en", lang])]
        sp = {k: v for k, v in sub.groupby("speaker_id")}; ids = list(sp)
        for name, cols in SETS.items():
            est = share(g, judge, cols, lang); bs = []
            for _ in range(B):
                k = rng.choice(len(ids), len(ids)); bs.append(share(pd.concat([sp[ids[i]] for i in k]), judge, cols, lang))
            rows.append(dict(judge=judge, lang=lang, covariates=name, share_explained=est,
                             lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                             actual_shortfall=g[g.group == "en"].score.mean() - g[g.group == lang].score.mean()))
R = pd.DataFrame(rows); R.to_csv(OUT / "matched_share_explained.csv", index=False, float_format="%.3f"); print(R.to_string(index=False, float_format="%.2f"))
