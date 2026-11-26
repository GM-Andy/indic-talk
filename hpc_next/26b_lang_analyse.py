"""New-language arm analysis (prereg research/backlog/PREREG_LANGS.md). CPU only.

usage: python 26b_lang_analyse.py judges_lang*.csv(dir or file) lang_sample.csv out_dir [B=2000]
Input: replication/rep_judges.py rows. Scores: syncnet_v2 LSE-C, stable_syncnet confidence,
synchformer and synchformer_full p0_or_next (max of p(0) and p(+0.2 s), the zero-point-robust
score) as primary and score (= p(0)) as secondary (judge name suffix _p0).
Per judge x language L (vs the English clips of this same run):
  reject  share of L true pairs below the 10th percentile of English true pairs
  gap     (mean_en - mean_L) / SD_en
  auc     true vs swapped audio (same-language partner from another video), within language
95% CIs: speaker bootstrap within language, cutoff and SD re-estimated in every draw.
Clips with no face track are reported (n_notrack) and excluded.
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

src, samp, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
OUT.mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob(str(src / "judges_lang*.csv"))) if src.is_dir() else [str(src)]
j = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["uid", "pair", "judge"], keep="last")
s = pd.read_csv(samp, dtype={"speaker_id": str})
notrack = j[j.judge == "track"].merge(s[["uid", "lang"]], on=["uid", "lang"]).groupby("lang").uid.nunique()
sy = j[j.judge.str.startswith("synchformer")].copy()
sy["judge"] = sy.judge + "_p0"
j.loc[j.judge.str.startswith("synchformer"), "score"] = j.loc[j.judge.str.startswith("synchformer"), "p0_or_next"]
j = pd.concat([j, sy])
j = j[j.pair.isin(["true", "swap"]) & pd.to_numeric(j.score, errors="coerce").notna()]
j["score"] = j.score.astype(float)
j = j.merge(s[["uid", "speaker_id"]], on="uid")
rng = np.random.default_rng(0)


def auc(p, n):
    if len(p) == 0 or len(n) == 0:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def stats(t, w, langs):
    en = t[t.lang == "en"].score.values
    tau, mu, sd = np.quantile(en, 0.1), en.mean(), en.std(ddof=1)
    out = {}
    for L in langs:
        x = t[t.lang == L].score.values
        out[("reject", L)] = (x < tau).mean()
        out[("gap", L)] = (mu - x.mean()) / sd
        out[("auc", L)] = auc(x, w[w.lang == L].score.values)
    return out


rows = []
for judge, g in j.groupby("judge"):
    t, w = g[g.pair == "true"].reset_index(drop=True), g[g.pair == "swap"].reset_index(drop=True)
    if (t.lang == "en").sum() < 10:
        continue
    langs = sorted(t.lang.unique())
    pt = stats(t, w, langs)
    spk_t = {L: dict(tuple(h.groupby("speaker_id"))) for L, h in t.groupby("lang")}
    spk_w = {L: dict(tuple(h.groupby("speaker_id"))) for L, h in w.groupby("lang")}
    dr = []
    for _ in range(B):
        pt_, pw_ = [], []
        for L, sp in spk_t.items():
            for k in rng.choice(list(sp), len(sp)):
                pt_.append(sp[k])
                if k in spk_w.get(L, {}):
                    pw_.append(spk_w[L][k])
        dr.append(stats(pd.concat(pt_), pd.concat(pw_) if pw_ else w.iloc[:0], langs))
    for L in langs:
        q = lambda m: np.nanpercentile([d[(m, L)] for d in dr], [2.5, 97.5])
        (rl, rh), (gl, gh), (al, ah) = q("reject"), q("gap"), q("auc")
        rows.append(dict(judge=judge, lang=L, n_clips=int((t.lang == L).sum()), n_spk=len(spk_t[L]),
                         n_notrack=int(notrack.get(L, 0)), reject=pt[("reject", L)], reject_lo=rl,
                         reject_hi=rh, gap_sd=pt[("gap", L)], gap_lo=gl, gap_hi=gh,
                         auc=pt[("auc", L)], auc_lo=al, auc_hi=ah))
r = pd.DataFrame(rows)
r.to_csv(OUT / "lang_summary.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 220)
print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
