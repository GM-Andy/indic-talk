"""Analysis for 24_streams (prereg research/backlog/PREREG_STREAMS.md). CPU only.

usage: python 24b_streams_analyse.py <streams*.csv dir or file> <results_hpc dir> <out dir> [B=2000]
Exclusions as the headline: ASD not_talking, face rate < 0.6. Clips must have a valid score in
both the condition and its control (paired). Scores: syncnet_v2 LSE-C, stable_syncnet
median-min distance, synchformer p_corr (class at the +0.2 s zero point; primary) and
synchformer_raw p_true (secondary).
Per judge x condition x language (L != en):
  gap      (mean_en - mean_L) / SD_en, both from the condition itself
  dgap     gap(cond) - gap(control), paired on the same clips (the primary statistic)
  reject   share of L below the 10th percentile of English in that condition
  auc      own audio vs swapped donor audio, within language (information left)
95% CIs: speaker bootstrap within language, clips of a speaker move together, B draws, seed 0.
Holm correction across the primary family (dgap for L = ja, every non-null condition x judge).
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

src, R, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
OUT.mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob(str(src / "streams*.csv"))) if src.is_dir() else [str(src)]
d = pd.concat([pd.read_csv(f, dtype={"uid": str, "audio_uid": str, "speaker_id": str}) for f in files])
d = d.drop_duplicates(["uid", "cond", "audio_uid", "judge", "score"])
sy = d[d.judge == "synchformer"].copy()
d.loc[d.judge == "synchformer", "score"] = d.loc[d.judge == "synchformer", "p_corr"]
sy["judge"] = "synchformer_raw"
d = pd.concat([d, sy])
d = d[pd.to_numeric(d.score, errors="coerce").notna()].copy()
d["score"] = d.score.astype(float)
d = d.drop_duplicates(["uid", "cond", "audio_uid", "judge"], keep="last")
asd = pd.read_csv(R / "asd.csv", dtype={"uid": str})
pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str})
drop = set(asd[asd.label_ai == "not_talking"].uid) | set(pre[pre.face_rate < 0.6].uid)
d = d[~d.uid.isin(drop)]
CONTROL = {c: ("a_pv_null" if c.startswith("a_pitch") else
               "a_world_null" if c.startswith(("a_f0", "a_formant")) else
               "a_null" if c.startswith("a_") else "v_null") for c in d.cond.unique()}
for c in ("a_null", "v_null", "a_pv_null", "a_world_null"):
    CONTROL[c] = "a_null"          # each null is compared with the untouched input (a_null vs itself: dgap 0)
pos = d[d.pair == "pos"].pivot_table(index=["judge", "uid", "lang", "speaker_id"], columns="cond",
                                     values="score").reset_index()
neg = d[d.pair == "swap"].groupby(["judge", "uid", "cond"]).score.mean().unstack()


def auc(p, n):
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    if len(p) == 0 or len(n) == 0:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def stats(lang, xc, xk, xn):
    """numpy version: lang labels, condition scores, control scores, mean swap score per clip."""
    out = {}
    en = lang == "en"
    for x, key in ((xc, "c"), (xk, "k")):
        mu, sd, tau = x[en].mean(), x[en].std(ddof=1), np.quantile(x[en], 0.10)
        for L in LANGS_PRESENT:
            m = lang == L
            out[(key, "gap", L)] = (mu - x[m].mean()) / sd
            out[(key, "rej", L)] = (x[m] < tau).mean()
    for L in LANGS_PRESENT:
        m = lang == L
        out[("c", "auc", L)] = auc(xc[m], xn[m])
    return out


rng = np.random.default_rng(0)
rows = []
for judge, gj in pos.groupby("judge"):
    for c in sorted(gj.columns.intersection(list(CONTROL))):
        ctl = CONTROL[c]
        if ctl not in gj:
            continue
        g = gj[list(dict.fromkeys(["uid", "lang", "speaker_id", c, ctl]))].dropna().reset_index(drop=True)
        if g.lang.nunique() < 2 or (g.lang == "en").sum() < 10:
            continue
        LANGS_PRESENT = sorted(g.lang.unique())
        try:
            xn = neg.loc[judge][c].reindex(g.uid.values).values.astype(float)
        except KeyError:
            xn = np.full(len(g), np.nan)
        lang, xc, xk = g.lang.values, g[c].values.astype(float), g[ctl].values.astype(float)
        pt = stats(lang, xc, xk, xn)
        groups = [[np.asarray(v) for v in h.groupby("speaker_id").indices.values()]
                  for _, h in g.groupby("lang")]
        offs = [h.index.values for _, h in g.groupby("lang")]
        bs = []
        for _ in range(B):
            idx = np.concatenate([np.concatenate([off[gr[i]] for i in rng.integers(0, len(gr), len(gr))])
                                  for gr, off in zip(groups, offs)])
            bs.append(stats(lang[idx], xc[idx], xk[idx], xn[idx]))
        for L in LANGS_PRESENT:
            if L == "en":
                continue
            v = lambda key, s: np.array([b[(key, s, L)] for b in bs], dtype=float)
            dg = v("c", "gap") - v("k", "gap")
            dg0 = pt[("c", "gap", L)] - pt[("k", "gap", L)]
            rows.append(dict(judge=judge, cond=c, control=ctl, lang=L,
                             n_clips=int((lang == L).sum()), n_spk=int(g[g.lang == L].speaker_id.nunique()),
                             gap=pt[("c", "gap", L)], gap_ctl=pt[("k", "gap", L)],
                             dgap=dg0, dgap_lo=np.nanpercentile(dg, 2.5), dgap_hi=np.nanpercentile(dg, 97.5),
                             p_boot=min(1.0, 2 * min((dg <= 0).mean(), (dg >= 0).mean())),
                             reject=pt[("c", "rej", L)], reject_ctl=pt[("k", "rej", L)],
                             auc=pt[("c", "auc", L)], auc_en=pt[("c", "auc", "en")]))
r = pd.DataFrame(rows)
fam = (r.lang == "ja") & ~r.cond.isin(["a_null", "v_null", "a_pv_null", "a_world_null"]) & (r.judge != "synchformer_raw")
p = r.loc[fam, "p_boot"].sort_values()
m = len(p)
holm = pd.Series(np.minimum(1, np.maximum.accumulate([(m - i) * x for i, x in enumerate(p.values)])), index=p.index)
r["p_holm"] = holm
r.to_csv(OUT / "streams_summary.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 250)
print(r[r.lang == "ja"].drop(columns=["control"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
