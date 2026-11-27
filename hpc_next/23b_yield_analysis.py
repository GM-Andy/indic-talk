"""Filter-yield audit, step 3: how many TalkVid clips per language each SyncNet filter rejects.

usage: 23b_yield_analysis.py judges_yield.csv yield_sample.csv out.csv [n_boot=2000]
Input: replication/rep_judges.py rows for the yield sample (true audio, judge syncnet_v2,
score = LSE-C). Clips with no face track count as rejected under "track_fail_rejects" and are
dropped under "scored_only"; both are reported. Rules:
  lsec_lt_3      LSE-C < 3 (LatentSync's data filter)
  en_p10         LSE-C below the 10th percentile of this run's English clips (cutoff re-estimated
                 inside every bootstrap draw)
95% CI: speaker-clustered bootstrap, speakers resampled within language.
"""
import sys
import numpy as np, pandas as pd

src, samp, out = sys.argv[1:4]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
s = pd.read_csv(samp, dtype={"speaker_id": str})
j = pd.read_csv(src)
sn = j[(j.judge == "syncnet_v2") & (j.pair == "true")][["uid", "score"]]
nofa = j[(j.judge == "track")][["uid"]].assign(score=np.nan)
d = pd.concat([sn, nofa]).drop_duplicates("uid").merge(s[["uid", "lang", "speaker_id"]], on="uid")
d["track_ok"] = d.score.notna()


def rates(x, cut_en):
    res = {}
    for mode in ("scored_only", "track_fail_rejects"):
        y = x[x.track_ok] if mode == "scored_only" else x
        sc = y.score.fillna(-np.inf)
        res[("lsec_lt_3", mode)] = (sc < 3).mean()
        res[("en_p10", mode)] = (sc < cut_en).mean()
    return res


def all_rates(dd):
    cut = np.nanpercentile(dd[(dd.lang == "en") & dd.track_ok].score, 10)
    return {L: rates(g, cut) for L, g in dd.groupby("lang")}, cut


point, cut = all_rates(d)
groups = {L: {k: v for k, v in g.groupby("speaker_id")} for L, g in d.groupby("lang")}
rng = np.random.default_rng(0)
boot = []
for _ in range(B):
    parts = []
    for L, by in groups.items():
        keys = list(by)
        parts += [by[k] for k in rng.choice(keys, len(keys))]
    boot.append(all_rates(pd.concat(parts))[0])
rows = []
for L, g in d.groupby("lang"):
    for key, v in point[L].items():
        bs = np.array([b[L][key] for b in boot])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        en = np.array([b["en"][key] for b in boot])
        dlo, dhi = np.percentile(bs - en, [2.5, 97.5])
        rows.append(dict(lang=L, rule=key[0], mode=key[1], n_clips=len(g), n_scored=int(g.track_ok.sum()),
                         n_speakers=g.speaker_id.nunique(), reject=v, lo=lo, hi=hi,
                         minus_en=v - point["en"][key], minus_en_lo=dlo, minus_en_hi=dhi,
                         en_p10_cutoff=cut, mean_lsec=g.score.mean()))
r = pd.DataFrame(rows)
r.to_csv(out, index=False, float_format="%.4f")
print(f"English 10th percentile LSE-C: {cut:.3f}")
print(r[r["mode"] == "scored_only"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
