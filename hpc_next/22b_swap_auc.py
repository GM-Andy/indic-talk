"""Per-language AUC of each judge for true audio vs swapped audio, from 22_swap_negatives.

usage: 22b_swap_auc.py swap_negatives.csv judge_sample.csv out.csv [n_boot]
AUC = P(score of a clip with its own audio > score of a clip with donor audio), ties count
half, pooled over clips within a language. 95% CI: speaker-clustered bootstrap (speakers
resampled within language; all rows of a speaker's clips move together). Also reports the
within-clip win rate (share of a clip's negatives that score below its own audio).
Higher score = more in sync for all three judges (LSE-C, median-min distance, p_true).
"""
import sys
import numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[3]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
d = pd.read_csv(src)
d = d[d.score.notna()]


def auc(p, n):
    if len(p) == 0 or len(n) == 0:
        return np.nan
    allv = np.concatenate([p, n])
    ranks = pd.Series(allv).rank().values
    return (ranks[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def stats(g, neg):
    pos = g[g.pair == "pos"].set_index("uid").score
    ng = g[g.pair.isin(neg)]
    a = auc(pos.values, ng.score.values)
    ok = ng.uid.isin(pos.index)
    win = (ng.score[ok].values < pos.loc[ng.uid[ok]].values).mean() if ok.any() else np.nan
    return a, win


rng = np.random.default_rng(0)
rows = []
for (judge, lang), g in d.groupby(["judge", "lang"]):
    spk = g.speaker_id.astype(str)
    by = {k: v for k, v in g.groupby(spk)}
    keys = np.array(list(by))
    for name, neg in (("same", ["same"]), ("cross", ["cross"]), ("all", ["same", "cross"])):
        a, win = stats(g, neg)
        bs = []
        for _ in range(B):
            gb = pd.concat([by[k].assign(uid=by[k].uid + f"#{i}") for i, k in
                            enumerate(rng.choice(keys, len(keys)))])
            bs.append(stats(gb, neg))
        bs = np.array(bs, dtype=float)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        rows.append(dict(judge=judge, lang=lang, negatives=name,
                         n_clips=int((g.pair == "pos").sum()), n_neg=int(g.pair.isin(neg).sum()),
                         n_speakers=len(keys), auc=a, auc_lo=lo[0], auc_hi=hi[0],
                         win_rate=win, win_lo=lo[1], win_hi=hi[1]))
r = pd.DataFrame(rows)
r.to_csv(out, index=False, float_format="%.4f")
print(r[r.negatives != "all"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
