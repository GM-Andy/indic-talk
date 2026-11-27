"""D4 CPU audit: what a data filter does to each language (PLAN.md, D4).

usage: python 37_filter_audit.py JUDGES_CSV SAMPLE OUT [B=2000]
From the scored clips (r100, audio shift 0; JUDGES_CSV and SAMPLE as in results_hpc) it reports, per
judge and language: the pass rate at fixed absolute cutoffs (SyncNet LSE-C >= 3, the LatentSync filter,
and 4, 5), and at the English 10th percentile; plus the share of speakers who keep at least one clip.
Speaker-clustered 95% CIs (resampling speakers). Synchformer uses p(true class) >= 0.5 and >= 0.1
[estimate: no standard cutoff]. StableSyncNet is shown only at the English percentile (no standard cutoff).
Writes OUT/filter_audit.csv and prints it. Exploratory.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

J, S, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
d = pd.read_csv(J, dtype={"uid": str})
s = pd.read_csv(S, dtype={"uid": str}); s["speaker_id"] = s.speaker_id.astype(str)
d = d[(d.version == "r100") & (d.audio_shift == 0) & d.score.notna()].drop_duplicates(["uid", "judge"])
d = d.merge(s, on="uid")
rng = np.random.default_rng(0)
CUT = {"syncnet_v2": [("LSE-C>=3", 3.0), ("LSE-C>=4", 4.0), ("LSE-C>=5", 5.0)],
       "synchformer": [("p>=0.5", 0.5), ("p>=0.1", 0.1)], "stable_syncnet": []}


def boot(g, passed, B):
    sp = pd.DataFrame({"s": g.speaker_id.values, "p": passed.astype(float)}).groupby("s").p.agg(["sum", "count"])
    ids = np.arange(len(sp)); su, ct = sp["sum"].values, sp["count"].values
    out = np.empty(B)
    for b in range(B):
        k = rng.choice(ids, len(ids)); out[b] = su[k].sum() / ct[k].sum()
    return out


rows = []
for judge, g in d.groupby("judge"):
    en = g[g.group == "en"].score
    cuts = CUT.get(judge, []) + [("en-10th-pct", float(en.quantile(0.1)))]
    for name, thr in cuts:
        for L, h in g.groupby("group"):
            ok = (h.score >= thr).values
            bs = boot(h, ok, B)
            spk = h.assign(ok=ok).groupby("speaker_id").ok.max().mean()
            rows.append(dict(judge=judge, cutoff=name, thr=thr, lang=L, n=len(h), n_spk=h.speaker_id.nunique(),
                             pass_rate=ok.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             speakers_kept=spk))
R = pd.DataFrame(rows)
R.to_csv(OUT / "filter_audit.csv", index=False, float_format="%.4f")
print(R.to_string(index=False, float_format="%.3f"))
