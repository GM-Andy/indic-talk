"""Gate metrics for dmhead.py scores.csv files (ArticSync fix/PREREG_GATE.md).
usage: python gate.py OUT.csv RUN_DIR_OR_CSV [...]   threshold at 1% (and 5%) English same-speaker FAR."""
import sys, os
import numpy as np, pandas as pd

rows = []
for p in sys.argv[2:]:
    f = p if p.endswith(".csv") else os.path.join(p, "scores.csv")
    d = pd.read_csv(f); name = os.path.basename(os.path.dirname(f)) if not p.endswith(".csv") else p
    for far in (0.01, 0.05):
        neg = d[(d.cand == "ss") & (d.lang == "en")].score
        tau = np.quantile(neg if len(neg) else d[d.cand == "ss"].score, 1 - far)
        sync = d[(d.cand == "sync") & (d["shift"] == 0)]
        r = {"run": name, "far": far, "tau": tau, "frr_pooled": (sync.score <= tau).mean()}
        for L in ("en", "ja", "ko", "zh"):
            r[f"frr_{L}"] = (sync[sync.lang == L].score <= tau).mean()
            r[f"far_{L}"] = (d[(d.cand == "ss") & (d.lang == L)].score > tau).mean()
        for L in ("ja", "ko", "zh"):
            r[f"gap_{L}"] = r[f"frr_{L}"] - r["frr_en"]
        r["shift3_accept"] = (d[(d.cand == "sync") & (d["shift"].abs() == 3)].score > tau).mean()
        r["shift5_accept"] = (d[(d.cand == "sync") & (d["shift"].abs() == 5)].score > tau).mean()
        r["self_far"] = (d[d.cand == "self"].score > tau).mean()
        r["off_acc1"] = (sync.offset.abs() <= 1).mean()
        sk = d[(d.lang == "ko")]
        pos, neg = sk[(sk.cand == "sync") & (sk["shift"] == 0)].score.values, sk[sk.cand == "ss"].score.values
        r["auc_ko_ss"] = (pos[:, None] > neg[None]).mean() if len(pos) and len(neg) else np.nan
        rows.append(r)
out = pd.DataFrame(rows).round(4); out.to_csv(sys.argv[1], index=False); print(out.to_string(index=False))
