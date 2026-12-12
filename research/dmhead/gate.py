"""Gate metrics for dmhead.py scores.csv files (ArticSync fix/PREREG_GATE.md).
usage: python gate.py [--lipev LIPEV.csv] OUT.csv RUN_DIR_OR_CSV [...]
Threshold at 1% (and 5%) English same-speaker FAR.
--lipev: also report the lip-motion-normalised readout. Every candidate of a clip shares the clip's video, so each
clip's scores are shifted by the same lip term b1*log(lip_sd) + b2*log(lip_vel), with b fit by least squares on the
English in-sync (shift 0) scores of that run only. Both readouts then use only clips with lip covariates
(status ok, face in at least 70% of frames), so raw and corrected rows cover the same clips."""
import sys, os
import numpy as np, pandas as pd

args = sys.argv[1:]
lipev = None
if args and args[0] == "--lipev":
    ev = pd.read_csv(args[1]); args = args[2:]
    ev = ev[(ev.status == "ok") & (ev.face_missing <= 0.3)]
    lipev = ev.set_index("uid")[["lip_sd", "lip_vel"]].apply(np.log)


def lip_correct(d):
    d = d[d.uid.isin(lipev.index)].copy()
    X = lipev.loc[d.uid].to_numpy()
    en = ((d.cand == "sync") & (d["shift"] == 0) & (d.lang == "en")).to_numpy()
    b = np.linalg.lstsq(np.c_[np.ones(en.sum()), X[en]], d.score.to_numpy()[en], rcond=None)[0][1:]
    c = d.copy(); c["score"] = d.score.to_numpy() - X @ b
    return d, c, b


rows = []
for p in args[1:]:
    f = p if p.endswith(".csv") else os.path.join(p, "scores.csv")
    d0 = pd.read_csv(f); name = os.path.basename(os.path.dirname(f)) if not p.endswith(".csv") else p
    if lipev is None:
        variants = [("raw", d0)]
    else:
        raw, cor, b = lip_correct(d0)
        variants = [("raw", raw), ("lip", cor)]
    for readout, d in variants:
      for far in (0.01, 0.05):
          neg = d[(d.cand == "ss") & (d.lang == "en")].score
          tau = np.quantile(neg if len(neg) else d[d.cand == "ss"].score, 1 - far)
          sync = d[(d.cand == "sync") & (d["shift"] == 0)]
          r = {"run": name, "readout": readout, "far": far, "tau": tau, "frr_pooled": (sync.score <= tau).mean()}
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
out = pd.DataFrame(rows).round(4); out.to_csv(args[0], index=False); print(out.to_string(index=False))
