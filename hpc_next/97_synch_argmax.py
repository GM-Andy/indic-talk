"""Synchformer accept rules on held-out sets: argmax offset == 0, argmax within one class (0.2 s), and p(offset=0) at the 1% English wrong-speaker threshold.

Reads $WORK/articsync_v3/baseline_csv/synchformer_{as,lrs3}_{ds}_s*.csv (pred_offset in frames, 5 frames per class).
Writes synch_accept_rules.csv: judge, ds, cond, rule, real rejected (macro over languages and pooled), per-language rejected,
wrong-speaker accepted, 5-frame shift accepted.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("WORK", "work"))
B = WORK / "articsync_v3/baseline_csv"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rows = []
for judge in ("as", "lrs3"):
    for ds in ("vb2_b1", "zeroshot_6lang"):
        fs = sorted(B.glob(f"synchformer_{judge}_{ds}_s*.csv"))
        if not fs:
            print("missing", judge, ds); continue
        d = pd.concat([pd.read_csv(f, dtype={"uid": str, "pair": str, "cond": str, "lang": str}) for f in fs], ignore_index=True)
        d = d.drop_duplicates(["uid", "cond", "pair", "audio_uid"])
        for cond, g in d.groupby("cond"):
            pos = g[g.pair == "pos"]; sw = g[g.pair == "swap"]; sh5 = g[g.pair.isin(["shift_5", "shift_-5"])]
            en_sw = sw[sw.lang == "en"].p_zero.to_numpy() if (sw.lang == "en").any() else sw.p_zero.to_numpy()
            thr = np.quantile(en_sw, 0.99) if len(en_sw) else np.nan
            rules = {
                "argmax==0": lambda x: x.pred_offset.abs() < 0.5,
                "argmax within 1 class": lambda x: x.pred_offset.abs() <= 5.5,
                "p0 at 1% English swap": lambda x: x.p_zero > thr,
            }
            for rn, acc in rules.items():
                rej = ~acc(pos)
                per_lang = pos.assign(rej=rej).groupby("lang").rej.mean() * 100
                sw_acc = sw.assign(a=acc(sw)).groupby("uid").a.mean().mean() * 100
                r = dict(judge=f"synchformer_{judge}", ds=ds, cond=cond, rule=rn, n_real=len(pos),
                         real_rejected_macro=per_lang.mean(), real_rejected_pooled=rej.mean() * 100,
                         wrong_speaker_accepted=sw_acc, shift5_accepted=acc(sh5).mean() * 100 if len(sh5) else np.nan)
                r.update({f"rej_{k}": v for k, v in per_lang.items()})
                rows.append(r)
        if ds == "vb2_b1":
            p = d[(d.pair == "pos") & (d.cond == "v_null")]
            print(judge, "real-pair argmax offsets (frames), share by lang:")
            print((p.groupby("lang").pred_offset.value_counts(normalize=True).unstack(fill_value=0) * 100).round(1).to_string())
out = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT / "synch_accept_rules.csv", index=False)
print(out[out.cond == "v_null"][["judge", "ds", "rule", "real_rejected_macro", "real_rejected_pooled", "wrong_speaker_accepted", "shift5_accepted"]].round(1).to_string(index=False))
