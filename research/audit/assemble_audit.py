"""Combine exp 3 shard outputs into one table, keeping only rows from the fixed code.

Rules (7 Dec 2026): the first HPC run (audit_hpc_*) read TalkVid at its native frame rate and gave
Wav2Lip's expert the loose 224 crop. So: audit_hpc_* keep VoxBlink2 rows except wav2lip_expert;
audit_mthpc_* keep all but wav2lip_expert; audit_tv_*, audit_w2l_* (wav2lip only) and the Kaggle
audit_mt_* files (fixed code) are kept whole.
Usage: python assemble_audit.py OUT.csv SHARD.csv [SHARD.csv ...]
"""
import sys
from pathlib import Path

import pandas as pd

parts = []
for f in sys.argv[2:]:
    n = Path(f).name
    d = pd.read_csv(f, dtype={"uid": str, "error": str, "partner": str})
    if n.startswith("audit_hpc_"):
        d = d[(d.dataset == "VoxBlink2-A") & (d.judge != "wav2lip_expert")]
    elif n.startswith("audit_mthpc_"):
        d = d[d.judge != "wav2lip_expert"]
    elif n.startswith("audit_w2l_"):
        d = d[d.judge.isin(["wav2lip_expert", "timing", "track", "error"])]
    parts.append(d.assign(src=n))
d = pd.concat(parts, ignore_index=True)
d = d.drop_duplicates(["uid", "cond", "shift", "judge"], keep="last")
d.to_csv(sys.argv[1], index=False)
print(d[d.cond != "meta"].groupby(["dataset", "judge"]).uid.nunique().unstack(0).to_string())
