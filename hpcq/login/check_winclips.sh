#!/bin/bash
# Login node, read-only: the WinClips arms import, and how many Split-A clips pass in_win_clips so far
# (window banks still being extracted give a partial count).
W=/scratch/$USER/indicsync_v2
cd "$HPCQ_CODE" && "$W/envs/indicsync2/bin/python" - "$W" <<'PY' 2>&1 | grep -v -i warn
import sys, collections
from pathlib import Path
sys.path[:0] = ["scripts", "."]
import pandas as pd
import train as T
for a in ("BiEncoder-1D-WinClips", "BiEncoder-1D-SFEnc-LRS3-WinClips", "BiEncoder-1D-SFEnc-AS-WinClips"):
    print(a, T.ARMS[a].get("feats", "native"), T.ARMS[a]["clips"])
a3 = Path(sys.argv[1]) / "articsync_v3"
df = pd.read_csv(a3 / "manifests/train_split_a.csv", dtype=str)
c = collections.Counter()
for r in df.itertuples():
    c[(r.cache_dir, T.in_win_clips(a3, r.cache_dir, r.uid))] += 1
for k in sorted(c): print(k, c[k])
PY
