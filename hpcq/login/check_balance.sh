#!/bin/bash
# Login node, read-only: offset-class frequencies of the window sampler (sample_batch_win) on the real window banks.
W=/scratch/$USER/indicsync_v2
cd "$HPCQ_CODE" && OMP_NUM_THREADS=4 "$W/envs/indicsync2/bin/python" - "$W" <<'PY' 2>&1 | grep -v -i warn
import sys, collections
from pathlib import Path
import numpy as np
sys.path[:0] = ["scripts", "."]
import train_sfhead as TS
pools = TS.load_pools_win(Path(sys.argv[1]), "sf_lrs3")
rng = np.random.default_rng(0); c = collections.Counter()
for _ in range(300):
    _, _, y = TS.sample_batch_win(pools["train"], ("en", "ja", "hi"), rng, 64, "cpu")
    c.update((y - TS.MAX_LAG).tolist())
n = sum(c.values())
print("share of offset 0:", round(c[0] / n, 4), " target 1/31 =", round(1 / 31, 4))
print("min / max share over the 31 classes:", round(min(c[k] for k in range(-15, 16)) / n, 4), round(max(c.values()) / n, 4))
PY
