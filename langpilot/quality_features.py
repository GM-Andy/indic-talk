"""Per-clip recording-quality features for the confirmation's secondary analysis: kbps (VoxBlink2),
median face-box width in source pixels (VoxBlink2 track), source height of the downloaded video (prep).
Usage: quality_features.py SEL_DIR OUT.csv PREP_CSV [PREP_CSV ...]"""
import sys
import numpy as np
import pandas as pd

sel, out, preps = sys.argv[1], sys.argv[2], sys.argv[3:]
u = pd.read_csv(f"{sel}/utts.csv")[["uid", "kbps"]]
tr = np.load(f"{sel}/tracks.npz")
u["face_w"] = [float(np.median(tr[k][:, 2])) if k in tr.files else np.nan for k in u.uid]
p = pd.concat([pd.read_csv(f) for f in preps])
p = p[p.ok == 1].sort_values("src_h").drop_duplicates("uid", keep="last")[["uid", "src_h"]]
u = u.merge(p, on="uid", how="inner").dropna()
u.to_csv(out, index=False)
print(len(u), "clips;", u.describe().round(1).to_string())
