"""Generator-ranking experiment: score every clip of the scoring table with ArticSync (BiEncoder-1D).

usage: python score_articsync.py --work WORK --table score_table.csv --out OUT.csv [--arms BiEncoder-1D] [--shard i/k]
          [--extract_only]
Features: MultiVSR/VTP lip features and MMS speech features (scripts/extract_features.extract_eval_set, condition
v_null, as for Split-B1). Scores: sync_logodds of each seed checkpoint ($WORK/articsync_v3/checkpoints/<arm>_s<k>.pt)
for the clip's own audio track (cond shift, 0) and for the os partner's audio (same arm and language, another
speaker; the same partner rule as research/audit/audit_judges.py). Output columns follow audit_judges.py.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--table", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--arms", default="BiEncoder-1D"); ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--extract_only", action="store_true")
ap.add_argument("--feat_dir", default="")
A = ap.parse_args()
W = Path(A.work)
FD = Path(A.feat_dir) if A.feat_dir else W / "genrank" / "articsync_feats"
dev = "cuda" if torch.cuda.is_available() else "cpu"

T = pd.read_csv(A.table, dtype=str).sort_values(["dataset", "lang", "uid"]).reset_index(drop=True)
OS = {}
for _, g in T.groupby(["dataset", "lang"]):
    rows = g.to_dict("records")
    for i, r in enumerate(rows):
        for j in range(1, len(rows)):
            q = rows[(i + j) % len(rows)]
            if q["cluster"] != r["cluster"]:
                OS[r["uid"]] = q["uid"]; break
df = pd.DataFrame(dict(uid=T.uid, mp4_path=T.path, speaker_id=T.cluster, lang=T.lang, dataset=T.dataset,
                       donors=T.uid.map(OS).fillna("")))

from articsync.features import MMSWrapper, MVSRWrapper          # noqa: E402
from extract_features import extract_eval_set                    # noqa: E402
si, sk = (int(x) for x in A.shard.split("/"))
mv, mm = MVSRWrapper(W / "software", dev), MMSWrapper(dev)
extract_eval_set("genrank", df, ("v_null",), FD, mv, mm, W, None, 150, (si, sk), face_crop_wide=False)
del mv, mm
if dev == "cuda":
    torch.cuda.empty_cache()
if A.extract_only:
    sys.exit(0)

from evaluate import eval_articsync_feature_dir, load_ckpt_model  # noqa: E402
rows = []
for arm in A.arms.split(","):
    pos, swp, off = [], [], []
    for s in A.seeds.split(","):
        m, cfg = load_ckpt_model(W / "articsync_v3/checkpoints" / f"{arm}_s{s}.pt", dev, str(W / "software"))
        d = eval_articsync_feature_dir(m, cfg, df, FD, ("v_null",), dev)["v_null"]
        sub = d["sub_df"].reset_index(drop=True)
        pos.append(d["pos"]); swp.append(d["swp"][:, 0]); off.append(d["pos_off"])
        del m
    sc, so, po = np.nanmean(pos, 0), np.nanmean(swp, 0), np.nanmedian(off, 0)
    for i, r in enumerate(sub.itertuples()):
        base = dict(uid=r.uid, dataset=r.dataset, lang=r.lang, judge=f"articsync_{arm}", p0="", p_true="", dist0="",
                    face_rate="", n_frames="", error="")
        rows.append({**base, "cond": "shift", "shift": 0, "partner": "", "score": sc[i], "pred_offset": po[i]})
        if r.donors:
            rows.append({**base, "cond": "os", "shift": 0, "partner": r.donors, "score": so[i], "pred_offset": ""})
cols = ["uid", "dataset", "lang", "cond", "shift", "partner", "judge", "score", "pred_offset", "p0", "p_true", "dist0",
        "face_rate", "n_frames", "error"]
pd.DataFrame(rows)[cols].to_csv(A.out, index=False)
print("wrote", A.out, len(rows), "rows;", len(df) - len(sub), "clips without features")
