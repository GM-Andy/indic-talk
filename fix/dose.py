"""Playback-rate dose response of LSE-C (research/fix/PREREG_E2E.md, E3).

For each clip with embeddings at every rate (r076, r100, r132 under FEATS_ROOT/<version>/), the
LSE-C slope against log rate, in SD of English r100 clips. Faster playback means faster lip motion
with the same content, so this slope is a causal motion effect. Reports the mean slope per
language with 95% speaker-clustered bootstrap CIs.
python fix/dose.py --feats_root DIR --manifest judge_sample.csv --out DIR [--tag NAME]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from analyse import MAIN, boot_ci
from scores import dist_curve, lse

RATES = {"r076": 0.76, "r100": 1.00, "r132": 1.32}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats_root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    m = pd.read_csv(a.manifest, dtype=str).rename(columns={"group": "lang", "language": "lang", "speaker_id": "speaker"})
    m["speaker"] = m.speaker.fillna(m.uid)
    rows = []
    for _, r in m.iterrows():
        for v, x in RATES.items():
            f = f"{a.feats_root}/{v}/{r.uid}.npz"
            if os.path.exists(f):
                z = np.load(f)
                c, _ = dist_curve(z["v"].astype(np.float32), z["a"].astype(np.float32))
                conf, _, off = lse(c)
                rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, version=v, lograte=np.log(x),
                                 conf=conf, off=off))
    d = pd.DataFrame(rows)
    full = d.groupby("uid").version.nunique()
    d = d[d.uid.isin(full[full == len(RATES)].index)]
    e = d[(d.lang == "en") & (d.version == "r100")].conf
    d["z"] = (d.conf - e.mean()) / e.std()
    os.makedirs(a.out, exist_ok=True)
    d.to_csv(f"{a.out}/dose_rows{a.tag}.csv", index=False)
    per = d.groupby(["uid", "lang", "speaker"]).apply(
        lambda g: np.polyfit(g.lograte, g.z, 1)[0], include_groups=False).rename("slope").reset_index()
    res = {"n_clips": int(per.uid.nunique())}
    for L in MAIN + ["all"]:
        p = per if L == "all" else per[per.lang == L]
        if len(p) == 0:
            continue
        res[L] = [round(float(p.slope.mean()), 3)] + [round(float(x), 3) for x in boot_ci(p, lambda x: x.slope.mean())] \
            + [int(len(p)), int(p.speaker.nunique())]
    json.dump(res, open(f"{a.out}/dose{a.tag}.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
