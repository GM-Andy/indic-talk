"""Causal test for category A (BIAS_TAXONOMY.md): does LSE-C's lag contrast fall when temporal
distinctiveness falls, while the distance at the correct lag does not? CPU only.

Intervention: centred moving average over w windows applied to BOTH the video and the audio embedding
streams of the same in-sync clip (alignment kept). It removes fast temporal structure, the thing slow
articulation lacks, without touching alignment or speaker. A second arm smooths only the video stream.
For w in WIDTHS writes per clip: lsec_official, dist_atzero (negated), lsec_nopad, and the clip's
embedding motion after smoothing.
python pj_smooth.py --emb_dir EMB --manifest judge_sample.csv --out smooth.csv [--widths 1,3,5,9,15]
"""
import argparse, os, sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pj_lsec import mdist_batch, VS  # noqa: E402


def smooth(x, w):
    if w <= 1:
        return x
    k = torch.ones(1, 1, w) / w
    xt = x.T[:, None]                                                   # [D,1,T]
    xp = torch.nn.functional.pad(xt, (w // 2, w // 2), mode="replicate")
    return torch.nn.functional.conv1d(xp, k)[:, 0].T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--version", default="r100"); ap.add_argument("--widths", default="1,3,5,9,15")
    ap.add_argument("--z0", type=int, default=999, help="zero lag in windows; default: estimate on English clips")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    man = pd.read_csv(a.manifest, dtype=str).drop_duplicates("uid")
    man["lang"] = man["lang"] if "lang" in man else man["group"]
    W = [int(x) for x in a.widths.split(",")]
    E = {}
    for u in man.uid:
        f = os.path.join(a.emb_dir, f"{u}__{a.version}.npz")
        if os.path.exists(f):
            s = np.load(f); v, au = s["v"].astype(np.float32), s["a"].astype(np.float32); T = min(len(v), len(au))
            E[u] = (torch.from_numpy(v[:T]), torch.from_numpy(au[:T]))
    man = man[man.uid.isin(E)].reset_index(drop=True); print("clips", len(man), flush=True)
    z0 = a.z0
    if z0 == 999:
        zs = [int(mdist_batch(*[E[u][0], E[u][1][None]])[0].argmin()) - VS for u in man[man.lang == "en"].uid[:200]]
        z0 = int(np.clip(np.median(zs), -5, 5))
    print("zero lag", z0, flush=True)
    rows = []
    for i, r in man.iterrows():
        v, au = E[r.uid]
        for arm in ("both", "video"):
            for w in W:
                vs = smooth(v, w); as_ = smooth(au, w) if arm == "both" else au
                for pad in (True, False):
                    md = mdist_batch(vs, as_[None], pad=pad)[0]
                    if pad:
                        near = md[VS + z0 - 1: VS + z0 + 2].min()
                        res = dict(lsec_official=float(md.median() - md.min()), dist_atzero=-float(near),
                                   lsec_atzero=float(md.median() - near), offset=int(md.argmin()) - VS)
                    else:
                        res["lsec_nopad"] = float(md.median() - md.min())
                mot = float((vs[1:] - vs[:-1]).norm(dim=1).mean())
                rows.append(dict(uid=r.uid, lang=r.lang, speaker_id=r.speaker_id, arm=arm, w=w, vmotion=mot, **res))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(man)}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False); print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
