"""Write ArticSync's similarity-vs-delay curve s(d) for a few held-out clips (real, audio +5 frames, wrong speaker).

Output CSV: uid, lang, pair, lag, s (mean dot product over frames), logit (s * scale), logit_null, score.

    python scripts/dump_curves.py --ckpt $WORK/articsync_v3/checkpoints/BiEncoder-1D_s0.pt --out curves.csv
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from articsync.features import delta_rms_f32
from evaluate import load_ckpt_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="data/manifests/test_vb2_split_b1.csv")
    ap.add_argument("--feats", default="")
    ap.add_argument("--n_per_lang", type=int, default=3)
    ap.add_argument("--uids", default="vb2_en_id001332_0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    feats = Path(a.feats) if a.feats else Path(a.work) / "articsync_v3/feats/vb2_b1"
    df = pd.read_csv(a.manifest, dtype=str)
    has = df[[(feats / f"{u}__aud.npz").exists() and (feats / f"{u}__v_null.npz").exists() for u in df.uid]]
    uids = [u for u in a.uids.split(",") if u in set(has.uid)]
    for lang in ("en", "ja", "ko"):
        uids += [u for u in has[has.lang == lang].uid.iloc[: a.n_per_lang] if u not in uids]
    model, cfg = load_ckpt_model(Path(a.ckpt), "cpu", str(Path(a.work) / "software"))
    M = model.max_lag

    def audio(uid, shift):
        return model.encode_a(torch.from_numpy(delta_rms_f32(np.load(feats / f"{uid}__aud.npz")[f"mms_{shift}"]))[None])[0]

    rows = []
    with torch.no_grad():
        for uid in uids:
            r = df[df.uid == uid].iloc[0]
            donor = next(d for d in r.donors.split(";") if (feats / f"{d}__aud.npz").exists())
            v = np.load(feats / f"{uid}__v_null.npz")
            mv = torch.from_numpy(delta_rms_f32(v["mvsr"]))[None]
            vt = torch.from_numpy(delta_rms_f32(v["vtp"]))[None] if cfg["use_vtp"] else None
            zv = model.encode_v(mvsr=mv, vtp=vt)[0]
            pairs = {"real": audio(uid, 0), "shifted_5": audio(uid, 5), "wrong_speaker": audio(donor, 0)}
            T = min(zv.shape[0], *(z.shape[0] for z in pairs.values()))
            for name, za in pairs.items():
                head = model.score_cost_volume(zv[None, :T], za[None, :T])
                s = head["raw_curve"][0].numpy()
                lg = head["logits_lag"][0].numpy()
                for j in range(2 * M + 1):
                    rows.append((uid, r.lang, name, j - M, float(s[j]), float(lg[j]),
                                 float(head["logit_null"][0, 0]), float(head["sync_logodds"].reshape(-1)[0])))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["uid", "lang", "pair", "lag", "s", "logit", "logit_null", "score"]).to_csv(out, index=False)
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
