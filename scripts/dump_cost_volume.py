"""Write the time-by-lag cost volume of a few held-out clips for the figure in REPORT.md section 4.

For each clip: the real pair, the audio shifted by +5 frames, and the first wrong-speaker donor.
Output: one long CSV (uid, lang, pair, t, lag, sim) with similarity averaged over the 16 heads,
plus a CSV of the model's 31 lag logits and wrong-speaker logit for the same pairs.

    python scripts/dump_cost_volume.py --ckpt $WORK/articsync_v3/checkpoints/ArticSync-ACV-Lite_s0.pt \
        --uids vb2_en_id001332_0,vb2_ja_... --out results/heldout/cost_volume_examples.csv
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from articsync.features import delta_rms_f32
from articsync.model import bayesian_posterior_log_odds, multihead_cost_volume
from evaluate import load_ckpt_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="data/manifests/test_vb2_split_b1.csv")
    ap.add_argument("--feats", default="", help="Feature folder (default: $WORK/articsync_v3/feats/vb2_b1)")
    ap.add_argument("--uids", default="", help="Comma-separated clip IDs; default: first English and first Japanese clip with features")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    feats = Path(a.feats) if a.feats else Path(a.work) / "articsync_v3/feats/vb2_b1"
    df = pd.read_csv(a.manifest, dtype=str)
    has = df[[(feats / f"{u}__aud.npz").exists() and (feats / f"{u}__v_null.npz").exists() for u in df.uid]]
    if a.uids:
        uids = a.uids.split(",")
    else:
        uids = [has[has.lang == lang].uid.iloc[0] for lang in ("en", "ja")]
    model, _ = load_ckpt_model(Path(a.ckpt), "cpu", str(Path(a.work) / "software"))
    M = model.max_lag

    def audio(uid, shift):
        return model.encode_a(torch.from_numpy(delta_rms_f32(np.load(feats / f"{uid}__aud.npz")[f"mms_{shift}"]))[None])[0]

    vol_rows, logit_rows = [], []
    with torch.no_grad():
        for uid in uids:
            r = df[df.uid == uid].iloc[0]
            donor = next(d for d in r.donors.split(";") if (feats / f"{d}__aud.npz").exists())
            zv = model.encode_v(mvsr=torch.from_numpy(delta_rms_f32(np.load(feats / f"{uid}__v_null.npz")["mvsr"]))[None])[0]
            pairs = {"real": audio(uid, 0), "shifted_5": audio(uid, 5), "wrong_speaker": audio(donor, 0)}
            T = min(zv.shape[0], *(z.shape[0] for z in pairs.values()))
            for name, za in pairs.items():
                vol = multihead_cost_volume(zv[None, :T], za[None, :T], max_lag=M)  # [1, H, Tq, 31]
                head = model.head(vol)
                sim = vol[0].mean(0).numpy()  # [Tq, 31]
                for t in range(sim.shape[0]):
                    for j in range(sim.shape[1]):
                        vol_rows.append((uid, r.lang, name, t, j - M, round(float(sim[t, j]), 4)))
                score = bayesian_posterior_log_odds(head["logits_lag"], head["logit_null"], max_lag=M, delta_in=2, delta_out=4)
                logits = head["logits_lag"][0].numpy()
                logit_rows.append(dict(uid=uid, lang=r.lang, pair=name, score=float(score[0]),
                                       logit_null=float(head["logit_null"][0, 0]),
                                       **{f"lag_{j - M}": float(logits[j]) for j in range(2 * M + 1)}))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(vol_rows, columns=["uid", "lang", "pair", "t", "lag", "sim"]).to_csv(out, index=False)
    pd.DataFrame(logit_rows).to_csv(out.with_name(out.stem + "_logits.csv"), index=False)
    print("wrote", out, len(vol_rows), "rows")


if __name__ == "__main__":
    main()
