"""AV-HuBERT English vs Japanese checkpoint, layer by layer, on the hidden states that
32_avh_layers.py already saved (AVH_EMB/<judge>/<uid>.npz, v and a: [L, T, D] unit vectors, r100).
CPU only. Per layer and per stream (v, a), for each checkpoint:
  auc_lang     speaker-grouped probe en vs ja on clip mean + std features
  r2_lipspeed  same probe for log lip speed, all clips and English only
  ja_gap       en minus ja lag-curve score at that layer in English SD (from 32's avh_layers csv
               if present, else recomputed)
and between the two checkpoints: linear CKA of the clip-mean features on the same clips, so we can
see at which depth the English and Japanese models stop representing clips alike.
Output RESULTS/avh_layer_probe.csv. Env: AVH_EMB, SAMPLE, JUDGES_CSV, RESULTS, JUDGES (default
avh_base_en,avh_base_ja).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import internals_lib as L  # noqa: E402
import probe_lib as P  # noqa: E402

EMB = Path(os.environ.get("AVH_EMB", "avh")); RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
NAMES = os.environ.get("JUDGES", "avh_base_en,avh_base_ja").split(",")


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def main():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    jc = os.environ.get("JUDGES_CSV", "")
    if jc and os.path.exists(jc):
        j = pd.read_csv(jc, usecols=["uid", "version", "lip_speed_mp"], dtype={"uid": str})
        s = s.merge(j[j.version == "r100"].groupby("uid").lip_speed_mp.first().rename("lip_speed"), left_on="uid", right_index=True, how="left")
    else:
        s["lip_speed"] = np.nan
    s = s.set_index("uid")
    F = {}
    for n in NAMES:
        for f in (EMB / n).glob("*.npz"):
            if f.stem in s.index:
                z = np.load(f); F.setdefault(n, {})[f.stem] = (z["v"].astype(np.float32), z["a"].astype(np.float32))
    common_u = sorted(set.intersection(*[set(F.get(n, {})) for n in NAMES])) if all(n in F for n in NAMES) else []
    print({n: len(F.get(n, {})) for n in NAMES}, "common", len(common_u), flush=True)
    if not common_u:
        return
    m = s.loc[common_u]; spk = m.speaker.values; lang = m.lang.values
    ls = np.log(m.lip_speed.values.astype(float)); en, ja = lang == "en", lang == "ja"; enja = en | ja
    nL = F[NAMES[0]][common_u[0]][0].shape[0]; rows = []
    for li in range(nL):
        for si_, st in enumerate(("v", "a")):
            feats = {}
            for n in NAMES:
                Xm = np.stack([F[n][u][si_][li].mean(0) for u in common_u]); Xs = np.stack([F[n][u][si_][li].std(0) for u in common_u])
                feats[n] = Xm; X = np.hstack([Xm, Xs])
                conf = np.array([L.lse_cos(F[n][u][0][li], F[n][u][1][li])[0] for u in common_u])
                rec = dict(layer=li, stream=st, judge=n,
                           auc_lang=P.probe_cv(X[enja], ja[enja].astype(float), spk[enja], "clf"),
                           r2_lipspeed=P.probe_cv(X, ls, spk), r2_lipspeed_en=P.probe_cv(X[en], ls[en], spk[en]),
                           ja_gap=float((np.nanmean(conf[en]) - np.nanmean(conf[ja])) / np.nanstd(conf[en])))
                rows.append(rec)
            rows[-1]["cka_en_ja"] = rows[-2]["cka_en_ja"] = cka(feats[NAMES[0]], feats[NAMES[1]])
            print(rows[-2], rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "avh_layer_probe.csv", index=False)


if __name__ == "__main__":
    main()
