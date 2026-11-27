"""AV-HuBERT layer sweep (prereg research/internals/PREREG_INTERNALS.md, task I9).

The AV-HuBERT judges (judges_extra.AVHubertJudge) read the LAST encoder layer of two unimodal
passes, TE(V, 0) and TE(0, A), and score a cosine lag curve. Which layer is read is a free
choice nobody tuned for sync. For every layer l (0 = input to the encoder) we compute the same
lag-curve score, the score factors (internals_lib.decompose on unit vectors: sv, sa, kappa) and
same-language swap AUC, per language. Question: is there a layer whose sync evidence does not
depend on language, and is the language gap born at a particular depth?
Pass 1 (GPU) saves unit-normalised hidden states, float16, EMB_OUT/<judge>/<uid>.npz (v, a: [L, T, D]).
Pass 2 (CPU) writes RESULTS/avh_layers_<judge>.csv (per clip x layer) and avh_layers_summary.csv.
Env: SAMPLE, VERSIONS_DIR, VERSION (default r100), JUDGES (default avh_base_en,avh_base_ja,
avh_base_vox,avh_large_vsr), JW, EMB_OUT, RESULTS, LIMIT, BOOT (default 1000).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.io import wavfile
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import internals_lib as L  # noqa: E402
import judges_extra as J  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
WORK = common.work_dir()
JW = Path(os.environ.get("JW", WORK / "software" / "judges")); HF = JW / "hf"
VDIR = Path(os.environ["VERSIONS_DIR"]); VER = os.environ.get("VERSION", "r100")
EMB = Path(os.environ["EMB_OUT"]); RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
LIMIT = int(os.environ.get("LIMIT", "0")); BOOT = int(os.environ.get("BOOT", "1000"))
SPECS = {"avh_base_en": ("base_lrs3_iter5", "meta"), "avh_base_vox": ("base_vox_iter5", "meta"),
         "avh_base_ja": ("japanese-avhubert-base", "reazon"), "avh_large_vsr": ("large_vox_433h", "meta")}
NAMES = [j for j in os.environ.get("JUDGES", ",".join(SPECS)).split(",") if j]


def read_frames(path):
    import cv2
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    return out


@torch.no_grad()
def all_layers(jd, **kw):
    out = jd.model(**kw, output_hidden_states=True)
    hs = torch.stack([h[0].float() for h in out.hidden_states])  # [L, T, D]
    return F.normalize(hs, dim=-1)


def pass1(name, s):
    hf, roi = SPECS[name]
    jd = J.AVHubertJudge(name, HF / hf, roi, DEV)
    od = EMB / name; od.mkdir(parents=True, exist_ok=True); nf = 0
    for r in s.itertuples():
        f = od / f"{r.uid}.npz"
        vid, wavp = VDIR / r.uid / f"{VER}.mp4", VDIR / r.uid / f"{VER}.wav"
        if f.exists() or not (vid.exists() and wavp.exists()):
            continue
        try:
            frames = read_frames(vid); lm = common.mp_landmarks(frames)
            rois, rate = J.mouth_rois(frames, lm, roi)
            if rate < 0.5:
                raise RuntimeError(f"face rate {rate:.2f}")
            x = (torch.from_numpy(rois).float() / 255. - J.MEAN_GRAY) / J.STD_GRAY
            hv = all_layers(jd, pixel_values=x[None, :, None].to(DEV))
            _, w = wavfile.read(str(wavp)); a = J.avh_audio_feats(w); T = hv.shape[1]
            a = a[:T] if len(a) >= T else torch.cat([a, torch.zeros(T - len(a), a.shape[1])])
            ha = all_layers(jd, input_values=a[None].to(DEV))
            np.savez_compressed(f, v=hv.cpu().half().numpy(), a=ha.cpu().half().numpy())
        except Exception as e:  # noqa: BLE001
            nf += 1; print("failed", name, r.uid, type(e).__name__, str(e)[:160], flush=True)
    print(f"{name}: pass 1 failures {nf}", flush=True)
    del jd
    if DEV == "cuda":
        torch.cuda.empty_cache()


def pass2(name, s):
    od = EMB / name; Z = {}
    for f in od.glob("*.npz"):
        z = np.load(f); Z[f.stem] = (z["v"].astype(np.float32), z["a"].astype(np.float32))
    meta = s.set_index("uid"); rows = []
    for u, (v, a) in Z.items():
        for l in range(v.shape[0]):
            conf = L.lse_cos(v[l], a[l])[0]
            if not np.isfinite(conf):
                continue
            f = L.decompose(v[l], a[l])
            rows.append(dict(uid=u, layer=l, conf=conf, sv=f["sv"], sa=f["sa"], kappa=f["kappa"], lang=meta.lang[u], speaker=meta.speaker[u]))
    d = pd.DataFrame(rows); d.to_csv(RES / f"avh_layers_{name}.csv", index=False)
    rng = np.random.default_rng(0); summ = []
    for l, x in d.groupby("layer"):
        rec = dict(judge=name, layer=l)
        for l2 in ("ja", "ko", "zh", "hi"):
            if (x.lang == l2).sum() >= 5:
                rec[f"gap_{l2}"] = L.fmt(L.boot(x, L.gap("conf", l2), BOOT))
                rec[f"dlog_sv_{l2}"] = float(np.log(x[x.lang == "en"].sv).mean() - np.log(x[x.lang == l2].sv).mean())
                rec[f"dkappa_{l2}"] = float(x[x.lang == "en"].kappa.mean() - x[x.lang == l2].kappa.mean())
        for lang, q in x.groupby("lang"):  # same-language swap AUC, 3 other-speaker donors
            uids, spk = q.uid.values, q.speaker.values; pos, neg = [], []
            for i, u in enumerate(uids):
                pos.append(q.conf.values[i])
                cand = [j for j in range(len(uids)) if spk[j] != spk[i]]
                for j in rng.choice(cand, size=min(3, len(cand)), replace=False):
                    neg.append(L.lse_cos(Z[u][0][l], Z[uids[j]][1][l])[0])
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; sc = np.r_[pos, neg]; ok = np.isfinite(sc)
            rec[f"swap_auc_{lang}"] = float(roc_auc_score(y[ok], sc[ok])) if ok.sum() > 10 else np.nan
        summ.append(rec); print(rec, flush=True)
    return pd.DataFrame(summ)


def main():
    s = L.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    if LIMIT:
        s = s.groupby("group").head(LIMIT)
    out = []
    for name in NAMES:
        pass1(name, s); out.append(pass2(name, s))
    pd.concat(out).to_csv(RES / "avh_layers_summary.csv", index=False)


if __name__ == "__main__":
    main()
