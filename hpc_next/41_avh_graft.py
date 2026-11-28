"""Weight grafting between AV-HuBERT base English and base Japanese (research/swarm/internals/PREREG_SWEEP.md, G1-G3).

The cleanest causal handle on training language: the same architecture trained on English
(base_lrs3_iter5) or Japanese (japanese-avhubert-base) rejects 92% vs 12% of in-sync Japanese
clips at the 10%-English bar, with equal swap AUC. Which weights carry that difference?
Intervention: take the recipient model and replace one group of weights (a front-end, one
encoder layer, a prefix or a suffix of the layer stack) with the donor's, then score every clip
with the judge rule (unimodal passes, last layer, cosine lag curve, judges_extra.lag_sweep).
This is only interpretable if the two checkpoints share an initialisation (the Japanese model
continued from an English/VoxCeleb AV-HuBERT); otherwise features are not aligned across models.
Step 0 measures the cosine between matching weight tensors and writes it out; grafting runs only
if the median encoder-layer cosine is >= 0.3 or FORCE=1.
Sanity row: graft "all" must reproduce the donor model's scores (when both use the same ROI).
Output: RESULTS/avh_graft_weights.csv; RESULTS/probe_int_avh_graft_<recipient>_<i>of<k>.csv
(uid, cond, pos, neg0, neg1, same format as 40_probe_conv so 40b summary applies).
Env: JW, SAMPLE, VERSIONS_DIR, ROI_CACHE, RESULTS, LIMIT, SHARD, INT_LANGS, RECIPIENTS (en,ja), FORCE.
"""
import copy
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import judges_extra as J  # noqa: E402
import probe_lib as P  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
JW = Path(os.environ.get("JW", common.work_dir() / "software" / "judges")); HF = JW / "hf"
VDIR = Path(os.environ["VERSIONS_DIR"])
RC = Path(os.environ.get("ROI_CACHE", "roi_cache")); RC.mkdir(parents=True, exist_ok=True)
RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
LIMIT = int(os.environ.get("LIMIT", "0"))
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
SPEC = {"en": ("base_lrs3_iter5", "meta"), "ja": ("japanese-avhubert-base", "reazon")}


def group_of(k):
    m = re.match(r"encoder\.layers\.(\d+)\.", k)
    if m:
        return f"L{int(m.group(1)):02d}"
    return k.split(".")[0] if not k.startswith("encoder.") else "encoder_misc"


def read_frames(path):
    import cv2
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    return out


def rois(uid):
    f = RC / f"{uid}.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in z.files}
    vid, wavp = VDIR / uid / "r100.mp4", VDIR / uid / "r100.wav"
    if not (vid.exists() and wavp.exists()):
        return None
    fr = read_frames(vid); lm = common.mp_landmarks(fr)
    out = {}
    for kind in ("meta", "reazon"):
        r, rate = J.mouth_rois(fr, lm, kind); out[kind] = r; out[f"rate_{kind}"] = np.float32(rate)
    _, w = wavfile.read(str(wavp)); out["afeat"] = J.avh_audio_feats(w).numpy()
    np.savez_compressed(f, **out)
    return out


@torch.no_grad()
def embed(model, R, roi):
    x = (torch.from_numpy(R[roi]).float() / 255. - J.MEAN_GRAY) / J.STD_GRAY
    ve = F.normalize(model(pixel_values=x[None, :, None].to(DEV)).last_hidden_state[0].float(), dim=-1)
    a = torch.from_numpy(R["afeat"]); T = ve.shape[0]
    a = a[:T] if len(a) >= T else torch.cat([a, torch.zeros(T - len(a), a.shape[1])])
    ae = F.normalize(model(input_values=a[None].to(DEV)).last_hidden_state[0].float(), dim=-1)
    return ve.cpu().numpy(), ae.cpu().numpy()


def main():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    s = s[s.lang.isin(os.environ.get("INT_LANGS", "en,ja,ko").split(","))]
    if LIMIT:
        s = s.groupby("group").head(LIMIT)
    s = s.reset_index(drop=True)
    M = {k: J.load_avhubert(HF / v[0]).eval() for k, v in SPEC.items()}
    SD = {k: {n: p.detach().clone() for n, p in m.state_dict().items()} for k, m in M.items()}
    rows = []
    for n in SD["en"]:
        if n in SD["ja"] and SD["en"][n].shape == SD["ja"][n].shape and SD["en"][n].numel() > 1:
            a, b = SD["en"][n].float().flatten(), SD["ja"][n].float().flatten()
            rows.append(dict(param=n, group=group_of(n), numel=a.numel(), cos=float(F.cosine_similarity(a, b, 0)),
                             rel_diff=float((a - b).norm() / (a.norm() + 1e-12))))
    W = pd.DataFrame(rows); W.to_csv(RES / "avh_graft_weights.csv", index=False)
    missing = [n for n in SD["en"] if n not in SD["ja"] or SD["en"][n].shape != SD["ja"][n].shape]
    med = W[W.group.str.startswith("L")].cos.median()
    print(f"weights: {len(W)} shared tensors, {len(missing)} unmatched, median layer cos {med:.3f}", flush=True)
    print(W.groupby("group")[["cos", "rel_diff"]].median().round(3).to_string(), flush=True)
    if missing or (med < 0.3 and os.environ.get("FORCE") != "1"):
        print("checkpoints do not share an initialisation (or architectures differ): grafting skipped", flush=True)
        return
    groups = sorted(W.group.unique())
    layers = [g for g in groups if g.startswith("L")]
    front = [g for g in groups if not g.startswith("L") and g != "encoder_misc"]
    configs = {"raw": [], "all": groups}
    configs.update({f"one_{g}": [g] for g in groups})
    configs.update({f"prefix_{l}": front + layers[:i + 1] for i, l in enumerate(layers)})
    configs.update({f"suffix_{l}": layers[i:] + ["encoder_misc"] for i, l in enumerate(layers)})
    configs["frontends"] = front
    R = {u: rois(u) for u in s.uid}
    s = s[[R[u] is not None for u in s.uid]].reset_index(drop=True)
    rng = np.random.default_rng(0); partners = {}
    for _, r in s.iterrows():
        cand = s[(s.lang == r.lang) & (s.speaker != r.speaker)].uid.values
        partners[r.uid] = list(rng.choice(cand, size=min(2, len(cand)), replace=False))
    mine = set(s.uid.iloc[si::sk])
    need = mine | {j for u in mine for j in partners[u]}
    for rec_name in os.environ.get("RECIPIENTS", "en,ja").split(","):
        donor = "ja" if rec_name == "en" else "en"; roi = SPEC[rec_name][1]
        model = copy.deepcopy(M[rec_name]).to(DEV).eval(); out = []
        for cname, gs in configs.items():
            sd = {n: (SD[donor][n] if group_of(n) in gs and n in SD[donor] else p) for n, p in SD[rec_name].items()}
            model.load_state_dict(sd)
            E = {u: embed(model, R[u], roi) for u in need}
            for u in mine:
                v, a = E[u]
                out.append(dict(uid=u, cond="raw" if cname == "raw" else f"graft|{cname}",
                                pos=J.lag_sweep(v, a)[0],
                                **{f"neg{k}": J.lag_sweep(v, E[j][1])[0] for k, j in enumerate(partners[u])}))
            print(rec_name, cname, "done", flush=True)
        pd.DataFrame(out).to_csv(RES / f"probe_int_avh_graft_{rec_name}_{si}of{sk}.csv", index=False)
        del model
        if DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
