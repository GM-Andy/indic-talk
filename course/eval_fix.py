"""Score trained SyncNet variants (course/train_fix.py) on the 577-clip study set.

For each run (dir with final.pt, or 'pretrained:run' / 'pretrained:clip_conv') and each clip:
LSE-C and offset for the true pair, the swapped pair (same partner rule as course/diag.py) and
the true pair after a pixel motion-gain edit of the lower face (alpha 0.5 and 2.0,
hpc_next/internals_lib.motion_gain: audio and timing unchanged, so every version is in sync).
Output: OUT/eval_<name>.csv with uid, lang, speaker, calib, run, cond, score, off.
Usage: python eval_fix.py --versions DIR --sample sample_used.csv --syncnet_dir SN --runs a,b --out OUT
"""
import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "hpc_next"))
import train_fix as TF  # noqa: E402
from internals_lib import motion_gain  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--versions", required=True)
ap.add_argument("--sample", required=True, help="sample_used.csv written by course/diag.py")
ap.add_argument("--syncnet_dir", required=True)
ap.add_argument("--runs", required=True, help="comma list of run dirs or pretrained:<norm>")
ap.add_argument("--out", required=True)
ap.add_argument("--max_frames", type=int, default=250)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--dump", default="", help="comma list of run names whose per-window embeddings are saved (npz)")
A = ap.parse_args()
sys.path.insert(0, A.syncnet_dir)
from SyncNetModel import S as SyncS  # noqa: E402
import python_speech_features  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
VD, OUT = Path(A.versions), Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
FPS, SR, VS = 25, 16000, 15
S = pd.read_csv(A.sample, dtype={"uid": str, "partner": str, "speaker": str})
if A.limit:
    S = S.groupby("lang").head(A.limit)


def load(uid):
    cap, fr = cv2.VideoCapture(str(VD / uid / "r100.mp4")), []
    while len(fr) < A.max_frames:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    _, au = wavfile.read(str(VD / uid / "r100.wav"))
    au = (au[:, 0] if au.ndim > 1 else au)[:int(len(fr) / FPS * SR)].astype(np.int16)
    return np.stack(fr), au


def aud_windows(au, last):
    mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au, SR))])
    cct = torch.from_numpy(mf[None, None].astype(np.float32))
    nl = min(last, (cct.shape[-1] - 20) // 4 + 1)
    return torch.cat([cct[:, :, :, v * 4:v * 4 + 20] for v in range(nl)], 0)


def lip_windows(fr):
    im = torch.from_numpy(fr[None].transpose(0, 4, 1, 2, 3).astype(np.float32))  # 1,3,T,H,W
    return im


def lse(v, a):
    T = min(len(v), len(a)); v, a = v[:T].double(), a[:T].double()
    ap_ = F.pad(a, (0, 0, VS, VS))
    idx = torch.arange(T)[:, None] + torch.arange(2 * VS + 1)[None]
    d = torch.sqrt(((v[:, None, :] - ap_[idx] + 1e-6) ** 2).sum(2))
    c = d.mean(0); k = int(torch.argmin(c))
    return float(torch.median(c) - c[k]), float(VS - k)


def build(run):
    net = SyncS(num_layers_in_fc_layers=1024)
    if run.startswith("pretrained:"):
        norm = run.split(":")[1]
        sd = torch.load(f"{A.syncnet_dir}/data/syncnet_v2.model", map_location="cpu")
        net.load_state_dict(sd if isinstance(sd, dict) else sd.state_dict())
        TF.CBN.update(TF.apply_norm(net, norm))
        name = f"pretrained_{norm}"
    else:
        ck = torch.load(f"{run}/final.pt", map_location="cpu")
        TF.CBN.update(TF.apply_norm(net, ck.get("norm", "run")))
        net.load_state_dict(ck["model"])
        name = Path(run).name
    return net.to(DEV).eval(), name


@torch.no_grad()
def lip_feats(net, fr):
    im = lip_windows(fr)
    last = min(len(fr), 10 ** 9) - 5
    lw = torch.cat([im[:, :, v:v + 5] for v in range(last)], 0)
    return net.forward_lip(lw.to(DEV)).float().cpu(), last


@torch.no_grad()
def aud_feats(net, au, last):
    return net.forward_aud(aud_windows(au, last).to(DEV)).float().cpu()


for run in A.runs.split(","):
    t0 = time.time()
    TF.CBN.update({"lip": [], "aud": []})
    net, name = build(run)
    rows = []
    for r in S.itertuples():
        try:
            fr, au = load(r.uid)
            last = min(len(fr), math.floor(len(au) / 640)) - 5
            fr = fr[:last + 5]
            v, _ = lip_feats(net, fr)
            a = aud_feats(net, au, last)
            out = {"true": lse(v, a)}
            dump = {"v": v, "a": a} if name in A.dump.split(",") else None
            if isinstance(r.partner, str) and r.partner != "nan":
                aus = load(r.partner)[1]
                aus = np.pad(aus, (0, max(0, len(au) - len(aus))))[:len(au)]
                a_s = aud_feats(net, aus, last)
                out["swap"] = lse(v, a_s)
                if dump is not None:
                    dump["a_swap"] = a_s
            for al in (0.5, 2.0):
                vg, _ = lip_feats(net, motion_gain(fr, al))
                out[f"gain{al:g}"] = lse(vg, a)
                if dump is not None:
                    dump[f"v_gain{al:g}"] = vg
            if dump is not None:
                (OUT / "emb" / name).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(OUT / "emb" / name / f"{r.uid}.npz", **{k: x.half().numpy() for k, x in dump.items()})
            for cond, (sc, off) in out.items():
                rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, run=name, cond=cond,
                                 score=sc, off=off))
        except Exception as e:  # noqa: BLE001
            print("fail", name, r.uid, type(e).__name__, str(e)[:120], flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"eval_{name}.csv", index=False)
    print(f"{name}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    del net
