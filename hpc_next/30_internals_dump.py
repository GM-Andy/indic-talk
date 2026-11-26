"""SyncNet v2 internals dump (prereg research/internals/PREREG_INTERNALS.md, tasks I1 and I3).

For every sampled clip x version (WORK/versions/<uid>/<version>.mp4 are 224 SyncNet crops, so no
face detection) and every mouth-motion gain alpha (pixel intervention, internals_lib.motion_gain):
  v, a     final 1024-d embeddings (forward_lip / forward_aud, 5-frame windows, as SyncNetInstance)
and for alpha = 1 only, also
  vc, ac   512-d conv-stack outputs (input to the fc heads)
  vc1      96-d spatially pooled conv1 response (the only layer with a temporal kernel)
  mfcc     python_speech_features MFCC (13 x 4T), as fed to the audio tower
A random-init SyncNet (seed 0, same architecture, BN at default stats) is dumped for r100,
alpha = 1, as the control for every layer probe (prefix rnd_).
Output: EMB_OUT/<uid>__<version>__g<100*alpha>.npz (float16). Resumable.
Env: SAMPLE (uid, group, speaker_id), VERSIONS_DIR, VERSIONS (default r076,r100,r132),
     GAINS (default 0,0.5,1,1.5), SYNCNET_DIR, EMB_OUT, LIMIT (clips per language), SHARD i/k.
"""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import internals_lib as L  # noqa: E402

SN = os.environ["SYNCNET_DIR"]
sys.path.insert(0, SN)
from SyncNetModel import S  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(os.environ["EMB_OUT"]); OUT.mkdir(parents=True, exist_ok=True)
VDIR = Path(os.environ["VERSIONS_DIR"])
VERS = [v for v in os.environ.get("VERSIONS", "r076,r100,r132").split(",") if v]
GAINS = [float(g) for g in os.environ.get("GAINS", "0,0.5,1,1.5").split(",") if g]
LIMIT = int(os.environ.get("LIMIT", "0"))
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))


def load_net(random_init=False):
    net = S(num_layers_in_fc_layers=1024)
    if random_init:
        torch.manual_seed(0); net = S(num_layers_in_fc_layers=1024)
    else:
        net.load_state_dict(torch.load(f"{SN}/data/syncnet_v2.model", map_location="cpu"))
    return net.to(DEV).eval()


@torch.no_grad()
def feats(net, crops, audio, full, bs=64):
    """crops: BGR uint8 [T,224,224,3] (as cv2 reads them, like SyncNetInstance); audio int16."""
    import python_speech_features
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, 16000))])
    cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
    n = min(len(crops), int(np.floor(len(audio) / 640))); last = n - 5
    imtv = torch.from_numpy(crops[:n].astype(np.float32)).permute(3, 0, 1, 2)[None]
    out = {k: [] for k in ("v", "a", "vc", "ac", "vc1")}
    for i in range(0, last, bs):
        r = range(i, min(last, i + bs))
        xv = torch.cat([imtv[:, :, j:j + 5] for j in r]).to(DEV)
        xa = torch.cat([cct[:, :, :, j * 4:j * 4 + 20] for j in r]).to(DEV)
        h = net.netcnnlip[:4](xv)
        hv = net.netcnnlip[4:](h).view(len(r), -1)
        ha = net.netcnnaud(xa).view(len(r), -1)
        out["v"].append(net.netfclip(hv).cpu()); out["a"].append(net.netfcaud(ha).cpu())
        if full:
            out["vc1"].append(h.mean((2, 3, 4)).cpu()); out["vc"].append(hv.cpu()); out["ac"].append(ha.cpu())
    F = {k: torch.cat(x).numpy().astype(np.float16) for k, x in out.items() if x}
    if full:
        F["mfcc"] = mfcc.astype(np.float32)
    return F


def read_crops(p):
    cap, fr = cv2.VideoCapture(str(p)), []
    while True:
        ok, x = cap.read()
        if not ok:
            break
        fr.append(x if x.shape[:2] == (224, 224) else cv2.resize(x, (224, 224)))
    return np.stack(fr)


def main():
    s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
    if LIMIT:
        s = s.groupby("group").head(LIMIT)
    s = s.iloc[si::sk]
    net, rnd = load_net(), load_net(random_init=True)
    ok = fail = skip = 0
    for r in s.itertuples():
        for ver in VERS:
            vid, wav = VDIR / r.uid / f"{ver}.mp4", VDIR / r.uid / f"{ver}.wav"
            if not (vid.exists() and wav.exists()):
                skip += 1; continue
            todo = [g for g in GAINS if not (OUT / f"{r.uid}__{ver}__g{int(round(100 * g)):03d}.npz").exists()]
            if not todo:
                continue
            t0 = time.time()
            try:
                crops = read_crops(vid); _, audio = wavfile.read(str(wav))
                for g in todo:
                    full = g == 1.0
                    F = feats(net, L.motion_gain(crops, g), audio, full)
                    if full and ver == "r100":
                        R = feats(rnd, crops, audio, True)
                        F.update({f"rnd_{k}": x for k, x in R.items() if k != "mfcc"})
                    f = OUT / f"{r.uid}__{ver}__g{int(round(100 * g)):03d}.npz"
                    np.savez_compressed(str(f) + ".tmp.npz", **F); os.replace(str(f) + ".tmp.npz", f)
                ok += 1
            except Exception as e:  # noqa: BLE001  (counted and printed, never dropped silently)
                fail += 1; print("failed", r.uid, ver, type(e).__name__, str(e)[:160], flush=True)
            print(f"{r.uid} {ver} {len(todo)} gains {time.time() - t0:.1f}s", flush=True)
    print(f"internals dump: ok {ok} failed {fail} missing {skip}; files {len(list(OUT.glob('*.npz')))}", flush=True)


if __name__ == "__main__":
    main()
