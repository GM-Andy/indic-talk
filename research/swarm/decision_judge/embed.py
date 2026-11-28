"""Per-window SyncNet v2 embeddings for the evidence-aware decision judge (CPU or GPU).

Same conventions as course/eval_fix.py (pretrained, stock BatchNorm): 5-frame lip windows,
20-step MFCC audio windows, 25 windows per second. For each clip in sample_used.csv saves
OUT/<uid>__<ver>.npz with v (T x 1024), a (T x 1024) and, for r100, a_swap (partner audio).
Usage: python embed.py --versions DIR --sample sample_used.csv --syncnet_dir SN --out OUT [--vers r100,r132]
"""
import argparse, math, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from scipy.io import wavfile

ap = argparse.ArgumentParser()
ap.add_argument("--versions", required=True); ap.add_argument("--sample", required=True)
ap.add_argument("--syncnet_dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--vers", default="r100"); ap.add_argument("--max_frames", type=int, default=250)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--flat", type=int, default=0, help="1: crops at VERSIONS/<uid>.mp4/.wav (course/mt layout), version ignored")
A = ap.parse_args()
sys.path.insert(0, A.syncnet_dir)
from SyncNetModel import S as SyncS  # noqa: E402
import python_speech_features as psf  # noqa: E402
DEV = "cuda" if torch.cuda.is_available() else "cpu"
VD, OUT = Path(A.versions), Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
FPS, SR = 25, 16000
S = pd.read_csv(A.sample, dtype={"uid": str, "partner": str, "speaker": str})
S = S.iloc[A.shard::A.nshards]
net = SyncS(num_layers_in_fc_layers=1024)
sd = torch.load(f"{A.syncnet_dir}/data/syncnet_v2.model", map_location="cpu")
net.load_state_dict(sd if isinstance(sd, dict) else sd.state_dict()); net = net.to(DEV).eval()


def load(uid, ver, maxf):
    stem = VD / uid if A.flat else VD / uid / ver
    cap, fr = cv2.VideoCapture(f"{stem}.mp4"), []
    while len(fr) < maxf:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    _, au = wavfile.read(f"{stem}.wav")
    au = (au[:, 0] if au.ndim > 1 else au)[:int(len(fr) / FPS * SR)].astype(np.int16)
    return np.stack(fr), au


@torch.no_grad()
def aud(au, last):
    mf = np.stack([np.array(i) for i in zip(*psf.mfcc(au, SR))])
    c = torch.from_numpy(mf[None, None].astype(np.float32))
    nl = min(last, (c.shape[-1] - 20) // 4 + 1)
    w = torch.cat([c[:, :, :, k * 4:k * 4 + 20] for k in range(nl)], 0)
    return torch.cat([net.forward_aud(w[i:i + 256].to(DEV)) for i in range(0, len(w), 256)]).float().cpu()


@torch.no_grad()
def lip(fr, last):
    im = torch.from_numpy(fr[None].transpose(0, 4, 1, 2, 3).astype(np.float32))
    out = []
    for i in range(0, last, 32):
        w = torch.cat([im[:, :, k:k + 5] for k in range(i, min(last, i + 32))], 0)
        out.append(net.forward_lip(w.to(DEV)).float().cpu())
    return torch.cat(out)


t0 = time.time()
for n, r in enumerate(S.itertuples()):
    for ver in A.vers.split(","):
        f = OUT / f"{r.uid}__{ver}.npz"
        if f.exists():
            continue
        try:
            fr, au = load(r.uid, ver, int(A.max_frames * {"r076": 1 / 0.76, "r132": 1 / 1.32}.get(ver, 1)))
            last = min(len(fr), math.floor(len(au) / 640)) - 5
            d = {"v": lip(fr[:last + 5], last), "a": aud(au, last)}
            if ver == "r100" and isinstance(getattr(r, "partner", None), str) and r.partner != "nan":
                aus = load(r.partner, "r100", A.max_frames)[1]
                aus = np.pad(aus, (0, max(0, len(au) - len(aus))))[:len(au)]
                d["a_swap"] = aud(aus, last)
            np.savez_compressed(f, **{k: x.half().numpy() for k, x in d.items()})
        except Exception as e:  # noqa: BLE001
            print("fail", r.uid, ver, type(e).__name__, str(e)[:120], flush=True)
    if n % 20 == 0:
        print(f"[{time.time() - t0:6.0f}s] {n}/{len(S)}", flush=True)
print("done", flush=True)
