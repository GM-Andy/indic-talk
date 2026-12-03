"""Debug: can a shift-then-encode head tell the unshifted class by encoding pass alone?

The first shift-then-encode runs took k = 0 audio from the cached training features and k != 0 audio from a
separate batched encoding pass (scripts/extract_shifted_train.py). This feeds in-sync windows of Split-A
validation clips to such a head twice: from the cache, and from the re-encoded unshifted audio (mms_0, the
same pass as the shifted audio). It reports how often the head predicts an offset within 1 frame of the
truth, with the stored shifted windows for reference. argv: WORK, checkpoint path.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_sfhead import WIN, build_head
from articsync.sfhead import MAX_LAG

W, ckp = Path(sys.argv[1]), Path(sys.argv[2])
ck = torch.load(ckp, map_location="cpu")
cfg = ck["cfg"]; head = build_head(cfg); head.load_state_dict(ck["state"]); head.eval()
torch.set_num_threads(4)
A3 = W / "articsync_v3"
df = pd.read_csv(A3 / "manifests/train_split_a.csv", dtype=str)
df = df[df["split"] == "val"]

V, A, K, SRC = [], [], [], []
n = 0
for r in df.itertuples():
    cdir = (W / "factorsync/articsync_feats/mt") if r.cache_dir == "mt" else (A3 / "feats" / r.cache_dir)
    sp = A3 / "feats_shift/mms" / r.cache_dir / f"{r.uid}.npz"
    if not (cdir / f"{r.uid}.npz").exists() or not sp.exists():
        continue
    zs = np.load(sp)
    if "mms_0" not in zs.files:
        continue
    z = np.load(cdir / f"{r.uid}.npz")
    v = np.concatenate(([z["mvsr_clean"]] if cfg["lips"] == "both" else []) + [z["vtp_clean"]], axis=1).astype(np.float32)
    T = min(len(v), len(z["mms"]), len(zs["mms_0"]))
    if T < WIN + 10:
        continue
    s = (T - WIN) // 2
    for src, a, k in [("cache k=0", z["mms"], 0), ("same-pass k=0", zs["mms_0"], 0)] + \
                     [("same-pass shifted", zs[f], int(f[4:])) for f in zs.files if f != "mms_0"][:2]:
        V.append(v[s:s + WIN]); A.append(a[s:s + WIN].astype(np.float32)); K.append(k); SRC.append(src)
    n += 1
    if n >= 200:
        break
print(f"{n} validation clips", flush=True)
V, A, K, SRC = np.stack(V), np.stack(A), np.array(K), np.array(SRC)
P = []
with torch.no_grad():
    for i in range(0, len(V), 128):
        lg = head(torch.from_numpy(V[i:i + 128]), torch.from_numpy(A[i:i + 128]))
        P.append(lg[:, : 2 * MAX_LAG + 1].argmax(-1).numpy() - MAX_LAG)
P = np.concatenate(P)
for src in ("cache k=0", "same-pass k=0", "same-pass shifted"):
    m = SRC == src
    print(f"{src:18s} n={m.sum():4d}  pred within 1 of truth: {(np.abs(P[m] - K[m]) <= 1).mean():.2f}  "
          f"pred within 1 of 0: {(np.abs(P[m]) <= 1).mean():.2f}", flush=True)
