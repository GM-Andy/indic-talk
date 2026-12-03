"""Debug: does a Synchformer-style head find offsets on evaluation clips the way it does in training?
(a) Split-A validation clips, training-style windows (feature slicing). (b) Split-B1 clips, feature slicing of
the in-sync audio. (c) Split-B1 clips, the waveform-shifted audio candidates evaluation uses."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_sfhead import build_head, load_pools, WIN
from articsync.sfhead import MAX_LAG

W = Path(sys.argv[1]); arm = sys.argv[2] if len(sys.argv) > 2 else "SF-ML"
ck = torch.load(W / f"articsync_v3/checkpoints/{arm}_s0.pt", map_location="cpu")
cfg = ck["cfg"]; head = build_head(cfg); head.load_state_dict(ck["state"]); head.eval()
torch.set_num_threads(4)
rng = np.random.default_rng(0)

def pred(v, a):
    with torch.no_grad():
        lg = head(torch.from_numpy(np.stack(v)).float(), torch.from_numpy(np.stack(a)).float())
    return lg[:, : 2 * MAX_LAG + 1].argmax(-1).numpy() - MAX_LAG

pools = load_pools(W, cfg["lips"], cfg["speech"])
vs, as_, ks = [], [], []
for lg in ("en", "ja", "hi"):
    for c in pools["val"][lg][:20]:
        T = c["T"]
        for k in (0, 5, -5):
            s = 20
            if T - WIN - 20 < 0: continue
            vs.append(c["v_clean"][s:s + WIN]); as_.append(c["a"][s - k:s - k + WIN]); ks.append(k)
p = pred(vs, as_); ks = np.array(ks)
for k in (0, 5, -5): print(f"(a) val k={k:+d}: mean pred {p[ks==k].mean():+.2f}, within 1: {(np.abs(p[ks==k]-k)<=1).mean():.2f}")

A3 = W / "articsync_v3"; df = pd.read_csv(A3 / "manifests/test_vb2_split_b1.csv", dtype=str).head(60)
vb, ab, kb, vc, ac, kc = [], [], [], [], [], []
for r in df.itertuples():
    fv, fa = A3 / f"feats/vb2_b1/{r.uid}__v_null.npz", A3 / f"feats/vb2_b1/{r.uid}__aud.npz"
    if not fv.exists() or not fa.exists(): continue
    zv, za = np.load(fv), np.load(fa)
    v = np.concatenate(([zv["mvsr"]] if cfg["use_mvsr"] else []) + [zv["vtp"]], axis=1).astype(np.float32)
    T = min(len(v), len(za["mms_0"]))
    s = 20
    if T - WIN - 20 < 0: continue
    for k in (0, 5, -5):
        vb.append(v[s:s + WIN]); ab.append(za["mms_0"][s - k:s - k + WIN]); kb.append(k)
        vc.append(v[s:s + WIN]); ac.append(za[f"mms_{k}"][s:s + WIN]); kc.append(k)
for tag, V, A, K in (("(b) B1 slice", vb, ab, kb), ("(c) B1 wave-shift", vc, ac, kc)):
    p = pred(V, A); K = np.array(K)
    for k in (0, 5, -5): print(f"{tag} k={k:+d}: n={int((K==k).sum())} mean pred {p[K==k].mean():+.2f}, within 1: {(np.abs(p[K==k]-k)<=1).mean():.2f}")
