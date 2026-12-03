"""Debug: why does an offset-classification head reject most in-sync clips at 1% wrong-speaker acceptance?

On vb2_dev (dev set; clean video), scores each English clip's in-sync audio and 5 wrong-speaker audios (other
English clips' unshifted audio) with a Synchformer-style head, exactly as evaluation does (clip_probs). Prints,
for in-sync and wrong-speaker candidates: the predicted-offset histogram, quantiles of several accept scores,
and the share of in-sync clips each score rejects at the 99th percentile of wrong-speaker scores.
argv: WORK, checkpoint path.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_sfhead import build_head
from articsync.sfhead import MAX_LAG, clip_probs

W, ckp = Path(sys.argv[1]), Path(sys.argv[2])
ck = torch.load(ckp, map_location="cpu")
cfg = ck["cfg"]; head = build_head(cfg); head.load_state_dict(ck["state"]); head.eval()
torch.set_num_threads(8)
fdir = W / "factorsync/articsync_feats/vb2_dev"
df = pd.read_csv(W / "factorsync/manifests/eval_vb2_dev.csv", dtype=str)
df = df[df["lang"] == "en"]
clips = []
for r in df.itertuples():
    fv, fa = fdir / f"{r.uid}__v_null.npz", fdir / f"{r.uid}__aud.npz"
    if fv.exists() and fa.exists():
        zv = np.load(fv)
        v = np.concatenate(([zv["mvsr"]] if cfg["lips"] == "both" else []) + [zv["vtp"]], axis=1).astype(np.float32)
        clips.append((r.uid, r.speaker_id, v, np.load(fa)["mms_0"].astype(np.float32)))
    if len(clips) >= 150:
        break
print(f"{len(clips)} English vb2_dev clips; checkpoint {ckp.name}; best_val {ck.get('best_val')}", flush=True)
rng = np.random.default_rng(0)
P_pos, P_sw = [], []
for i, (uid, spk, v, a) in enumerate(clips):
    don = [j for j in rng.permutation(len(clips)) if clips[j][1] != spk][:5]
    auds = [a] + [clips[j][3] for j in don]
    with torch.no_grad():
        p = clip_probs(head, torch.from_numpy(v), [torch.from_numpy(x) for x in auds]).numpy()
    P_pos.append(p[0]); P_sw.extend(p[1:])
P_pos, P_sw = np.array(P_pos), np.array(P_sw)
M = MAX_LAG
lags = lambda P: P[:, : 2 * M + 1]
for name, P in (("in-sync", P_pos), ("wrong-speaker", P_sw)):
    am = lags(P).argmax(1) - M
    h = np.bincount(am + M, minlength=2 * M + 1)
    print(f"{name:14s} argmax offset share at 0: {np.mean(am == 0):.2f}, |d|<=2: {np.mean(np.abs(am) <= 2):.2f}; "
          f"top offsets {[(int(k) - M, int(c)) for k, c in sorted(enumerate(h), key=lambda x: -x[1])[:5]]}", flush=True)
scores = {
    "near log-odds (|d|<=2, used)": lambda P: np.log(lags(P)[:, M - 2:M + 3].sum(1) + 1e-9) - np.log(1 - lags(P)[:, M - 2:M + 3].sum(1) + 1e-9),
    "p(offset 0)": lambda P: lags(P)[:, M],
    "max prob": lambda P: lags(P).max(1),
    "neg entropy": lambda P: (lags(P) * np.log(lags(P) + 1e-9)).sum(1),
    "p0 / max other": lambda P: np.log(lags(P)[:, M] + 1e-9) - np.log(np.delete(lags(P), M, 1).max(1) + 1e-9),
}
for name, f in scores.items():
    sp, ss = f(P_pos), f(P_sw)
    tau = np.quantile(ss, 0.99)
    print(f"{name:30s} in-sync q10/50/90 {np.quantile(sp, [.1, .5, .9]).round(3)}  wrong-spk q50/90/99 "
          f"{np.quantile(ss, [.5, .9, .99]).round(3)}  FRR@1%FAR {100 * np.mean(sp < tau):.1f}", flush=True)
