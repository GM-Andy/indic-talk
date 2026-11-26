"""F4 of research/fix/PREREG_FIX.md: objective x window heads on frozen SyncNet v2 embeddings.

Each arm learns a temporal conv (kernel = window, 1024 -> 256) per stream on English-only clips.
  contrastive: SyncNet loss, y*d^2 + (1-y)*max(m-d,0)^2, one positive and one random-offset
               negative (|k| >= 2) per window; clip confidence = median(curve) - min(curve) (LSE-C form).
  softmax:     cross-entropy over 31 offsets per window, logits = -d / tau (learned tau);
               clip confidence = mean over windows of log p(argmin offset) + log 31.
python fix/train_heads.py --train_feats DIR --eval_feats DIR --eval_scores fix/results/clip_scores.csv
       --swap fix/results/swap_scores.csv --out fix/results/heads.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

VS = 15
W = 2 * VS + 1


class Head(nn.Module):
    def __init__(self, win, d=256):
        super().__init__()
        self.v = nn.Conv1d(1024, d, win)
        self.a = nn.Conv1d(1024, d, win)
        self.log_tau = nn.Parameter(torch.tensor(0.0))

    def forward(self, V, A):  # [T,1024] -> [T-win+1, d]
        return self.v(V.T[None])[0].T, self.a(A.T[None])[0].T


def curves(v, a):
    """d[t,k] = ||v_t - a_{t+k-VS}||, audio zero-padded (as SyncNet)."""
    n = min(len(v), len(a))
    v, a = v[:n], a[:n]
    ap = F.pad(a, (0, 0, VS, VS))
    idx = torch.arange(n)[:, None] + torch.arange(W)[None]
    return torch.linalg.norm(v[:, None] - ap[idx] + 1e-6, dim=-1)


def loss_fn(obj, h, d, rng):
    n = d.shape[0]
    valid = torch.arange(n)
    if obj == "softmax":
        return F.cross_entropy(-d / h.log_tau.exp(), torch.full((n,), VS))
    k = torch.from_numpy(rng.choice(np.r_[np.arange(0, VS - 1), np.arange(VS + 2, W)], n))
    pos, neg = d[valid, VS], d[valid, k]
    return (pos ** 2).mean() + (F.relu(20.0 - neg) ** 2).mean()


def clip_conf(obj, h, d):
    c = d.mean(0)
    k = int(torch.argmin(c))
    if obj == "softmax":
        lp = F.log_softmax(-d / h.log_tau.exp(), dim=1)[:, k].mean()
        return float(lp + np.log(W)), VS - k
    return float(c.median() - c[k]), VS - k


def load_dir(path):
    out = {}
    for f in glob.glob(f"{path}/*.npz"):
        z = np.load(f)
        out[os.path.basename(f)[:-4]] = (torch.from_numpy(z["v"].astype(np.float32)),
                                         torch.from_numpy(z["a"].astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_feats", required=True)
    ap.add_argument("--eval_feats", required=True)
    ap.add_argument("--eval_scores", required=True)
    ap.add_argument("--swap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--wins", default="1,5,9")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    tr = load_dir(a.train_feats)
    ev = load_dir(a.eval_feats)
    s = pd.read_csv(a.eval_scores, dtype={"speaker": str})
    sw = pd.read_csv(a.swap)
    # swap pairs: rebuild audio partner deterministically from same-language pool
    rows = []
    for obj in ["contrastive", "softmax"]:
        for win in [int(x) for x in a.wins.split(",")]:
            for seed in [int(x) for x in a.seeds.split(",")]:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                h = Head(win)
                opt = torch.optim.Adam(h.parameters(), 1e-3)
                keys = sorted(tr)
                for ep in range(a.epochs):
                    tot = 0.0
                    for i in rng.permutation(len(keys)):
                        V, A = tr[keys[i]]
                        v, au = h(V, A)
                        l = loss_fn(obj, h, curves(v, au), rng)
                        opt.zero_grad()
                        l.backward()
                        opt.step()
                        tot += float(l)
                    print(obj, win, seed, ep, round(tot / len(keys), 4), flush=True)
                h.eval()
                with torch.no_grad():
                    prng = np.random.default_rng(100 + seed)
                    for _, r in s.iterrows():
                        V, A = ev[r.uid]
                        v, au = h(V, A)
                        c, off = clip_conf(obj, h, curves(v, au))
                        rows.append(dict(obj=obj, win=win, seed=seed, uid=r.uid, kind="pos", conf=c, off=off))
                        same = s[(s.lang == r.lang) & (s.speaker != r.speaker)].uid.values
                        for u in prng.choice(same, min(5, len(same)), replace=False):
                            v2, a2 = h(V, ev[u][1])
                            c2, _ = clip_conf(obj, h, curves(v2, a2))
                            rows.append(dict(obj=obj, win=win, seed=seed, uid=r.uid, kind="neg", conf=c2, off=np.nan))
                pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
