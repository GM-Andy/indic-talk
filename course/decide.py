"""Centrepiece 1: the sync judge as a sequential decision-maker (research/course/PREREG_COURSE.md).

Frozen SyncNet v2 per-window embeddings (0.2 s windows, 25 per second).
1. Evidence model e(v_t, a_s): small MLP on [v*a, (v-a)^2] (standardised) -> logit that window t
   of the video and window s of the audio come from the same clip at the same time. Trained on
   English training clips only (fix/train_feats), positives at the clip's own best lag
   (estimated from the clip-level distance curve, as the stock judge does), negatives from
   other speakers' audio. Calibrated logit = per-window log-likelihood ratio (balanced classes).
2. Deciders on the 577 study clips (true pair vs swapped audio):
   - fixed budget: mixture log-likelihood over lags -15..15 after N windows (N = 5, 10, 25, 50, ...),
     threshold set so 10% of English true pairs are rejected -> rejection per language vs N.
   - SPRT (Wald 1945): read windows in order, stop when the mixture LLR leaves [B, A]
     (A = log((1-b)/a), B = log(b/(1-a))); truncated at the clip end. Errors and windows used
     per language.
   - PonderNet-style learned halting (Banino 2021): a GRU reads per-window LLR vectors over lags,
     emits p(halt) and p(matched) per step; trained on English training pairs with the PonderNet
     loss (expected BCE under the halting distribution + KL to a geometric prior). Steps used and
     accuracy per language.
Evidence rate per language: mean per-window LLR at the best lag on true pairs (nats per second).
Seeds 0, 1, 2 for every trained part. Outputs: OUT/*.csv, OUT/summary.json.
Usage: python decide.py --train DIR(npz + extract_log) --eval DIR(npz) --sample sample_used.csv --out OUT
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--eval", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--exclude", default="", help="judge_sample.csv (speakers to drop from training)")
ap.add_argument("--manifest", default="", help="training manifest with uid, speaker")
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--stride", type=int, default=5, help="read every k-th window (5 = non-overlapping 0.2 s windows)")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
torch.set_num_threads(max(1, os.cpu_count() or 1))
VS, FPS = 15, 25
LAGS = np.arange(-VS, VS + 1)


def load_dir(d, keys, limit=0):
    out = {}
    fs = sorted(glob.glob(f"{d}/*.npz"))
    if limit:
        fs = fs[:limit]
    for f in fs:
        z = np.load(f)
        if all(k in z for k in keys):
            out[os.path.basename(f)[:-4].replace("__r100", "")] = {k: z[k].astype(np.float32) for k in keys}
    return out


def best_lag(v, a):
    T = min(len(v), len(a))
    c = []
    for k in LAGS:
        i = np.arange(max(0, -k), min(T, T - k))
        c.append(np.linalg.norm(v[i] - a[i + k], axis=1).mean())
    c = np.array(c)
    return int(LAGS[c.argmin()]), float(np.median(c) - c.min())


# ---------------------------------------------------------------- data
TR = load_dir(A.train, ["v", "a"], A.limit)
if A.manifest and A.exclude:
    man = pd.read_csv(A.manifest, dtype=str)
    ex = pd.read_csv(A.exclude, dtype=str)
    bad = set(ex.speaker_id.dropna().str.replace(r"\.0$", "", regex=True))
    spk_of = dict(zip(man.uid, man.speaker.str.replace(r"\.0$", "", regex=True)))
    TR = {u: x for u, x in TR.items() if spk_of.get(u, u) not in bad}
    spk = {u: spk_of.get(u, u) for u in TR}
else:
    spk = {u: u for u in TR}
lag = {}
for u, x in TR.items():
    k, conf = best_lag(x["v"], x["a"])
    if conf > 3:  # keep clips the stock judge can align (in-sync speech with a clear dip)
        lag[u] = k
TRU = sorted(lag)
print(f"training clips {len(TR)}, with a clear lag {len(TRU)}", flush=True)
EV = load_dir(A.eval, ["v", "a", "a_swap"])
S = pd.read_csv(A.sample, dtype={"uid": str, "speaker": str})
S = S[S.uid.isin(EV) & (S.calib == 0)].reset_index(drop=True)
print("eval clips (evaluation half)", len(S), S.lang.value_counts().to_dict(), flush=True)

allv = np.concatenate([TR[u]["v"] for u in TRU[:300]]); alla = np.concatenate([TR[u]["a"] for u in TRU[:300]])
MU_V, SD_V = allv.mean(0), allv.std(0) + 1e-6
MU_A, SD_A = alla.mean(0), alla.std(0) + 1e-6


def feats(v, a):
    v = (v - MU_V) / SD_V; a = (a - MU_A) / SD_A
    return np.concatenate([v * a, (v - a) ** 2], 1)


class Evid(nn.Module):
    def __init__(self, d=2048, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x)[..., 0]


def pairs(uids, rng, n_per=24):
    X, Y = [], []
    for u in uids:
        v, a, k = TR[u]["v"], TR[u]["a"], lag[u]
        T = min(len(v), len(a))
        t = rng.integers(max(0, -k), min(T, T - k), n_per)
        X.append(feats(v[t], a[t + k])); Y.append(np.ones(n_per))
        q = TRU[rng.integers(len(TRU))]
        while spk[q] == spk[u]:
            q = TRU[rng.integers(len(TRU))]
        aq = TR[q]["a"]
        s = rng.integers(0, len(aq), n_per)
        X.append(feats(v[t], aq[s])); Y.append(np.zeros(n_per))
        # hard negatives: same clip, wrong lag (|shift| >= 3 windows)
        sh = rng.choice(np.r_[np.arange(-VS, -2), np.arange(3, VS + 1)], n_per // 2)
        t2 = t[:n_per // 2]; s2 = np.clip(t2 + k + sh, 0, T - 1)
        X.append(feats(v[t2], a[s2])); Y.append(np.zeros(n_per // 2))
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y)).float()


def train_evid(seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    sp = np.array(sorted(set(spk[u] for u in TRU)))
    val_sp = set(np.random.default_rng(0).choice(sp, max(1, len(sp) // 20), replace=False))
    tr = [u for u in TRU if spk[u] not in val_sp]; va = [u for u in TRU if spk[u] in val_sp]
    m = Evid(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    Xv, Yv = pairs(va, np.random.default_rng(99))
    for ep in range(A.epochs):
        X, Y = pairs(tr, rng)
        perm = torch.randperm(len(X))
        m.train()
        for i in range(0, len(X), 512):
            b = perm[i:i + 512]
            loss = F.binary_cross_entropy_with_logits(m(X[b]), Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            lv = F.binary_cross_entropy_with_logits(m(Xv), Yv).item()
        print(f"evid seed {seed} epoch {ep} val loss {lv:.4f}", flush=True)
    return m, lv, va


@torch.no_grad()
def llr_matrix(m, v, a):
    """L[t, j] = per-window LLR of video window t vs audio window t + LAGS[j] (nan outside)."""
    T = min(len(v), len(a)); L = np.full((T, len(LAGS)), np.nan, np.float32)
    for j, k in enumerate(LAGS):
        i = np.arange(max(0, -k), min(T, T - k))
        L[i, j] = m(torch.from_numpy(feats(v[i], a[i + k]))).numpy()
    return L


def mix_curve(L):
    """Mixture LLR after n windows, uniform prior over lags: log mean_j exp(sum_{t<n} L[t,j])."""
    C = np.nancumsum(np.nan_to_num(L, nan=0.0), 0)
    mx = C.max(1, keepdims=True)
    return (mx[:, 0] + np.log(np.exp(C - mx).mean(1)))


class Ponder(nn.Module):
    def __init__(self, d=len(LAGS), h=64):
        super().__init__()
        self.inp = nn.Linear(d + 1, h); self.gru = nn.GRUCell(h, h)
        self.halt = nn.Linear(h, 1); self.dec = nn.Linear(h, 1)

    def forward(self, Ls):  # Ls [B, T, J] (nan -> 0, plus a mask channel)
        B, T, J = Ls.shape
        h = torch.zeros(B, self.gru.hidden_size)
        hs, ys = [], []
        for t in range(T):
            x = Ls[:, t]
            x = torch.cat([torch.nan_to_num(x).clamp(-20, 20) / 5, torch.isnan(x).float().mean(1, keepdim=True)], 1)
            h = self.gru(F.gelu(self.inp(x)), h)
            hs.append(torch.sigmoid(self.halt(h))[:, 0]); ys.append(self.dec(h)[:, 0])
        lam, y = torch.stack(hs, 1), torch.stack(ys, 1)
        lam = torch.cat([lam[:, :-1], torch.ones_like(lam[:, :1])], 1)  # must halt at the end
        surv = torch.cumprod(torch.cat([torch.ones_like(lam[:, :1]), 1 - lam[:, :-1]], 1), 1)
        return lam * surv, y  # p(halt at t), decision logit at t


def ponder_loss(p, y, target, lam_p=0.05, beta=0.01):
    T = p.shape[1]
    bce = F.binary_cross_entropy_with_logits(y, target[:, None].expand_as(y), reduction="none")
    prior = lam_p * (1 - lam_p) ** torch.arange(T, dtype=torch.float32); prior = prior / prior.sum()
    kl = (p * (torch.log(p + 1e-9) - torch.log(prior[None] + 1e-9))).sum(1).mean()
    return (p * bce).sum(1).mean() + beta * kl


def train_ponder(m_e, seed, tau, T=40):
    rng = np.random.default_rng(seed + 100); torch.manual_seed(seed)
    seqs, tg = [], []
    for u in TRU:
        v, a = TR[u]["v"], TR[u]["a"]
        q = TRU[rng.integers(len(TRU))]
        while spk[q] == spk[u]:
            q = TRU[rng.integers(len(TRU))]
        for aa, y in ((a, 1.0), (TR[q]["a"], 0.0)):
            L = (llr_matrix(m_e, v, aa)[::A.stride] / tau)[:T]
            if len(L) < T:
                L = np.pad(L, ((0, T - len(L)), (0, 0)), constant_values=np.nan)
            seqs.append(L); tg.append(y)
    X = torch.from_numpy(np.stack(seqs)); Y = torch.tensor(tg)
    pm = Ponder(); opt = torch.optim.AdamW(pm.parameters(), 3e-3)
    for ep in range(8):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            p, y = pm(X[b]); loss = ponder_loss(p, y, Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"ponder seed {seed} epoch {ep} loss {loss.item():.4f}", flush=True)
    return pm.eval()


# ---------------------------------------------------------------- run
BUDGETS = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50]  # in read windows (x stride / 25 s)
rows_fix, rows_sprt, rows_pon, rows_rate, summ = [], [], [], [], {}
for seed in [int(s) for s in A.seeds.split(",")]:
    m_e, vl, va = train_evid(seed); m_e.eval()
    # temperature: windows are correlated, so the summed LLR overstates the evidence. Fit one
    # scalar tau on held-out English training speakers so that sigmoid(mix_N / tau) at N = 5
    # (1 s) is calibrated for true vs swapped audio. tau is applied to every per-window LLR.
    vr = np.random.default_rng(7); vals, labs = [], []
    for u in va:
        q = TRU[vr.integers(len(TRU))]
        for aa, y in ((TR[u]["a"], 1.0), (TR[q]["a"], 0.0)):
            c = mix_curve(llr_matrix(m_e, TR[u]["v"], aa)[::A.stride])
            vals.append(c[min(5, len(c)) - 1]); labs.append(y)
    vals, labs = torch.tensor(vals), torch.tensor(labs)
    lt = torch.zeros(1, requires_grad=True); o = torch.optim.Adam([lt], 0.05)
    for _ in range(500):
        l = F.binary_cross_entropy_with_logits(vals / lt.exp(), labs); o.zero_grad(); l.backward(); o.step()
    TAU = float(lt.exp()); summ[f"tau_s{seed}"] = TAU
    print(f"seed {seed}: tau {TAU:.2f}", flush=True)
    curves = {}
    for r in S.itertuples():
        x = EV[r.uid]
        Lt = llr_matrix(m_e, x["v"], x["a"])[::A.stride] / TAU
        Ls = llr_matrix(m_e, x["v"], x["a_swap"])[::A.stride] / TAU
        curves[r.uid] = (mix_curve(Lt), mix_curve(Ls), Lt, Ls)
        j = int(np.nanargmax(np.nansum(Lt, 0)))
        rows_rate.append(dict(seed=seed, uid=r.uid, lang=r.lang, speaker=r.speaker,
                              rate_true=float(np.nanmean(Lt[:, j])) * FPS / A.stride,
                              rate_swap=float(np.nanmean(Ls[:, j])) * FPS / A.stride, n=len(Lt)))
    # fixed budget
    for N in BUDGETS:
        sc = {u: (c[0][min(N, len(c[0])) - 1], c[1][min(N, len(c[1])) - 1]) for u, c in curves.items()}
        for r in S.itertuples():
            rows_fix.append(dict(seed=seed, N=N, uid=r.uid, lang=r.lang, speaker=r.speaker,
                                 score=sc[r.uid][0], score_swap=sc[r.uid][1]))
    # SPRT at three error targets
    for alpha in (0.01, 0.05, 0.1):
        Ath, Bth = np.log((1 - alpha) / alpha), np.log(alpha / (1 - alpha))
        for r in S.itertuples():
            for pair, c in (("true", curves[r.uid][0]), ("swap", curves[r.uid][1])):
                hit = np.where((c >= Ath) | (c <= Bth))[0]
                n = int(hit[0]) + 1 if len(hit) else len(c)
                dec = (c[n - 1] >= Ath) if len(hit) else (c[-1] > 0)
                rows_sprt.append(dict(seed=seed, alpha=alpha, uid=r.uid, lang=r.lang, speaker=r.speaker, pair=pair,
                                      windows=n, accept=bool(dec), truncated=not len(hit)))
    # learned halting
    pm = train_ponder(m_e, seed, TAU)
    with torch.no_grad():
        for r in S.itertuples():
            for pair, L in (("true", curves[r.uid][2]), ("swap", curves[r.uid][3])):
                p, y = pm(torch.from_numpy(L[None]))
                p, y = p[0].numpy(), torch.sigmoid(y[0]).numpy()
                rows_pon.append(dict(seed=seed, uid=r.uid, lang=r.lang, speaker=r.speaker, pair=pair,
                                     exp_windows=float((p * (np.arange(len(p)) + 1)).sum()),
                                     p_match=float((p * y).sum())))
    summ[f"evid_val_loss_s{seed}"] = vl
for name, rows in (("fixed_budget", rows_fix), ("sprt", rows_sprt), ("ponder", rows_pon), ("evidence_rate", rows_rate)):
    pd.DataFrame(rows).to_csv(f"{A.out}/{name}.csv", index=False)
json.dump(dict(summ, n_train=len(TRU), n_eval=len(S)), open(f"{A.out}/summary.json", "w"), indent=1)
print("done", flush=True)
