"""Predictive sync judge (PJ): shared model, preprocessing and scoring code.

Design note: research/swarm/pj_judge.md. Prereg: research/judge/PREREG_PJ.md.

Inputs per clip (frozen, precomputed):
  v [n, 1024]  SyncNet v2 visual window embeddings (fix/extract.py), window i = frames i..i+4
  a [n, 1024]  SyncNet v2 audio window embeddings (same file), used only by the syncnet_a arm
  m [T, 1024]  MMS (multilingual wav2vec2, 1,100+ languages) layer-15 features at 25 Hz (pj_mms.py)
Two heads, trained on aligned clips only:
  A (cross-modal prediction): lips around t -> Gaussian over the audio latent at t (mean, log var).
    Sync score at offset tau = precision-weighted agreement of the audio latent at t+tau with the
    prediction. Known ideas applied: latent-space prediction with a frozen target (JEPA family,
    data2vec-style teacher), heteroscedastic regression, temporal InfoNCE as an optional term.
  G (normalised Granger / transfer entropy): predict the lip latent at t from past lips only
    (self) and from past lips plus audio around t (cross). Score = 1 - err_cross / err_self,
    the share of the lips' unpredictable motion that the audio explains. Scale free by design.
Per-clip centring (and optional scale normalisation) removes everything constant over the clip
(voice, channel, language identity, articulation size), which cannot carry sync information.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GAP = 5          # Granger: lips used for prediction end 5 windows before t (window t-5 = frames t-5..t-1)
PAST = 8         # Granger: number of past lip windows


# ------------------------------------------------------------------ preprocessing
def prep_stream(x, clip_scale=True, l2=True):
    """[n, d] -> float32, optional row L2 norm, minus clip mean, optional divide by clip RMS."""
    x = np.asarray(x, np.float32)
    if l2:
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    x = x - x.mean(0, keepdims=True)
    if clip_scale:
        x = x / (np.sqrt((x ** 2).sum(1).mean()) + 1e-6)
    return x


class PCAW:
    """PCA whitening fitted on training frames (already clip-centred)."""

    def __init__(self, k=128):
        self.k = k

    def fit(self, X, max_rows=200000, seed=0):
        X = np.asarray(X, np.float64)
        if len(X) > max_rows:
            X = X[np.random.default_rng(seed).choice(len(X), max_rows, replace=False)]
        self.mu = X.mean(0)
        C = np.cov((X - self.mu).T)
        w, V = np.linalg.eigh(C)
        o = np.argsort(w)[::-1][: self.k]
        self.W = (V[:, o] / np.sqrt(np.maximum(w[o], 1e-8))).astype(np.float32)
        self.mu = self.mu.astype(np.float32)
        self.explained = float(w[o].sum() / w.sum())
        return self

    def __call__(self, X):
        return (np.asarray(X, np.float32) - self.mu) @ self.W

    def state(self):
        return {"k": self.k, "mu": self.mu, "W": self.W, "explained": self.explained}

    @classmethod
    def load(cls, s):
        p = cls(int(s["k"])); p.mu, p.W, p.explained = s["mu"], s["W"], float(s["explained"]); return p


# ------------------------------------------------------------------ model
class TCN(nn.Module):
    """Residual 1-D conv stack over time. causal=True uses only past and present inputs."""

    def __init__(self, h, dils=(1, 2, 1), k=5, causal=False, p=0.1):
        super().__init__()
        self.k, self.dils, self.causal = k, dils, causal
        self.convs = nn.ModuleList(nn.Conv1d(h, h, k, dilation=d) for d in dils)
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in dils)
        self.drop = nn.Dropout(p)

    def forward(self, x):                      # x [B, T, h]
        for conv, norm, d in zip(self.convs, self.norms, self.dils):
            pad = (self.k - 1) * d
            y = norm(x).transpose(1, 2)
            y = F.pad(y, (pad, 0) if self.causal else (pad // 2, pad - pad // 2))
            x = x + self.drop(F.gelu(conv(y)).transpose(1, 2))
        return x


class PJ(nn.Module):
    def __init__(self, dv=1024, dy=128, du=128, h=256, lv_clamp=5.0):
        super().__init__()
        self.lv_clamp = lv_clamp
        # head A: lips -> audio latent distribution
        self.a_in = nn.Linear(dv, h); self.a_tcn = TCN(h)
        self.a_mu = nn.Linear(h, dy); self.a_lv = nn.Linear(h, dy)
        self.nce_scale = nn.Parameter(torch.tensor(2.0))
        # head G: past lips (+ audio around t) -> lip latent at t
        self.g_self_in = nn.Linear(du, h); self.g_self = TCN(h, causal=True)
        self.g_aud_in = nn.Linear(dy, h); self.g_aud = TCN(h, dils=(1, 1))     # +-4 windows of audio
        self.g_out_s = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, du))
        self.g_out_c = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, du))

    # A
    def head_a(self, xv):
        z = self.a_tcn(self.a_in(xv))
        return self.a_mu(z), self.a_lv(z).clamp(-self.lv_clamp, self.lv_clamp)

    # G: past context at t is the causal summary at index t-GAP
    def past(self, u):
        c = self.g_self(self.g_self_in(u))                      # c[s] summarises u[s-R..s]
        return F.pad(c, (0, 0, GAP, 0))[:, : u.shape[1]]        # past[t] = c[t-GAP]

    def g_self_pred(self, past):
        return self.g_out_s(past)

    def g_cross_pred(self, past, y):
        return self.g_out_c(torch.cat([past, self.g_aud(self.g_aud_in(y))], -1))


def losses(model, xv, y, u, lam_nce=1.0):
    """xv [B,T,dv], y [B,T,dy], u [B,T,du] (aligned). Returns dict of scalar losses."""
    mu, lv = model.head_a(xv)
    nll = 0.5 * (lv + (y - mu) ** 2 * torch.exp(-lv)).mean()
    out = {"nll": nll}
    if lam_nce > 0:
        prec = torch.exp(-lv)                                    # [B,T,d]
        # d2[b,t,s] = mean_d prec[b,t,d] (y[b,s,d] - mu[b,t,d])^2
        d2 = (torch.einsum("btd,bsd->bts", prec, y ** 2) - 2 * torch.einsum("btd,bsd->bts", prec * mu, y)
              + (prec * mu ** 2).sum(-1, keepdim=True)) / y.shape[-1]
        logits = -F.softplus(model.nce_scale) * d2
        tgt = torch.arange(y.shape[1], device=y.device).expand(y.shape[0], -1)
        out["nce"] = F.cross_entropy(logits.reshape(-1, y.shape[1]), tgt.reshape(-1))
    past = model.past(u)
    lo = GAP + PAST
    out["g_self"] = F.mse_loss(model.g_self_pred(past)[:, lo:], u[:, lo:])
    out["g_cross"] = F.mse_loss(model.g_cross_pred(past, y)[:, lo:], u[:, lo:])
    out["total"] = nll + lam_nce * out.get("nce", 0.0) + out["g_self"] + out["g_cross"]
    return out


# ------------------------------------------------------------------ scoring
def shift_seq(y, tau):
    """y_shift[t] = y[t+tau], zero (missing) outside; returns tensor and valid mask [T]."""
    T = y.shape[0]
    out = torch.zeros_like(y); m = torch.zeros(T, dtype=torch.bool, device=y.device)
    lo, hi = max(0, -tau), min(T, T - tau)
    if hi > lo:
        out[lo:hi] = y[lo + tau: hi + tau]; m[lo:hi] = True
    return out, m


@torch.no_grad()
def clip_state(model, xv, u):
    """Per video clip: head-A prediction and head-G self errors (audio independent)."""
    xv, u = xv[None], u[None]
    mu, lv = model.head_a(xv)
    past = model.past(u)
    es = ((model.g_self_pred(past) - u) ** 2).mean(-1)[0]    # [T]
    return {"mu": mu[0], "prec": torch.exp(-lv[0]), "past": past, "u": u[0], "es": es}


@torch.no_grad()
def curves(model, st, y, taus):
    """For candidate audio latents y [Ty, dy], return A(tau) and G(tau) for each tau in taus.

    A(tau) = -mean_t mean_d prec (y[t+tau] - mu)^2 over valid t (higher = more agreement).
    G(tau) = 1 - sum_t ecross / sum_t eself over valid t >= GAP+PAST.
    """
    T = st["mu"].shape[0]
    y = y[:T] if y.shape[0] >= T else torch.cat([y, torch.zeros(T - y.shape[0], y.shape[1], device=y.device)])
    ys, ms = zip(*(shift_seq(y, t) for t in taus))
    Y = torch.stack(ys); M = torch.stack(ms).float()                      # [K,T,d], [K,T]
    d2 = (st["prec"][None] * (Y - st["mu"][None]) ** 2).mean(-1)          # [K,T]
    A = -(d2 * M).sum(1) / M.sum(1).clamp(min=1)
    P = st["past"].expand(len(taus), -1, -1)
    ec = ((model.g_cross_pred(P, Y) - st["u"][None]) ** 2).mean(-1)       # [K,T]
    Mg = M.clone(); Mg[:, : GAP + PAST] = 0
    G = 1 - (ec * Mg).sum(1) / ((st["es"][None] * Mg).sum(1)).clamp(min=1e-8)
    return A.cpu().numpy(), G.cpu().numpy()


@torch.no_grad()
def curves_batch(model, st, Ys, taus, chunk=24):
    """curves() for many candidate audios Ys (list of [Ty, dy] tensors); returns arrays [K, len(taus)]."""
    T = st["mu"].shape[0]
    fit = lambda y: y[:T] if y.shape[0] >= T else torch.cat([y, torch.zeros(T - y.shape[0], y.shape[1], device=y.device)])
    As, Gs = [], []
    for c in range(0, len(Ys), chunk):
        ys, ms = [], []
        for y in Ys[c:c + chunk]:
            y = fit(y)
            for t in taus:
                a_, m_ = shift_seq(y, t); ys.append(a_); ms.append(m_)
        Y = torch.stack(ys); M = torch.stack(ms).float()
        d2 = (st["prec"][None] * (Y - st["mu"][None]) ** 2).mean(-1)
        A = -(d2 * M).sum(1) / M.sum(1).clamp(min=1)
        ec = ((model.g_cross_pred(st["past"].expand(len(ys), -1, -1), Y) - st["u"][None]) ** 2).mean(-1)
        Mg = M.clone(); Mg[:, : GAP + PAST] = 0
        G = 1 - (ec * Mg).sum(1) / ((st["es"][None] * Mg).sum(1)).clamp(min=1e-8)
        As.append(A.view(-1, len(taus)).cpu()); Gs.append(G.view(-1, len(taus)).cpu())
    return torch.cat(As).numpy(), torch.cat(Gs).numpy()


def syncnet_curves_batch(v, As, taus, dev="cpu"):
    """SyncNet distance curves for one video against many audio embedding arrays -> [K, len(taus)]."""
    v = torch.as_tensor(np.asarray(v, np.float32), device=dev)
    out = np.full((len(As), len(taus)), np.nan)
    for k, a in enumerate(As):
        a = torch.as_tensor(np.asarray(a, np.float32), device=dev)
        n = min(len(v), len(a)); vv, aa = v[:n], a[:n]
        for j, t in enumerate(taus):
            lo, hi = max(0, -t), min(n, n - t)
            if hi > lo:
                out[k, j] = float((vv[lo:hi] - aa[lo + t:hi + t]).norm(dim=1).mean())
    return out


def syncnet_curve(v, a, taus):
    """SyncNet distance curve: mean_t ||v_t - a_{t+tau}|| (raw embeddings, as SyncNetInstance)."""
    v = np.asarray(v, np.float32); a = np.asarray(a, np.float32)
    n = min(len(v), len(a)); v, a = v[:n], a[:n]
    out = []
    for t in taus:
        lo, hi = max(0, -t), min(n, n - t)
        out.append(np.linalg.norm(v[lo:hi] - a[lo + t:hi + t], axis=1).mean() if hi > lo else np.nan)
    return np.array(out)


def in_sync_stat(curve, taus, centre=0, tol=1, higher_better=True):
    """Best value of the curve within +-tol of the nominal offset `centre`."""
    sel = [i for i, t in enumerate(taus) if abs(t - centre) <= tol]
    c = np.asarray(curve)[sel]
    return np.nanmax(c) if higher_better else -np.nanmin(c)


def contrast(curve, taus, centre=0, tol=1, span=15, higher_better=True):
    """LSE-C style: in-sync value minus the median over +-span around centre."""
    c = np.asarray(curve, float) if higher_better else -np.asarray(curve, float)
    s0 = in_sync_stat(c, taus, centre, tol)
    ref = [x for x, t in zip(c, taus) if abs(t - centre) <= span]
    return s0 - np.nanmedian(ref)


def conformal(s, null):
    """Rank p-value of s among null draws (higher s = more in sync) and z against the null."""
    null = np.asarray(null, float); null = null[np.isfinite(null)]
    if not np.isfinite(s) or len(null) < 5:
        return np.nan, np.nan
    p = (1 + (null >= s).sum()) / (1 + len(null))
    z = (s - null.mean()) / (null.std() + 1e-9)
    return p, z


# ------------------------------------------------------------------ vectorised scoring (same outputs, no Python loops over lags)
def _shift_index(T, taus, device):
    S = max(abs(int(t)) for t in taus)
    tt = torch.as_tensor(list(taus), device=device)
    idx = torch.arange(T, device=device)[None] + S + tt[:, None]                 # [nt, T] into the padded sequence
    m = (idx >= S) & (idx < T + S)
    return S, idx, m


@torch.no_grad()
def curves_batch_fast(model, st, Ys, taus, chunk=64):
    """Same as curves_batch, vectorised over lags."""
    T = st["mu"].shape[0]; dev = st["mu"].device; nt = len(taus)
    S, idx, m = _shift_index(T, taus, dev); M = m.float()
    Mg = M.clone(); Mg[:, : GAP + PAST] = 0
    As, Gs = [], []
    for c in range(0, len(Ys), chunk):
        yb = []
        for y in Ys[c:c + chunk]:
            y = y[:T] if y.shape[0] >= T else torch.cat([y, torch.zeros(T - y.shape[0], y.shape[1], device=y.device)])
            yb.append(y)
        Yb = torch.nn.functional.pad(torch.stack(yb), (0, 0, S, S))               # [k, T+2S, d]
        Y = Yb[:, idx] * M[None, :, :, None]                                     # [k, nt, T, d]
        k = Y.shape[0]
        d2 = (st["prec"][None, None] * (Y - st["mu"][None, None]) ** 2).mean(-1)  # [k, nt, T]
        A = -(d2 * M).sum(-1) / M.sum(-1).clamp(min=1)
        Yf = Y.reshape(k * nt, T, -1)
        ec = ((model.g_cross_pred(st["past"].expand(k * nt, -1, -1), Yf) - st["u"][None]) ** 2).mean(-1).view(k, nt, T)
        G = 1 - (ec * Mg).sum(-1) / ((st["es"][None, None] * Mg).sum(-1)).clamp(min=1e-8)
        As.append(A.cpu()); Gs.append(G.cpu())
    return torch.cat(As).numpy(), torch.cat(Gs).numpy()


def syncnet_curves_fast(v, As, taus, dev="cpu", chunk=64):
    """Same as syncnet_curves_batch (mean distance over the overlap at each lag), vectorised."""
    v = torch.as_tensor(np.asarray(v, np.float32), device=dev); nt = len(taus)
    out = np.full((len(As), nt), np.nan)
    by_n = {}
    for k, a in enumerate(As):
        by_n.setdefault(min(len(v), len(a)), []).append(k)
    for n, ks in by_n.items():
        S, idx, m = _shift_index(n, taus, dev); M = m.float(); vv = v[:n]
        for c in range(0, len(ks), chunk):
            kk = ks[c:c + chunk]
            Ab = torch.stack([torch.as_tensor(np.asarray(As[k][:n], np.float32), device=dev) for k in kk])
            Ap = torch.nn.functional.pad(Ab, (0, 0, S, S))[:, idx]                # [k, nt, n, D]
            d = (vv[None, None] - Ap).norm(dim=-1)                                # [k, nt, n]
            cnt = M.sum(-1)
            r = (d * M).sum(-1) / cnt.clamp(min=1)
            r[:, cnt == 0] = float("nan")
            out[kk] = r.cpu().numpy()
    return out
