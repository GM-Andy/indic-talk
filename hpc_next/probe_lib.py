"""Shared code for the swarm internals sweep (research/swarm/internals/PREREG_SWEEP.md).

Three pieces:
  1. Layer taps: forward hooks on the conv towers of a two-tower judge. In 'record' mode every
     tapped layer's output [B, C, ...] is pooled over all non-channel axes to one vector per
     window [B, C]. In 'edit' mode one tapped layer's output is replaced by f(x) before the rest
     of the tower runs, so any edit is causal for everything downstream of that layer.
  2. Channel-space edits (applied at every position of every window of that layer):
       steer(x, d, beta)          x + beta d                       (move along a unit direction)
       erase(x, U, mu)            x - U U^T (x - mu)               (orthogonal projection onto the
                                                                     complement of span(U), centred
                                                                     on the English mean mu)
     The erase is a plain rank-k orthogonal projection (the textbook idea behind INLP / LEACE
     without LEACE's whitening). We call it that, not a new method.
  3. Torch versions of the two judge scoring rules (lse_euclid, lse_cos in internals_lib), so the
     thousands of re-scores in the intervention pass run on the GPU. test_probe_lib.py checks
     them against the numpy originals.
"""
import numpy as np
import torch
import torch.nn as nn

PRIM = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm,
        nn.LayerNorm, nn.Dropout, nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.AvgPool2d, nn.AvgPool3d,
        nn.AdaptiveAvgPool2d, nn.Identity, nn.Linear, nn.Upsample)
ACT = (nn.ReLU, nn.SiLU, nn.GELU, nn.LeakyReLU, nn.Tanh, nn.ELU, nn.PReLU)


def pick_layers(roots, maxl=6):
    """roots: list of (prefix, module). Returns [(name, module)] in forward order.
    Candidates: activations that sit directly in an nn.Sequential, and composite blocks (anything
    with parameters that is not a primitive) that are children of a Sequential or ModuleList.
    Only outermost candidates are kept. If more than maxl, keep maxl evenly spaced, always the last."""
    out = []
    for pre, root in roots:
        chosen = []
        parents = {n: m for n, m in root.named_modules()}
        for n, m in root.named_modules():
            if not n or any(n.startswith(c + ".") for c in chosen):
                continue
            par = parents.get(n.rsplit(".", 1)[0] if "." in n else "", root)
            if not isinstance(par, (nn.Sequential, nn.ModuleList)):
                continue
            is_act = isinstance(m, ACT)
            is_block = (not isinstance(m, PRIM + ACT)) and any(True for _ in m.parameters()) \
                and not isinstance(m, (nn.Sequential, nn.ModuleList))
            if is_act or is_block:
                chosen.append(n)
        if isinstance(root, nn.Sequential) and len(root) and str(len(root) - 1) not in chosen:
            chosen.append(str(len(root) - 1))       # the root's own output (e.g. the final fc embedding)
        out += [(f"{pre}.{n}", parents[n]) for n in chosen]
        if not chosen:                         # a root with no inner structure: tap its output
            out.append((pre, root))
    if len(out) > maxl:
        idx = sorted(set(np.linspace(0, len(out) - 1, maxl).round().astype(int).tolist()))
        out = [out[i] for i in idx]
    return out


def pool(x):
    """[B, C, ...] -> [B, C] mean over every axis after the channel axis."""
    return x.float().mean(dim=tuple(range(2, x.dim()))) if x.dim() > 2 else x.float()


class Taps:
    """with Taps(layers) as t: run the tower; t.rec[name] is a list of [B, C] chunks.
    t.edit = (name, fn) makes the hook return fn(output) for that layer only."""

    def __init__(self, layers):
        self.layers, self.rec, self.edit, self.hits, self.h = layers, {}, None, {}, []

    def _hook(self, name):
        def f(mod, inp, out):
            if not torch.is_tensor(out):
                return None
            self.hits[name] = self.hits.get(name, 0) + 1
            if self.edit is not None and self.edit[0] == name:
                out = self.edit[1](out)
            if self.record:
                self.rec.setdefault(name, []).append(pool(out).detach().cpu())
            return out
        return f

    def __enter__(self):
        self.record = True
        self.h = [m.register_forward_hook(self._hook(n)) for n, m in self.layers]
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()
        self.h = []

    def take(self):
        r = {k: torch.cat(v).numpy() for k, v in self.rec.items()}
        self.rec = {}
        return r


def steer_fn(d, beta):
    d = torch.as_tensor(d, dtype=torch.float32)

    def f(x):
        shape = [1, -1] + [1] * (x.dim() - 2)
        return (x.float() + beta * d.to(x.device).view(shape)).to(x.dtype)
    return f


def erase_fn(U, mu):
    """U: [C, k] orthonormal columns; mu: [C]."""
    U = torch.as_tensor(U, dtype=torch.float32); mu = torch.as_tensor(mu, dtype=torch.float32)

    def f(x):
        xf = x.float().movedim(1, -1)                       # [..., C]
        Ud, md = U.to(x.device), mu.to(x.device)
        xf = xf - ((xf - md) @ Ud) @ Ud.T
        return xf.movedim(-1, 1).to(x.dtype)
    return f


def orth(M):
    q, _ = np.linalg.qr(np.asarray(M, np.float64))
    return q.astype(np.float32)


# ---------------- torch scoring rules (match internals_lib.lse_euclid / lse_cos) ----------------
def t_lse_euclid(v, a, vs=15):
    T = min(len(v), len(a)); v, a = v[:T].double(), a[:T].double()
    z = torch.zeros(vs, a.shape[1], dtype=a.dtype, device=a.device)
    ap = torch.cat([z, a, z])
    idx = torch.arange(T, device=a.device)[:, None] + torch.arange(2 * vs + 1, device=a.device)[None]
    d = torch.sqrt(((v[:, None, :] - ap[idx] + 1e-6) ** 2).sum(2))
    c = d.mean(0).cpu().numpy()                 # numpy median: torch.median picks the lower middle
    return float(np.median(c) - c.min())


def t_lse_cos(v, a, vs=15):
    N = min(len(v), len(a)); v, a = v[:N].double(), a[:N].double()
    if N - 2 * vs < 8:
        return float("nan")
    i = torch.arange(vs, N - vs, device=v.device)
    curve = torch.stack([(1 - (v[i] * a[i + d]).sum(1)).mean() for d in range(-vs, vs + 1)])
    c = curve.cpu().numpy()
    return float(np.median(c) - c.min())


# ---------------- probes and statistics (CPU) ----------------
def grouped_folds(groups, k=5, seed=0):
    u = np.unique(groups); rng = np.random.default_rng(seed); rng.shuffle(u)
    fold = {g: i % k for i, g in enumerate(u)}
    f = np.array([fold[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def probe_cv(X, y, groups, kind="reg", pca=64, alpha=10.0, k=5, seed=0):
    """Speaker-grouped k-fold linear probe. reg: out-of-fold R^2. clf: out-of-fold AUC.
    PCA and scaling are fit inside each training fold."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y, groups = X[ok], y[ok], groups[ok]
    if len(np.unique(groups)) < k or len(y) < 20 or (kind == "clf" and len(np.unique(y)) < 2):
        return np.nan
    pred = np.full(len(y), np.nan)
    for tr, te in grouped_folds(groups, k, seed):
        if kind == "clf" and len(np.unique(y[tr])) < 2:
            continue
        nc = int(min(pca, X.shape[1], len(tr) - 1))
        est = Ridge(alpha=alpha) if kind == "reg" else LogisticRegression(C=1.0 / alpha, max_iter=2000)
        m = make_pipeline(StandardScaler(), PCA(nc, random_state=0), est).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te]) if kind == "reg" else m.predict_proba(X[te])[:, 1]
    g = np.isfinite(pred)
    if g.sum() < 10:
        return np.nan
    if kind == "reg":
        return float(r2_score(y[g], pred[g]))
    return float(roc_auc_score(y[g], pred[g])) if len(np.unique(y[g])) == 2 else np.nan


def speaker_permute(y, groups, seed=0):
    """Control task: shuffle labels at the speaker level (each speaker gets another speaker's
    label mean plus its own within-speaker deviations), so any probe gain over this is not
    explained by speaker identity alone."""
    rng = np.random.default_rng(seed)
    u = np.unique(groups); means = {g: np.nanmean(y[groups == g]) for g in u}
    perm = dict(zip(u, rng.permutation(u)))
    return np.array([means[perm[g]] + (yy - means[g]) for yy, g in zip(y, groups)])


def headline_keep(sample, root=None):
    """Drop clips the 577-clip headline drops (ASD 'not_talking' or face rate < 0.6). Same rule as
    internals_lib.headline_keep on branch project-thread-xksqrg (copied here because that branch is
    not merged). NO_EXCL=1 disables it."""
    import os
    from pathlib import Path
    import pandas as pd
    if os.environ.get("NO_EXCL") == "1":
        return sample
    r = Path(root or os.environ.get("EXCL_DIR", Path(__file__).resolve().parent / "results_hpc"))
    drop = set()
    if (r / "asd.csv").exists():
        a = pd.read_csv(r / "asd.csv", dtype={"uid": str}); drop |= set(a[a.label_ai == "not_talking"].uid)
    if (r / "preprocess.csv").exists():
        q = pd.read_csv(r / "preprocess.csv", dtype={"uid": str}); drop |= set(q[q.face_rate < 0.6].uid)
    out = sample[~sample.uid.isin(drop)].copy()
    print(f"headline exclusions: dropped {len(sample) - len(out)} of {len(sample)} clips", flush=True)
    return out


def erase_split_fn(U, mu, part):
    """Rank-k erase applied to one part of a [B, C, N] token set (N = time/tokens):
    part="static": only the token-mean component along U is set to mu's (a uniform shift);
    part="dynamic": only the deviations from the token mean along U are removed."""
    U = torch.as_tensor(U, dtype=torch.float32); mu = torch.as_tensor(mu, dtype=torch.float32)

    def f(x):
        xf = x.float().movedim(1, -1)                       # [B, N, C]
        Ud, md = U.to(x.device), mu.to(x.device)
        m = xf.mean(dim=-2, keepdim=True)
        if part == "static":
            xf = xf - ((m - md) @ Ud) @ Ud.T
        else:
            xf = xf - ((xf - m) @ Ud) @ Ud.T
        return xf.movedim(-1, 1).to(x.dtype)
    return f
