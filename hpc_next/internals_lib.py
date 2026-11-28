"""Shared code for the judge-internals study (research/internals/PREREG_INTERNALS.md).

Score geometry for any judge that scores a lag curve over per-window embeddings.

Euclidean judges (SyncNet v2, LSE-C). With per-clip means mu_v, mu_a and residuals dv, da,
    mean_t ||v_t - a_{t+tau}||^2 = S + sv^2 + sa^2 - 2 C(tau)          (exact on the overlap)
    S = ||mu_v - mu_a||^2 (static offset), sv^2 = mean ||dv||^2 (visual dynamic energy),
    sa^2 likewise, C(tau) = mean_t dv_t . da_{t+tau} (dynamic cross-covariance).
  Only C depends on tau, so the curve depth (confidence) is set by C, compressed by sqrt(D),
  D = S + sv^2 + sa^2. C = sv * sa * rho(tau), rho = normalised cross-correlation of residuals.
Cosine judges (StableSyncNet, Wav2Lip expert, AV-HuBERT): unit vectors, so
    mean_t (1 - v_t . a_{t+tau}) = 1 - mu_v . mu_a - C(tau),  sv^2 = 1 - ||mu_v||^2 exactly.
  Here sv is the spread of the embedding on the sphere (1 - anisotropy within the clip).
So for both families confidence factors into: visual dynamic energy x audio dynamic energy x
evidence quality kappa = rho(tau*) - median_tau rho(tau) (x 1/sqrt(D) for Euclidean). The
interventions below set one factor at a time to the English level and rescore with the
judge's exact rule, so each factor's share of the en-ja gap is measured, not assumed.
"""
import numpy as np

VS = 15


# ---------------- exact judge scoring rules ----------------
def lse_euclid(v, a, vs=VS):
    """SyncNet calc_pdist (zero-padded audio, vshift vs) -> conf, dmin, offset, curve."""
    T = min(len(v), len(a)); v, a = v[:T].astype(np.float64), a[:T].astype(np.float64)
    ap = np.concatenate([np.zeros((vs, a.shape[1])), a, np.zeros((vs, a.shape[1]))])
    idx = np.arange(T)[:, None] + np.arange(2 * vs + 1)[None]
    d = np.sqrt(((v[:, None, :] - ap[idx] + 1e-6) ** 2).sum(2))
    curve = d.mean(0); k = int(np.argmin(curve))
    return float(np.median(curve) - curve[k]), float(curve[k]), vs - k, curve


def lse_cos(v, a, vs=VS):
    """08_judges StableSyncNet rule: windows i in [vs, N - vs), dist 1 - v_i . a_{i+d}."""
    N = min(len(v), len(a)); v, a = v[:N].astype(np.float64), a[:N].astype(np.float64)
    if N - 2 * vs < 8:
        return np.nan, np.nan, np.nan, None
    i = np.arange(vs, N - vs)
    curve = np.array([(1 - (v[i] * a[i + d]).sum(1)).mean() for d in range(-vs, vs + 1)])
    k = int(np.argmin(curve))
    return float(np.median(curve) - curve[k]), float(curve[k]), vs - k, curve


def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def score(v, a, metric):
    return (lse_euclid if metric == "euclid" else lse_cos)(v, a)[0]


# ---------------- decomposition ----------------
def xcorr(dv, da, vs=VS):
    """C(tau) = mean_t dv_t . da_{t+tau} over the overlap, tau = -vs..vs.
    Index k of the result matches index k of the lse curves (offset = vs - k)."""
    T = len(dv); out = []
    for tau in range(-vs, vs + 1):
        if tau >= 0:
            x, y = dv[:T - tau], da[tau:]
        else:
            x, y = dv[-tau:], da[:T + tau]
        out.append(float((x * y).sum(1).mean()) if len(x) else np.nan)
    return np.array(out)


def _acf(x, L=15):
    den = (x * x).sum(1).mean() + 1e-12
    return [float((x[:-k] * x[k:]).sum(1).mean() / den) for k in range(1, L + 1)]


def decompose(v, a):
    """Per-clip factors (works for unit or raw embeddings)."""
    T = min(len(v), len(a)); v, a = v[:T].astype(np.float64), a[:T].astype(np.float64)
    mv, ma = v.mean(0), a.mean(0); dv, da = v - mv, a - ma
    sv = float(np.sqrt((dv ** 2).sum(1).mean())); sa = float(np.sqrt((da ** 2).sum(1).mean()))
    C = xcorr(dv, da); rho = C / (sv * sa + 1e-12); k = int(np.nanargmax(C))
    acv, aca = _acf(dv), _acf(da)
    hw = lambda r: next((i + 1 for i, q in enumerate(r) if q < 0.5), 16)
    sev = np.linalg.svd(dv, compute_uv=False) ** 2; sea = np.linalg.svd(da, compute_uv=False) ** 2
    return dict(S=float(((mv - ma) ** 2).sum()), sv=sv, sa=sa, kappa=float(rho[k] - np.nanmedian(rho)),
                rho_peak=float(rho[k]), off_xc=VS - k, D=float(((mv - ma) ** 2).sum()) + sv ** 2 + sa ** 2,
                mu_v=float(np.linalg.norm(mv)), mu_a=float(np.linalg.norm(ma)),
                cos_mu=float(mv @ ma / (np.linalg.norm(mv) * np.linalg.norm(ma) + 1e-12)),
                hw_v=hw(acv), hw_a=hw(aca), r1_v=acv[0], r1_a=aca[0],
                pr_v=float(sev.sum() ** 2 / (sev ** 2).sum()), pr_a=float(sea.sum() ** 2 / (sea ** 2).sum()),
                dyn_frac_v=sv ** 2 / (sv ** 2 + float(mv @ mv)), dyn_frac_a=sa ** 2 / (sa ** 2 + float(ma @ ma)))


# ---------------- embedding-space interventions ----------------
def intervene(v, a, mode, metric, ref):
    """Return the judge's exact score after one factor is set to the reference (English) level.
    ref: dict with sv, sa (English medians), mu_v, mu_a (English mean vectors, optional).
    Modes:
      raw          the judge as is
      centre       remove the static offset S (Euclidean only; cosine depth does not depend on it)
      gain_v       visual residual energy set to the English median
      gain_a       audio residual energy set to the English median
      gain_va      both
      gain_rand    control: visual residual scaled by a random English-like factor (ref['rand'])
      ncc          evidence only: normalised cross-correlation contrast (energy free by construction)
      static_en    replace the clip's static means with the English mean vectors (identity patching)
    """
    T = min(len(v), len(a)); v, a = v[:T].astype(np.float64), a[:T].astype(np.float64)
    mv, ma = v.mean(0), a.mean(0); dv, da = v - mv, a - ma
    sv = np.sqrt((dv ** 2).sum(1).mean()) + 1e-12; sa = np.sqrt((da ** 2).sum(1).mean()) + 1e-12
    fix = (lambda x: unit(x)) if metric == "cos" else (lambda x: x)
    if mode == "raw":
        return score(v, a, metric)
    if mode == "ncc":
        r = xcorr(dv, da) / (sv * sa); return float(np.nanmax(r) - np.nanmedian(r))
    if mode == "centre":
        return score(dv, da, metric) if metric == "euclid" else score(v, a, metric)
    if mode == "gain_v":
        return score(fix(mv + dv * ref["sv"] / sv), a, metric)
    if mode == "gain_a":
        return score(v, fix(ma + da * ref["sa"] / sa), metric)
    if mode == "gain_va":
        return score(fix(mv + dv * ref["sv"] / sv), fix(ma + da * ref["sa"] / sa), metric)
    if mode == "gain_rand":
        return score(fix(mv + dv * ref["rand"]), a, metric)
    if mode == "static_en":
        return score(fix(ref["mu_v"] + dv), fix(ref["mu_a"] + da), metric)
    raise ValueError(mode)


MODES = ["raw", "centre", "gain_v", "gain_a", "gain_va", "gain_rand", "ncc", "static_en"]


# ---------------- pixel-space motion gain (input intervention) ----------------
def motion_gain(crops, alpha, k=9, lower=True):
    """x' = L + alpha (x - L), L = k-frame moving average per pixel. alpha scales the fast
    (articulatory) part of the motion and keeps the slow part (head pose, lighting). The mask is
    the lower half of the 224 crop with a 16 px feather, so eyes and forehead are untouched.
    alpha = 1 returns the input exactly; alpha = 0 freezes fast mouth motion (visual null)."""
    from scipy.ndimage import uniform_filter1d
    x = crops.astype(np.float32)
    if alpha == 1:
        return crops
    L = uniform_filter1d(x, size=k, axis=0, mode="nearest")
    H = x.shape[1]
    m = np.zeros((H, 1, 1), np.float32)
    if lower:
        r = np.arange(H); m[:, 0, 0] = np.clip((r - (H // 2 - 16)) / 16.0, 0, 1)
    else:
        m[:] = 1
    y = x + m * (alpha - 1.0) * (x - L)
    return np.clip(y, 0, 255).astype(np.uint8)


# ---------------- layerwise information ceiling (ridge CCA) ----------------
def ridge_cca(X, Y, k=8, lam=0.1):
    def wh(Z):
        C = np.cov(Z.T); C = C + lam * np.trace(C) / Z.shape[1] * np.eye(Z.shape[1])
        w, V = np.linalg.eigh(C); return V @ np.diag(w ** -0.5) @ V.T
    Wx, Wy = wh(X), wh(Y)
    U, s, Vt = np.linalg.svd(Wx @ (X.T @ Y / len(X)) @ Wy)
    return Wx @ U[:, :k], Wy @ Vt[:k].T


def cca_clip_kappa(x, y, A, B, k=8):
    zx, zy = x @ A, y @ B
    zx = zx / (zx.std(0) + 1e-9); zy = zy / (zy.std(0) + 1e-9)
    C = xcorr(zx, zy) / k
    return float(np.nanmax(C) - np.nanmedian(C)), float(C[VS])


# ---------------- statistics ----------------
def boot(df, stat, B=2000, seed=0):
    """Speaker bootstrap within language: (estimate, lo, hi)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    groups = {l: [x for _, x in d.groupby("speaker")] for l, d in df.groupby("lang")}
    est = stat(df); bs = []
    for _ in range(B):
        parts = []
        for xs in groups.values():
            parts += [xs[i] for i in rng.integers(0, len(xs), len(xs))]
        bs.append(stat(pd.concat(parts)))
    bs = np.array(bs, float); bs = bs[np.isfinite(bs)]
    return (float(est), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) else (float(est), np.nan, np.nan)


def gap(col, l2="ja"):
    """(mean en - mean l2) / SD en."""
    def f(d):
        en, o = d.loc[d.lang == "en", col], d.loc[d.lang == l2, col]
        return float((en.mean() - o.mean()) / en.std())
    return f


def rej10(col, l2="ja"):
    def f(d):
        cut = np.nanpercentile(d.loc[d.lang == "en", col], 10)
        return float((d.loc[d.lang == l2, col] < cut).mean())
    return f


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


# ---------------- headline exclusions ----------------
def headline_keep(sample, root=None):
    """Drop clips the 577-clip headline drops (ASD 'not_talking' or face rate < 0.6), using
    results_hpc/asd.csv and results_hpc/preprocess.csv next to this file. Returns the filtered frame."""
    import os
    from pathlib import Path
    import pandas as pd
    r = Path(root or os.environ.get("EXCL_DIR", Path(__file__).resolve().parent / "results_hpc"))
    drop = set()
    if (r / "asd.csv").exists():
        a = pd.read_csv(r / "asd.csv", dtype={"uid": str}); drop |= set(a[a.label_ai == "not_talking"].uid)
    if (r / "preprocess.csv").exists():
        q = pd.read_csv(r / "preprocess.csv", dtype={"uid": str}); drop |= set(q[q.face_rate < 0.6].uid)
    out = sample[~sample.uid.isin(drop)]
    print(f"headline exclusions: dropped {len(sample) - len(out)} of {len(sample)} clips ({len(drop)} on the exclusion list)", flush=True)
    return out
