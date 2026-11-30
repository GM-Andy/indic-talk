"""Fit closed-form ArticSync-CCA (MultiVSR + MMS) strictly on Split-A clean English clips on CPU."""

import os
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_split_a_only
from articsync.features import delta_rms_f32
from articsync.scoring import fast_auc


def fit_cca_weights(X: np.ndarray, Y: np.ndarray, reg: float = 0.05, dim: int = 128):
    """Regularized closed-form Canonical Correlation Analysis via whitening + SVD."""
    N = X.shape[0]
    xm = X.mean(axis=0, keepdims=True)
    ym = Y.mean(axis=0, keepdims=True)
    Xc = X - xm
    Yc = Y - ym

    Sxx = (Xc.T @ Xc) / N + reg * np.eye(X.shape[1], dtype=np.float64)
    Syy = (Yc.T @ Yc) / N + reg * np.eye(Y.shape[1], dtype=np.float64)
    Sxy = (Xc.T @ Yc) / N

    ex, vx = np.linalg.eigh(Sxx)
    ey, vy = np.linalg.eigh(Syy)
    inv_sqrt_x = vx @ np.diag(1.0 / np.sqrt(np.maximum(ex, 1e-6))) @ vx.T
    inv_sqrt_y = vy @ np.diag(1.0 / np.sqrt(np.maximum(ey, 1e-6))) @ vy.T

    M_mat = inv_sqrt_x @ Sxy @ inv_sqrt_y
    U, svals, Vt = np.linalg.svd(M_mat, full_matrices=False)
    Wx = inv_sqrt_x @ U[:, :dim]
    Wy = inv_sqrt_y @ Vt[:dim, :].T
    # Match unit scaling per canonical direction
    return dict(Wx=Wx.astype(np.float32), Wy=Wy.astype(np.float32), xm=xm.astype(np.float32), ym=ym.astype(np.float32), svals=svals[:dim].astype(np.float32))


def project_and_l2norm(X: np.ndarray, mu: np.ndarray, W: np.ndarray) -> np.ndarray:
    Z = (X - mu) @ W
    return Z / (np.linalg.norm(Z, axis=-1, keepdims=True) + 1e-6)


def score_cca_clip(zv: np.ndarray, a_list: list[np.ndarray], max_lag: int = 15, scale: float = 20.0, tau_null: float = 0.25):
    M = max_lag
    out_logodds, out_loc2, out_off = [], [], []
    d_grid = np.arange(-M, M + 1)
    in_m = np.abs(d_grid) <= 2
    out_m = np.abs(d_grid) >= 4
    for a in a_list:
        T = min(len(zv), len(a))
        Tq = T - 2 * M
        q = zv[M : T - M]
        curve = np.array([(q * a[M + d : M + d + Tq]).sum(axis=-1).mean() for d in range(-M, M + 1)], dtype=np.float32)
        x = curve * scale
        l_in = float(np.log(np.sum(np.exp(x[in_m] - x[in_m].max()))) + x[in_m].max())
        cands = np.append(x[out_m], scale * tau_null)
        mx = cands.max()
        l_out = float(np.log(np.sum(np.exp(cands - mx))) + mx)
        out_logodds.append(l_in - l_out)
        out_loc2.append(float(curve[M - 2 : M + 3].max()))
        out_off.append(float(np.argmax(curve) - M))
    return np.array(out_logodds), np.array(out_loc2), np.array(out_off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"), help="Root holding clips/, feats/ and software/ (see data/README.md)")
    ap.add_argument("--out", default="")
    ap.add_argument("--max_clips", type=int, default=1200)
    args = ap.parse_args()

    wdir = Path(args.work)
    out_p = Path(args.out) if args.out else (wdir / "articsync_v3/checkpoints/ArticSync-CCA.npz")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(wdir / "articsync_v3/manifests/train_split_a.csv", dtype=str)
    assert_split_a_only(df["speaker_id"].unique(), "fit_cca")
    en_df = df[(df["lang"] == "en") & (df["split"] == "train")].head(args.max_clips)

    t0 = time.time()
    xs, ys = [], []
    for r in en_df.itertuples():
        cdir = (wdir / "factorsync/articsync_feats/mt") if r.cache_dir == "mt" else (wdir / "articsync_v3/feats" / r.cache_dir)
        fp = cdir / f"{r.uid}.npz"
        if not fp.exists():
            continue
        z = np.load(fp)
        T = min(len(z["mvsr_clean"]), len(z["mms"]))
        xs.append(delta_rms_f32(z["mvsr_clean"][:T])[::2])
        ys.append(delta_rms_f32(z["mms"][:T])[::2])

    X = np.concatenate(xs, axis=0).astype(np.float64)
    Y = np.concatenate(ys, axis=0).astype(np.float64)
    t_fit = time.time()
    cca = fit_cca_weights(X, Y, reg=0.05, dim=128)
    print(f"Fit ArticSync-CCA on {len(xs)} EN clips ({len(X)} frames) in {time.time()-t_fit:.2f}s (total {time.time()-t0:.2f}s)", flush=True)
    np.savez(str(out_p), **cca)
    print(f"Saved CCA weights -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
