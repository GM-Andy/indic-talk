"""Confidence definitions computed from saved SyncNet embeddings (CPU).

All functions take video embeddings V [Tv,D] and audio embeddings A [Ta,D] (frame rate 25 Hz,
one embedding per 5-frame window) and return a distance curve over offsets -vshift..vshift that
matches SyncNetInstance.calc_pdist + mean over frames.
"""
import numpy as np

VSHIFT = 15


def dist_curve(V, A, vshift=VSHIFT):
    """Official SyncNet curve: mean over frames of ||v_i - a_{i+k}||, audio zero-padded at the ends."""
    V = V.astype(np.float32)
    A = A.astype(np.float32)
    n = min(len(V), len(A))
    V, A = V[:n], A[:n]
    Ap = np.pad(A, ((vshift, vshift), (0, 0)))
    W = 2 * vshift + 1
    # d[i,k] = ||V[i] - Ap[i+k]|| (torch pairwise_distance adds eps=1e-6 to the difference)
    idx = np.arange(n)[:, None] + np.arange(W)[None]
    d = np.linalg.norm(V[:, None, :] - Ap[idx] + 1e-6, axis=-1)
    return d.mean(0), d


def lse(curve, vshift=VSHIFT):
    """Official LSE-C (median - min), LSE-D (min) and offset (vshift - argmin, in frames)."""
    k = int(np.argmin(curve))
    return float(np.median(curve) - curve[k]), float(curve[k]), vshift - k


def curve_z(curve):
    """Dip depth in units of the curve's own robust spread: (median - min) / MAD."""
    med = np.median(curve)
    mad = np.median(np.abs(curve - med)) + 1e-6
    return float((med - curve.min()) / mad)


def cohort_z(conf_true, conf_imp):
    """Video-conditional Z-norm: (conf with own audio - mean over impostor audios) / sd."""
    conf_imp = np.asarray(conf_imp, np.float64)
    return float((conf_true - conf_imp.mean()) / (conf_imp.std(ddof=1) + 1e-6))
