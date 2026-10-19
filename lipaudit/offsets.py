"""Judge-agnostic tests on embedding sequences.

Convention: lag d means video embedding i is paired with audio embedding i + d.
syncnet_python's "AV offset" equals -d.

Why shifting works as ground truth: if we delay the audio by k frames, the correct lag moves
from d_native to d_native - k. A judge is right on a window if its best lag lands within
+-1 frame of that. The clip is compared with itself, so face, lighting and camera cancel out.
"""

import numpy as np


def lag_curve(v, a, v_start, width, a_start, search):
    """Mean distance between v[v_start : v_start+width] and audio starting at a_start + d, for d in [-search, search].

    Returns None if any lag would read outside the audio sequence (strict, so no lag is favoured by padding).
    """
    if a_start - search < 0 or a_start + width + search > len(a) or v_start + width > len(v):
        return None
    vw = v[v_start:v_start + width]
    return np.array([np.linalg.norm(vw - a[a_start + d:a_start + d + width], axis=1).mean()
                     for d in range(-search, search + 1)])


def curve_stats(curve, search):
    """Best lag, confidence (median minus min, as Sync-C) and margin to the best lag outside +-2."""
    best = int(np.argmin(curve))
    far = np.abs(np.arange(len(curve)) - best) > 2
    return best - search, float(np.median(curve) - curve[best]), float(curve[far].min() - curve[best])


def window_starts(n, width, stride):
    return list(range(0, n - width + 1, stride))


def shift_test(v, a, d_native, voiced, widths=(13, 25, 50), shifts=range(-10, 11), search=15, min_voiced=0.6):
    """Offset recovery on short windows of one clip. Yields one row per (width, shift, window)."""
    n = min(len(v), len(a))
    for w in widths:
        for s in window_starts(n, w, w):
            vf = float(voiced[s:s + w + 4].mean())
            if vf < min_voiced:
                continue
            for k in shifts:
                curve = lag_curve(v, a, s, w, s + k, search)
                if curve is None:
                    continue
                pred, conf, margin = curve_stats(curve, search)
                truth = d_native - k
                yield {"width": w, "start": s, "shift": k, "pred": pred, "truth": truth,
                       "correct": int(abs(pred - truth) <= 1), "conf": conf, "margin": margin,
                       "voiced": vf}


def discrimination_pairs(v, a, others, d_native, voiced, rng, width=25, search=15, n_neg=3, min_voiced=0.6):
    """Confidence for the true audio vs audio from other clips (same language), on the same video window."""
    n = min(len(v), len(a))
    for s in window_starts(n, width, width):
        if voiced[s:s + width + 4].mean() < min_voiced:
            continue
        pos = lag_curve(v, a, s, width, s + d_native, search)
        if pos is None:
            continue
        yield {"label": 1, "conf": curve_stats(pos, search)[1], "start": s}
        for _ in range(n_neg):
            oa = others[rng.integers(len(others))]
            lo, hi = search, len(oa) - width - search
            if hi <= lo:
                continue
            neg = lag_curve(v, oa, s, width, int(rng.integers(lo, hi)), search)
            if neg is not None:
                yield {"label": 0, "conf": curve_stats(neg, search)[1], "start": s}
