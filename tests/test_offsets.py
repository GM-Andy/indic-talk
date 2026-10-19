"""Checks the lag convention and the stats on synthetic embeddings, where the true lag is known."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipaudit import offsets, stats, syncnet_judge  # noqa: E402


def synthetic(n=150, dim=32, lag=3, noise=0.05, seed=0):
    """Audio embedding i + lag equals video embedding i, plus noise."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n + 40, dim)).astype(np.float32)
    v = a[20 + lag:20 + lag + n] + noise * rng.normal(size=(n, dim)).astype(np.float32)
    return v, a[20:20 + n]


def test_standard_scores_lag_sign():
    v, a = synthetic(lag=3)
    offset, conf, dist = syncnet_judge.standard_scores(v, a)
    assert -offset == 3 and conf > 0


def test_shift_test_recovers_every_shift():
    v, a = synthetic(lag=2, n=200)
    rows = list(offsets.shift_test(v, a, 2, np.ones(220, bool), widths=(25,)))
    assert rows and all(r["correct"] for r in rows)
    assert {r["shift"] for r in rows} == set(range(-10, 11))


def test_noise_lowers_accuracy():
    v, a = synthetic(lag=0, n=200, noise=30.0)
    rows = list(offsets.shift_test(v, a, 0, np.ones(220, bool), widths=(13,)))
    assert np.mean([r["correct"] for r in rows]) < 0.9


def test_discrimination_separates_true_audio():
    v, a = synthetic(lag=1, n=200)
    others = [synthetic(lag=1, n=200, seed=s)[1] for s in (1, 2, 3)]
    rows = list(offsets.discrimination_pairs(v, a, others, 1, np.ones(220, bool), np.random.default_rng(0)))
    pos = [r["conf"] for r in rows if r["label"] == 1]
    neg = [r["conf"] for r in rows if r["label"] == 0]
    assert stats.auc(pos, neg) > 0.95


def test_auc_ties():
    assert stats.auc([1, 1], [1, 1]) == 0.5
    assert stats.auc([2, 3], [0, 1]) == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
