"""CPU check that train_fix_fast.py gives the same batches, embeddings, losses and gradients as course/train_fix.py.

python speedup/test_train_fast.py --syncnet_dir SN [--tmp DIR]
Makes 4 synthetic 224x224 H.264 crops (8 s, 25 fps) with 16 kHz audio, then:
 1. Clips items with meta (prefix decode, cached MFCC) == items without meta, bit for bit, for 3 epochs.
 2. embed() sliding vs stacked windows, norm run and clip_conv: max |d lip|, |d aud|, |d loss|, |d grad|.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import torch
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_fix_fast as T  # noqa: E402


def make_clip(stem, seed, secs=8):
    rng = np.random.default_rng(seed)
    n = secs * 25
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "224x224",
                          "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", f"{stem}.mp4"],
                         stdin=subprocess.PIPE)
    base = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    for t in range(n):
        f = np.roll(base, t * 3, axis=0).copy()
        f[100:140, 80:150] = int(127 + 120 * np.sin(t / 3.0))      # a "mouth" that opens and closes
        p.stdin.write(f.tobytes())
    p.stdin.close(); p.wait()
    au = (3000 * np.sin(np.arange(secs * 16000) / 16000 * 2 * np.pi * 180) * (1 + np.sin(np.arange(secs * 16000) / 4800))
          + rng.normal(0, 300, secs * 16000)).astype(np.int16)
    wavfile.write(f"{stem}.wav", 16000, au)


def embed64(net, v, m, L):
    """T.embed in float64 (it casts frames with .float(); patch that for the exactness check)."""
    orig = torch.Tensor.float
    torch.Tensor.float = lambda self: self.double()
    try:
        return T.embed(net, v, m.double(), L)
    finally:
        torch.Tensor.float = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syncnet_dir", required=True)
    ap.add_argument("--tmp", default="/tmp/train_fast_test")
    a = ap.parse_args()
    os.makedirs(a.tmp, exist_ok=True)
    stems = [f"{a.tmp}/c{i}" for i in range(4)]
    for i, s in enumerate(stems):
        if not os.path.exists(f"{s}.mp4"):
            make_clip(s, i, secs=6 + i)
    L = 16
    meta = T.clip_meta(stems, f"{a.tmp}/meta.npz", 2)
    meta2 = T.clip_meta(stems, f"{a.tmp}/meta.npz", 2)          # second call reads the cache
    assert all(np.array_equal(meta[s][2], meta2[s][2]) for s in stems)
    old = T.Clips(stems, np.zeros(4), L, seed=3)
    new = T.Clips(stems, np.zeros(4), L, seed=3, meta=meta)
    for ep in range(3):
        old.epoch = new.epoch = ep
        for i in range(len(stems)):
            vo, mo, _ = old[i]
            vn, mn, _ = new[i]
            assert torch.equal(vo, vn) and torch.equal(mo, mn), (ep, i)
    print("1. loader: fast items identical to original items (4 clips x 3 epochs)")

    sys.path.insert(0, a.syncnet_dir)
    from SyncNetModel import S
    v = torch.stack([new[i][0] for i in range(2)])
    m = torch.stack([new[i][1] for i in range(2)])
    for norm, dt in (("run", torch.float32), ("run", torch.float64), ("clip_conv", torch.float32), ("clip_conv", torch.float64)):
        outs = {}
        for sliding in (False, True):
            net = S(num_layers_in_fc_layers=1024)
            sd = torch.load(f"{a.syncnet_dir}/data/syncnet_v2.model", map_location="cpu")
            net.load_state_dict(sd if not hasattr(sd, "state_dict") else sd.state_dict())
            T.CBN.update(T.apply_norm(net, norm))
            net = net.to(dt).eval()
            T.SLIDING = sliding
            lip, aud = T.embed(net, v, m.to(dt), L) if dt == torch.float32 else embed64(net, v, m, L)
            d = T.dist(lip.float(), aud.float(), L)
            loss, _ = T.loss_fn("softmax", d, torch.zeros(2), torch.tensor(0.0), 1.0, np.random.default_rng(0))
            loss.backward()
            g = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
            outs[sliding] = (lip.detach(), aud.detach(), float(loss), g)
        (l0, a0, lo0, g0), (l1, a1, lo1, g1) = outs[False], outs[True]
        print(f"2. embed norm={norm} {str(dt)[6:]}: max|d lip| {float((l0 - l1).abs().max()):.2e} (|lip| ~{float(l0.abs().mean()):.2f}), "
              f"max|d aud| {float((a0 - a1).abs().max()):.2e}, |d loss| {abs(lo0 - lo1):.2e}, "
              f"rel grad diff {float((g0 - g1).norm() / g0.norm()):.2e}")
        tol = 1e-3 if dt == torch.float32 else 1e-9      # fp32: summation-order noise only
        assert float((l0 - l1).abs().max()) < tol and float((g0 - g1).norm() / g0.norm()) < tol
    T.SLIDING = False
    print("OK")


if __name__ == "__main__":
    main()
