"""Equivalence and speed check: hpc_next/syncnet_kaggle_bridge.syncnet_score (old) vs speedup/fast_judges.syncnet_score.

python speedup/bench_syncnet.py --videos a.mp4,b.mp4 [--manifest csv with uid --versions_dir DIR --version r100 --limit 20]
Each video is scored with its own wav (same stem) at audio shifts 0, -5, +5 frames by both versions.
Prints max |dLSE-C|, offset agreement, and seconds per clip for each. Needs SYNCNET_PY_DIR.
Writes OUT (default speedup_syncnet.csv) when --out is given.
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "hpc_next")]
import fast_judges  # noqa: E402
import syncnet_kaggle_bridge as old  # noqa: E402
import torch  # noqa: E402


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--versions_dir", default="")
    ap.add_argument("--version", default="r100")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--shifts", default="0,-5,5")
    ap.add_argument("--tmp", default="/tmp")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    pairs = []
    if a.videos:
        for v in a.videos.split(","):
            pairs.append((v, os.path.splitext(v)[0] + ".wav"))
    if a.manifest:
        import pandas as pd
        uids = pd.read_csv(a.manifest, dtype=str).uid.drop_duplicates().head(a.limit)
        for u in uids:
            v, w = f"{a.versions_dir}/{u}/{a.version}.mp4", f"{a.versions_dir}/{u}/{a.version}.wav"
            if os.path.exists(v) and os.path.exists(w):
                pairs.append((v, w))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    shifts = [int(s) for s in a.shifts.split(",")]
    rows, t_old, t_new = [], 0.0, 0.0
    # warm-up both (model load, cudnn autotune) on the first clip so timing is steady state
    old.syncnet_score(*pairs[0]); fast_judges.syncnet_score(*pairs[0])
    old._IM_FEAT_CACHE.clear(); fast_judges._LIP_CACHE.clear()
    for v, w in pairs:
        _, x = wavfile.read(w)
        for k in shifts:
            sw = f"{a.tmp}/bench_{os.getpid()}_{k}.wav"
            y = np.zeros_like(x); n = int(round(k * 16000 / 25))
            if n >= 0:
                y[n:] = x[:len(x) - n]
            else:
                y[:n] = x[-n:]
            wavfile.write(sw, 16000, y)
            sync(dev); t = time.time(); co, do, oo = old.syncnet_score(v, sw); sync(dev); t_old += time.time() - t
            sync(dev); t = time.time(); cn, dn, on = fast_judges.syncnet_score(v, sw); sync(dev); t_new += time.time() - t
            rows.append(dict(video=v, shift=k, conf_old=co, conf_new=cn, dist_old=do, dist_new=dn, off_old=oo, off_new=on))
            os.remove(sw)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d.to_string(index=False))
    print(f"\nclips {len(pairs)} x shifts {len(shifts)} on {dev}")
    print(f"max |dLSE-C| {np.abs(d.conf_old - d.conf_new).max():.2e}  max |dLSE-D| {np.abs(d.dist_old - d.dist_new).max():.2e}  "
          f"offsets equal {int((d.off_old == d.off_new).sum())}/{len(d)}")
    print(f"seconds per clip (all shifts): old {t_old / len(pairs):.2f}  new {t_new / len(pairs):.2f}  speed-up {t_old / max(t_new, 1e-9):.1f}x")
    if a.out:
        d.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
