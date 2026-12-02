"""Identify the 1,321 LRS3 test clips inside a flat dump of LRS3 mp4s by matching audio against mattymchen/lrs3-test.

No public file list of the LRS3 test split survives (the official pages are gone). mattymchen/lrs3-test holds the
1,321 test clips as 96x96 mouth crops with their 16 kHz audio and transcripts, but without clip ids. Each of its
clips is matched to the mp4 with the same frame count (+-1) whose decoded audio correlates best at lag 0 (+-20 ms).
Output: <lrs3>/test_match.csv (idx, label, file, frames, corr) and <lrs3>/test/<file>.mp4 symlinks for matches.
"""

import argparse
import glob
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


_BIN = Path(os.environ.get("WORK", "work")) / "bin"
FFMPEG = str(_BIN / "ffmpeg") if (_BIN / "ffmpeg").exists() else "ffmpeg"
FFPROBE = str(_BIN / "ffprobe") if (_BIN / "ffprobe").exists() else "ffprobe"


def nb_frames(p: str) -> int:
    try:
        out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
                              "-of", "csv=p=0", p], capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.split(",")[0])
    except Exception:
        return -1


def audio16k(p: str, n: int) -> np.ndarray:
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", p, "-ac", "1", "-ar", "16000", "-f", "s16le", "-t",
                          str(n / 16000 + 0.1), "-"], capture_output=True, timeout=60).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32)


N_CMP = 24000  # first 1.5 s
NFFT = 32768


def prep(x: np.ndarray) -> np.ndarray | None:
    x = x[:N_CMP]
    if len(x) < 8000:
        return None
    x = (x - x.mean()) / (x.std() + 1e-6) / np.sqrt(len(x))
    return np.fft.rfft(x, NFFT)


def best_corr(fa: np.ndarray | None, fb: np.ndarray | None, max_lag: int = 320) -> float:
    """Max normalised cross-correlation within +-20 ms (both inputs from prep)."""
    if fa is None or fb is None:
        return -1.0
    r = np.fft.irfft(fa * np.conj(fb), NFFT)
    return float(np.max(np.concatenate([r[: max_lag + 1], r[-max_lag:]])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lrs3", default=os.path.join(os.environ.get("WORK", "work"), "lrs3"))
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    D = Path(a.lrs3)
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(glob.glob(str(D / "roi_*.parquet"))):
        for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["idx", "label", "audio", "video"]):
            for r in b.to_pylist():
                rows.append(dict(idx=r["idx"], label=r["label"].strip(), frames=len(r["video"]),
                                 audio=prep(np.asarray(r["audio"], dtype=np.float32))))
    print("roi clips", len(rows), flush=True)

    idx_p = D / "all_frames.json"
    if idx_p.exists():
        frames = json.load(open(idx_p))
    else:
        files = sorted(glob.glob(str(D / "all/video/*.mp4")))
        with ThreadPoolExecutor(a.threads) as ex:
            frames = dict(zip([os.path.basename(f) for f in files], ex.map(nb_frames, files)))
        json.dump(frames, open(idx_p, "w"))
    by_t = {}
    for fn, t in frames.items():
        by_t.setdefault(t, []).append(fn)
    print("mp4 clips", len(frames), flush=True)

    # Decode each candidate mp4 once and compare it with every roi clip of frame count t-1..t+1.
    rows_by_t = {}
    for k, r in enumerate(rows):
        rows_by_t.setdefault(r["frames"], []).append(k)
    files = [fn for fn, t in frames.items() if any(u in rows_by_t for u in (t - 1, t, t + 1))]
    print("candidate mp4s", len(files), flush=True)
    best = [(-1.0, "", 0) for _ in rows]

    def compare(fn):
        t = frames[fn]
        ks = [k for u in (t - 1, t, t + 1) for k in rows_by_t.get(u, [])]
        b = prep(audio16k(str(D / "all/video" / fn), N_CMP))
        return fn, [(k, best_corr(rows[k]["audio"], b)) for k in ks]

    with ThreadPoolExecutor(a.threads) as ex:
        for i_done, (fn, res) in enumerate(ex.map(compare, files)):
            for k, c in res:
                if c > best[k][0]:
                    best[k] = (c, fn, best[k][2] + 1)
                else:
                    best[k] = (best[k][0], best[k][1], best[k][2] + 1)
            if i_done % 5000 == 0:
                print("compared", i_done, flush=True)
    out = pd.DataFrame([dict(idx=r["idx"], label=r["label"], frames=r["frames"], n_cands=best[k][2],
                             file=best[k][1], corr=best[k][0]) for k, r in enumerate(rows)])
    out.to_csv(D / "test_match.csv", index=False)
    ok = out[out["corr"] >= 0.8]
    print(f"matched {len(ok)}/{len(out)} at corr>=0.8; unique files {ok['file'].nunique()}; "
          f"corr quantiles {out['corr'].quantile([0.01, 0.1, 0.5]).round(3).tolist()}", flush=True)
    (D / "test").mkdir(exist_ok=True)
    for fn in ok["file"]:
        dst = D / "test" / fn
        if not dst.exists():
            os.symlink(D / "all/video" / fn, dst)


if __name__ == "__main__":
    main()
