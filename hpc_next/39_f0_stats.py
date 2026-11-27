"""CPU: per-clip voice statistics of the in-sync r100 audio, for the matched-comparison test (PLAN: E2/E3).
usage: python 39_f0_stats.py SAMPLE VERSIONS_DIR OUT.csv [VERSION=r100] [SHARD=0/1]
Per clip: median F0 (Hz) and F0 spread (SD in semitones) over voiced frames (pyworld dio + stonemask, 10 ms),
voiced share, median F0 in semitones re 100 Hz, RMS dB, syllable-rate proxy (peaks of the 4-8 Hz energy envelope
per second). Needs pyworld (hpcq/login/streams_setup.sh puts it on PYTHONPATH).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyworld as pw
from scipy import signal
from scipy.io import wavfile
S, VD, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
V = sys.argv[4] if len(sys.argv) > 4 else "r100"
si, sk = (int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0/1").split("/"))
s = pd.read_csv(S, dtype={"uid": str}).iloc[si::sk]
rows = []
for r in s.itertuples():
    f = VD / r.uid / f"{V}.wav"
    if not f.exists():
        continue
    sr, x = wavfile.read(f); x = x.mean(1) if x.ndim > 1 else x; x = x.astype(np.float64) / 32768
    f0, t = pw.dio(x, sr, frame_period=10.0); f0 = pw.stonemask(x, f0, t, sr)
    v = f0[f0 > 0]
    st = 12 * np.log2(v / 100.0) if len(v) > 20 else np.array([np.nan])
    env = np.abs(signal.hilbert(x))
    e = signal.resample_poly(env, 1, sr // 100)                      # 100 Hz envelope
    bb, aa = signal.butter(2, [4, 8], "band", fs=100); e = signal.filtfilt(bb, aa, e)
    pk = signal.find_peaks(e, height=e.std() * 0.5, distance=8)[0]
    rows.append(dict(uid=r.uid, f0_med_hz=float(np.median(v)) if len(v) > 20 else np.nan, f0_med_st=float(np.nanmedian(st)),
                     f0_sd_st=float(np.nanstd(st)), voiced=float((f0 > 0).mean()),
                     rms_db=float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)), syl_rate=len(pk) / (len(x) / sr)))
pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.4f"); print(len(rows), "clips ->", OUT)
