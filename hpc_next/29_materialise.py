"""CPU: write the stream edits and swap negatives as clip versions, so the six extra judges
(20_more_judges.py, which reads VERSIONS_DIR/<uid>/<version>.mp4 + .wav) score exactly the
inputs the three core judges saw in 24_streams and 22_swap_negatives.
Prereg: research/backlog/PREREG_STREAMS.md and research/backlog/PLAN.md (judge matrix).

usage: python 29_materialise.py   (env below)
  SRC_VERSIONS  source versions dir (WORK/versions)     OUT_VERSIONS  output dir
  SAMPLE        judge_sample.csv                          CONDS  edit list (default: all 27)
  SHARD i/k over clips, SEED 0, N_SAME 3, N_CROSS 1 (22_swap_negatives donors), N_SWAP 1 (24 donors)
Writes OUT/<uid>/<cond>.{mp4,wav}, OUT/<uid>/<cond>_swap.{mp4,wav} (24's donor with the same edit),
OUT/<uid>/swap{k}.{mp4,wav} (22's donors, k = 0..N_SAME+N_CROSS-1). Unchanged streams are symlinks.
Also OUT/manifest_<shard>.csv: uid, version, audio_uid, pair, cond. Resumable (existing files kept).
"""
import csv, hashlib, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_edits import AUDIO, VIDEO, DOSE_NEW, write_mp4, seed_of   # noqa: E402

SRC, OUT = Path(os.environ["SRC_VERSIONS"]), Path(os.environ["OUT_VERSIONS"])
V, SEED = "r100", int(os.environ.get("SEED", "0"))
N_SAME, N_CROSS, N_SWAP = (int(os.environ.get(k, d)) for k, d in (("N_SAME", "3"), ("N_CROSS", "1"), ("N_SWAP", "1")))
CONDS = [c for c in os.environ.get("CONDS", ",".join(c for c in list(AUDIO) + list(VIDEO) if c not in DOSE_NEW)).split(",") if c]
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))

s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
s = s[[(SRC / u / f"{V}.mp4").exists() and (SRC / u / f"{V}.wav").exists() for u in s.uid]].reset_index(drop=True)
s["speaker_id"] = s.speaker_id.astype(str)


def pairs22(r):
    """Exactly 22_swap_negatives.pairs (same seed rule, same pools), so donors match."""
    rng = np.random.default_rng(int(hashlib.md5(f"{SEED}:{r.uid}".encode()).hexdigest()[:8], 16))
    same = s[(s.group == r.group) & (s.uid != r.uid) & (s.speaker_id != r.speaker_id)]
    cross = s[s.group != r.group]
    out = [(u, "same") for u in rng.choice(same.uid.values, min(N_SAME, len(same)), replace=False)]
    return out + [(u, "cross") for u in rng.choice(cross.uid.values, min(N_CROSS, len(cross)), replace=False)]


def donor24(r):
    rng = np.random.default_rng(seed_of("donor", r.uid))
    pool = s[(s.group == r.group) & (s.speaker_id != r.speaker_id)].uid.values
    return list(rng.choice(pool, min(N_SWAP, len(pool)), replace=False))


def wav(u):
    x = wavfile.read(SRC / u / f"{V}.wav")[1]
    return x.mean(axis=1).astype(np.int16) if x.ndim > 1 else x


def fit(x, n):
    return np.tile(x, int(np.ceil(n / max(1, len(x)))))[:n]


def link(src, dst):
    if not dst.exists():
        dst.symlink_to(Path(src).resolve())


def read_frames(p):
    import cv2
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


rows, n_err = [], 0
for i, r in enumerate(s.iloc[si::sk].itertuples(), 1):
    d = OUT / r.uid; d.mkdir(parents=True, exist_ok=True)
    own = wav(r.uid); n = len(own)
    try:
        for k, (au, pair) in enumerate(pairs22(r)):
            link(SRC / r.uid / f"{V}.mp4", d / f"swap{k}.mp4")
            if not (d / f"swap{k}.wav").exists():
                wavfile.write(d / f"swap{k}.wav", 16000, fit(wav(au), n).astype(np.int16))
            rows.append((r.uid, f"swap{k}", au, pair, "none"))
        donor = donor24(r)[0]
        dx = fit(wav(donor), n)
        frames = None
        for c in CONDS:
            for ver, x, au, pair in ((c, own, r.uid, "pos"), (f"{c}_swap", dx, donor, "swap")):
                mp4, wv = d / f"{ver}.mp4", d / f"{ver}.wav"
                try:
                    if c in AUDIO:
                        link(SRC / r.uid / f"{V}.mp4", mp4)
                        if not wv.exists():
                            wavfile.write(wv, 16000, AUDIO[c](x, au).astype(np.int16))
                    else:
                        if pair == "pos" and not mp4.exists():
                            frames = frames or read_frames(SRC / r.uid / f"{V}.mp4")
                            fn, crf = VIDEO[c]
                            write_mp4(fn(frames, r.uid), d / f"{ver}.tmp.mp4", crf)
                            os.replace(d / f"{ver}.tmp.mp4", mp4)
                        if pair == "swap":
                            link(d / f"{c}.mp4", mp4)
                        if not wv.exists():
                            if pair == "pos":
                                link(SRC / r.uid / f"{V}.wav", wv)
                            else:
                                wavfile.write(wv, 16000, x.astype(np.int16))
                    rows.append((r.uid, ver, au, pair, c))
                except Exception as e:
                    n_err += 1
                    print("failed:", r.uid, ver, type(e).__name__, str(e)[:100], flush=True)
    except Exception as e:
        n_err += 1
        print("clip failed:", r.uid, type(e).__name__, str(e)[:100], flush=True)
    if i % 25 == 0:
        print(f"[{i}] clips done", flush=True)
with open(OUT / f"manifest_{si}of{sk}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["uid", "version", "audio_uid", "pair", "cond"]); w.writerows(rows)
print("versions written:", len(rows), "errors:", n_err, flush=True)
