"""Swap negatives: score each clip's video with its own audio and with other clips' audio.

Run by 22_swap_negatives.sbatch, which extracts the judge code from 08_judges.sbatch into
JUDGE_LIB. Output: RESULTS/swap_negatives.csv with one row per (uid, audio_uid, judge).
Donor audio is cut to the clip's length, or tiled if shorter (donor_ratio = donor/target length).
"""
import csv, hashlib, os
from pathlib import Path

exec(open(os.environ["JUDGE_LIB"]).read())      # defines synch_*, stable_*, syncnet_score, ...

import numpy as np, pandas as pd
from scipy.io import wavfile

V = os.environ.get("VERSION", "r100")
N_SAME, N_CROSS = int(os.environ["N_SAME"]), int(os.environ["N_CROSS"])
LIMIT, SEED = int(os.environ.get("LIMIT", "0")), int(os.environ.get("SEED", "0"))
TMP = Path(os.environ["SWAP_TMP"])
OUTF = Path(os.environ["RESULTS"]) / "swap_negatives.csv"

s = pd.read_csv(os.environ["SAMPLE"])
s = s[[(VER / u / f"{V}.mp4").exists() and (VER / u / f"{V}.wav").exists() for u in s.uid]]
s = s.reset_index(drop=True)
print("clips with", V, ":", len(s), s.groupby("group").size().to_dict(), flush=True)


def pairs(r):
    """Fixed donors per clip: seeded by uid, so reruns and resumes pick the same ones."""
    rng = np.random.default_rng(int(hashlib.md5(f"{SEED}:{r.uid}".encode()).hexdigest()[:8], 16))
    same = s[(s.group == r.group) & (s.uid != r.uid) & (s.speaker_id != r.speaker_id)]
    cross = s[s.group != r.group]
    out = [(r.uid, "pos")]
    out += [(u, "same") for u in rng.choice(same.uid.values, min(N_SAME, len(same)), replace=False)]
    out += [(u, "cross") for u in rng.choice(cross.uid.values, min(N_CROSS, len(cross)), replace=False)]
    return out


def fit_wav(src, n, dst):
    _, a = wavfile.read(src)
    if a.ndim > 1:
        a = a.mean(axis=1).astype(a.dtype)
    ratio = len(a) / max(1, n)
    a = np.tile(a, int(np.ceil(n / max(1, len(a)))))[:n] if len(a) < n else a[:n]
    wavfile.write(dst, 16000, a.astype(np.int16))
    return ratio


cols = ["uid", "lang", "speaker_id", "audio_uid", "audio_lang", "pair", "donor_ratio", "judge",
        "score", "pred_offset", "p_true", "error"]
done = set()
if OUTF.exists():
    prev = pd.read_csv(OUTF, dtype=str, on_bad_lines="skip")
    done = {(a, b, c) for a, b, c, sc in zip(prev.uid, prev.audio_uid, prev.judge, prev.score)
            if str(sc) not in ("", "nan", "None")}
    fo = open(OUTF, "a", newline="")
else:
    fo = open(OUTF, "w", newline=""); csv.writer(fo).writerow(cols)
w = csv.writer(fo)
lang = dict(zip(s.uid, s.group))
JUDGES = [j for j in os.environ.get("JUDGES", "syncnet_v2,stable_syncnet,synchformer").split(",") if j]
TMP.mkdir(parents=True, exist_ok=True)
rows = s if LIMIT <= 0 else s.groupby("group").head(LIMIT)
for n, r in enumerate(rows.itertuples(), 1):
    video, own = VER / r.uid / f"{V}.mp4", VER / r.uid / f"{V}.wav"
    todo = [(u, p) for u, p in pairs(r) if any((r.uid, u, j) not in done for j in JUDGES)]
    if not todo:
        continue
    try:
        frames = read_frames(video)
        sp = stable_prep(frames)
        _, x = wavfile.read(own)
        for au, pair in todo:
            wav = TMP / f"{r.uid}__{au}.wav"
            ratio = fit_wav(VER / au / f"{V}.wav", len(x), wav)
            sy = synch_prep(frames, wav)
            for judge, fn in (
                    ("syncnet_v2", lambda: (lambda c, d, o: (c, o, np.nan))(*syncnet_score(str(video), str(wav)))),
                    ("stable_syncnet", lambda: (*stable_score(sp, wav)[:2], np.nan) if sp else (np.nan,) * 3),
                    ("synchformer", lambda: (lambda q: (q[0], q[1], q[0]))(synch_score(sy, 0)))):
                if judge not in JUDGES or (r.uid, au, judge) in done:
                    continue
                try:
                    score, pred, pt = fn()
                    err = "" if np.isfinite(score) else "no score"
                except Exception as e:
                    score, pred, pt, err = np.nan, np.nan, np.nan, f"{type(e).__name__}: {e}"[:100]
                    torch.cuda.empty_cache()
                f = lambda v, k: f"{v:.{k}g}" if np.isfinite(v) else ""
                w.writerow([r.uid, r.group, r.speaker_id, au, lang[au], pair, f"{ratio:.3f}", judge,
                            f(score, 6), f(pred, 4), f(pt, 6), err])
                done.add((r.uid, au, judge))
            fo.flush()
            wav.unlink(missing_ok=True)
    except Exception as e:
        print("clip failed:", r.uid, type(e).__name__, e, flush=True)
        torch.cuda.empty_cache()
    if n % 50 == 0:
        os.fsync(fo.fileno())
        print(f"[checkpoint] {n}/{len(rows)} clips", flush=True)
fo.close()
print("done; rows:", sum(1 for _ in open(OUTF)) - 1, flush=True)
print(f"peak GPU memory (torch): {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved", flush=True)
