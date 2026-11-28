"""Stream perturbations (prereg: research/backlog/PREREG_STREAMS.md).

Each in-sync r100 clip is scored by the three judges after a perturbation of ONE stream that
keeps the timing: audio-only edits (pitch, formants, F0 contour, vocoding, band limits, noise,
gain) leave the video untouched; video-only edits (resolution, blur, compression, frame rate,
colour, flip, brightness, jitter) leave the audio untouched. Each clip is also scored against
one same-language, other-speaker donor audio with the same edit (swap negative), so every
condition reports both the en-ja confidence gap and how much sync information is left.

Run by 24_streams.sbatch, which extracts the judge code from 08_judges.sbatch into JUDGE_LIB.
Env: CONDS (comma list, default all), SHARD (i/k over clips), LIMIT (clips per language, 0 = all),
N_SWAP (1), SEED (0), VERSION (r100), SAMPLE, STREAM_TMP, RESULTS.
Output: RESULTS/streams.csv, one row per (uid, cond, audio_uid, judge). Resumable.
"""
import csv, hashlib, os, subprocess
from pathlib import Path

exec(open(os.environ["JUDGE_LIB"]).read())      # synch_*, stable_*, syncnet_score, read_frames, ...

import cv2
import numpy as np, pandas as pd
from scipy import signal
from scipy.io import wavfile

SR = 16000
V = os.environ.get("VERSION", "r100")
LIMIT, SEED, N_SWAP = int(os.environ.get("LIMIT", "0")), int(os.environ.get("SEED", "0")), int(os.environ.get("N_SWAP", "1"))
TMP = Path(os.environ["STREAM_TMP"]); TMP.mkdir(parents=True, exist_ok=True)
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
OUTF = Path(os.environ["RESULTS"]) / f"streams{'' if sk == 1 else f'_{si}of{sk}'}.csv"

from stream_edits import AUDIO, VIDEO, DOSE_NEW, write_mp4, seed_of, librosa, pyworld  # noqa: E402

ALL = list(AUDIO) + list(VIDEO)
CONDS = [c for c in os.environ.get("CONDS", ",".join(c for c in ALL if not c.startswith("a_pl_") and c not in DOSE_NEW)).split(",") if c]
bad = [c for c in CONDS if c not in ALL]
assert not bad, f"unknown conditions: {bad}"


@torch.no_grad()
def synch_probs(prep):
    """Synchformer class probabilities at shift 0 (same construction as synch_score)."""
    v, a, info = prep
    item = dict(video=v, audio=a, meta={"video": {"fps": [info["video_fps"]]}, "audio": {"framerate": [info["audio_fps"]]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.autocast("cuda", enabled=bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV), b["audio"].to(DEV))
    return torch.softmax(logits[0].float(), -1).cpu().numpy()


if os.environ.get("FAST_JUDGES") == "1":          # speedup/README.md: identical scores, cached Synchformer visual features
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(os.environ["REPO_DIR"] + "/x")), "..", "speedup"))
    import fast_judges as _fj
    _sc = _fj.SynchVisCache(synch, tf, cfg, DEV, GRID, FPS)
    synch_score = _sc.score
    if os.environ.get("FAST_SYNCNET") == "1":      # not approved for tables: LSE-C differs by up to 5e-4 on GPU
        syncnet_score = _fj.syncnet_score
    if "synch_probs" in globals():
        synch_probs = _sc.probs
    print("FAST_JUDGES=1: Synchformer visual cache; fast SyncNet", os.environ.get("FAST_SYNCNET") == "1", flush=True)


I0 = int(np.argmin(np.abs(GRID)))                   # true class (offset 0)
IC = int(np.argmin(np.abs(GRID - 5 / FPS)))         # +0.2 s, the measured zero point on our inputs

s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
s = s[[(VER / u / f"{V}.mp4").exists() and (VER / u / f"{V}.wav").exists() for u in s.uid]].reset_index(drop=True)
s["speaker_id"] = s.speaker_id.astype(str)
rows = s if LIMIT <= 0 else s.groupby("group").head(LIMIT)
rows = rows.iloc[si::sk]
print("clips:", len(rows), rows.groupby("group").size().to_dict(), "conds:", len(CONDS),
      "librosa:", librosa is not None, "pyworld:", pyworld is not None, flush=True)


def donors(r):
    rng = np.random.default_rng(seed_of("donor", r.uid))
    pool = s[(s.group == r.group) & (s.speaker_id != r.speaker_id)].uid.values
    return list(rng.choice(pool, min(N_SWAP, len(pool)), replace=False))


cols = ["uid", "lang", "speaker_id", "cond", "pair", "audio_uid", "judge", "score", "pred_offset",
        "p_true", "p_corr", "error"]
done = set()
if OUTF.exists():
    prev = pd.read_csv(OUTF, dtype=str, on_bad_lines="skip")
    done = {(a, b, c, d) for a, b, c, d, e in zip(prev.uid, prev.cond, prev.audio_uid, prev.judge, prev.score)
            if str(e) not in ("", "nan", "None")}
    fo = open(OUTF, "a", newline="")
else:
    fo = open(OUTF, "w", newline=""); csv.writer(fo).writerow(cols)
w = csv.writer(fo)
JUDGES = [j for j in os.environ.get("JUDGES", "syncnet_v2,stable_syncnet,synchformer").split(",") if j]
fmt = lambda v, k: f"{v:.{k}g}" if v is not None and np.isfinite(v) else ""

for n, r in enumerate(rows.itertuples(), 1):
    video, own = VER / r.uid / f"{V}.mp4", VER / r.uid / f"{V}.wav"
    pairs = [(r.uid, "pos")] + [(d, "swap") for d in donors(r)]
    todo = [c for c in CONDS if any((r.uid, c, au, j) not in done for au, _ in pairs for j in JUDGES)]
    if not todo:
        continue
    try:
        frames0 = read_frames(video)
        wavs = {au: wavfile.read(VER / au / f"{V}.wav")[1] for au, _ in pairs}
        wavs = {k: (x.mean(axis=1).astype(np.int16) if x.ndim > 1 else x) for k, x in wavs.items()}
        n0 = len(wavs[r.uid])
        for k in list(wavs):                         # donor cut to the clip's length, tiled if short
            x = wavs[k]
            wavs[k] = np.tile(x, int(np.ceil(n0 / max(1, len(x)))))[:n0]
    except Exception as e:
        print("clip load failed:", r.uid, type(e).__name__, e, flush=True)
        continue
    for c in todo:
        tag = f"{r.uid}__{c}"
        try:
            if c in AUDIO:
                vpath, frames = video, frames0
            else:
                fn, crf = VIDEO[c]
                vpath = TMP / f"{tag}.mp4"
                write_mp4(fn(frames0, r.uid), vpath, crf)
                frames = read_frames(vpath)
            sp = stable_prep(frames)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:100]
            for au, pair in pairs:
                for j in JUDGES:
                    w.writerow([r.uid, r.group, r.speaker_id, c, pair, au, j, "", "", "", "", err])
                    done.add((r.uid, c, au, j))
            fo.flush()
            continue
        for au, pair in pairs:
            wav = TMP / f"{tag}__{au}.wav"
            try:
                x = AUDIO[c](wavs[au], au) if c in AUDIO else wavs[au]
                wavfile.write(wav, SR, x.astype(np.int16))
                err0 = ""
            except Exception as e:
                err0 = f"{type(e).__name__}: {e}"[:100]
            for j in JUDGES:
                if (r.uid, c, au, j) in done:
                    continue
                score = pred = pt = pc = np.nan
                err = err0
                if not err:
                    try:
                        if j == "syncnet_v2":
                            score, _, pred = syncnet_score(str(vpath), str(wav))
                        elif j == "stable_syncnet":
                            score, pred = stable_score(sp, wav)[:2] if sp else (np.nan, np.nan)
                        else:
                            p = synch_probs(synch_prep(frames, wav))
                            pt, pc = float(p[I0]), float(p[IC])
                            score, pred = pt, float(GRID[int(p.argmax())]) * FPS
                        err = "" if np.isfinite(score) else "no score"
                    except Exception as e:
                        err = f"{type(e).__name__}: {e}"[:100]
                        torch.cuda.empty_cache()
                w.writerow([r.uid, r.group, r.speaker_id, c, pair, au, j, fmt(score, 6), fmt(pred, 4),
                            fmt(pt, 6), fmt(pc, 6), err])
                done.add((r.uid, c, au, j))
            fo.flush()
            wav.unlink(missing_ok=True)
        if c in VIDEO:
            Path(vpath).unlink(missing_ok=True)
    if n % 20 == 0:
        os.fsync(fo.fileno())
        print(f"[checkpoint] {n}/{len(rows)} clips", flush=True)
fo.close()
d = pd.read_csv(OUTF)
ok = d[d.score.notna()]
print("done; rows:", len(d), "valid:", len(ok), flush=True)
print(ok.groupby(["cond", "judge"]).uid.nunique().unstack().to_string(), flush=True)
print(d[d.error.notna()].groupby(["cond", "error"]).size().head(30).to_string(), flush=True)
print(f"peak GPU memory (torch): {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved", flush=True)
