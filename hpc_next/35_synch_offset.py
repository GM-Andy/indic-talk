"""D0: Synchformer offset accuracy per language (PLAN.md, Is Synchformer the answer).

Each in-sync r100 clip is scored with its audio moved by SHIFTS frames (default -10,-5,0,5,10:
+-0.4 and +-0.2 s, i.e. one and two classes of Synchformer's 0.2 s grid). Positive = audio delayed.
Output: RESULTS/synchoff[_iofk].csv, one row per (uid, shift): the full 21-class posterior p00..p20,
argmax class in frames, and the grid. 35b_synch_offset_analyse.py scores accuracy, the language-
specific zero point and calibration with speaker-clustered bootstrap CIs.
Env: SAMPLE, SHARD i/k, LIMIT (clips per language), SHIFTS, VERSION (r100), STREAM_TMP, RESULTS.
Run by 35_synch_offset.sbatch (extracts the judge lib from 08_judges.sbatch). Resumable.
"""
import csv, os
from pathlib import Path

exec(open(os.environ["JUDGE_LIB"]).read())      # synch_*, read_frames, VER, GRID, FPS, ...

import numpy as np, pandas as pd
from scipy.io import wavfile

SR = 16000
V = os.environ.get("VERSION", "r100")
LIMIT = int(os.environ.get("LIMIT", "0"))
SHIFTS = [int(x) for x in os.environ.get("SHIFTS", "-10,-5,0,5,10").split(",")]
TMP = Path(os.environ["STREAM_TMP"]); TMP.mkdir(parents=True, exist_ok=True)
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
OUTF = Path(os.environ["RESULTS"]) / f"synchoff{'' if sk == 1 else f'_{si}of{sk}'}.csv"


@torch.no_grad()
def synch_probs(prep):                                   # same construction as 24_streams.synch_probs
    v, a, info = prep
    item = dict(video=v, audio=a, meta={"video": {"fps": [info["video_fps"]]}, "audio": {"framerate": [info["audio_fps"]]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.autocast("cuda", enabled=bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV), b["audio"].to(DEV))
    return torch.softmax(logits[0].float(), -1).cpu().numpy()


def shifted(x, n):                                       # n samples; positive delays the audio
    y = np.zeros_like(x)
    if n >= 0:
        y[n:] = x[:len(x) - n]
    else:
        y[:n] = x[-n:]
    return y


s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
s = s[[(VER / u / f"{V}.mp4").exists() and (VER / u / f"{V}.wav").exists() for u in s.uid]].reset_index(drop=True)
s["speaker_id"] = s.speaker_id.astype(str)
rows = s if LIMIT <= 0 else s.groupby("group").head(LIMIT)
rows = rows.iloc[si::sk]
print("clips:", len(rows), rows.groupby("group").size().to_dict(), "shifts:", SHIFTS, flush=True)

K = len(GRID)
cols = ["uid", "lang", "speaker_id", "shift", "argmax_frames", "pmax"] + [f"p{k:02d}" for k in range(K)] + ["error"]
done = set()
if OUTF.exists():
    prev = pd.read_csv(OUTF, dtype=str, on_bad_lines="skip")
    done = {(a, int(b)) for a, b, e in zip(prev.uid, prev["shift"], prev.error) if str(e) in ("", "nan", "None")}
    fo = open(OUTF, "a", newline="")
else:
    fo = open(OUTF, "w", newline=""); csv.writer(fo).writerow(cols)
w = csv.writer(fo)
grid_frames = [float(g) * FPS for g in GRID]

for n, r in enumerate(rows.itertuples(), 1):
    todo = [h for h in SHIFTS if (r.uid, h) not in done]
    if not todo:
        continue
    try:
        frames = read_frames(VER / r.uid / f"{V}.mp4")
        x = wavfile.read(VER / r.uid / f"{V}.wav")[1]
        x = x.mean(axis=1).astype(np.int16) if x.ndim > 1 else x
    except Exception as e:
        print("clip load failed:", r.uid, type(e).__name__, e, flush=True); continue
    for h in todo:
        wav = TMP / f"{r.uid}__{h}.wav"
        try:
            wavfile.write(wav, SR, shifted(x, int(round(h * SR / FPS))).astype(np.int16))
            p = synch_probs(synch_prep(frames, wav))
            w.writerow([r.uid, r.group, r.speaker_id, h, f"{grid_frames[int(p.argmax())]:.4g}", f"{p.max():.5g}"]
                       + [f"{q:.5g}" for q in p] + [""])
        except Exception as e:
            w.writerow([r.uid, r.group, r.speaker_id, h, "", ""] + [""] * K + [f"{type(e).__name__}: {e}"[:100]])
            torch.cuda.empty_cache()
        wav.unlink(missing_ok=True)
    fo.flush()
    if n % 20 == 0:
        os.fsync(fo.fileno()); print(f"[checkpoint] {n}/{len(rows)} clips", flush=True)
fo.close()
d = pd.read_csv(OUTF)
print("done; rows:", len(d), "ok:", int(d.error.isna().sum()), flush=True)
print(f"grid frames: {[round(g, 2) for g in grid_frames]}", flush=True)
