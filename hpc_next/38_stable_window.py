"""Does clip length explain why StableSyncNet's TalkVid gap (0.7 SD) vanished on MultiTalk (5.2 s clips)?
(RED_TEAM.md of PR #14, item b.) Each TalkVid r100 clip is scored by StableSyncNet on its first L seconds
(video and audio cut together), L in LENS (default 2.6,3.9,5.2,full). Same clips, same crops, same scorer;
only the length changes. Output RESULTS/stable_window[_iofk].csv (uid, lang, speaker_id, L, score, pred_offset),
resumable. 38b_stable_window_analyse.py gives the gap per L with speaker-clustered CIs.
Env: JUDGE_LIB, SAMPLE, SHARD, LENS, VERSION (r100), STREAM_TMP, RESULTS.
"""
import csv, os
from pathlib import Path
exec(open(os.environ["JUDGE_LIB"]).read())
import numpy as np, pandas as pd
from scipy.io import wavfile

SR, V = 16000, os.environ.get("VERSION", "r100")
LENS = [x for x in os.environ.get("LENS", "2.6,3.9,5.2,full").split(",") if x]
TMP = Path(os.environ["STREAM_TMP"]); TMP.mkdir(parents=True, exist_ok=True)
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
OUTF = Path(os.environ["RESULTS"]) / f"stable_window{'' if sk == 1 else f'_{si}of{sk}'}.csv"
s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}); s["speaker_id"] = s.speaker_id.astype(str)
s = s[[(VER / u / f"{V}.mp4").exists() and (VER / u / f"{V}.wav").exists() for u in s.uid]].iloc[si::sk]
done = set()
if OUTF.exists():
    p = pd.read_csv(OUTF, dtype=str, on_bad_lines="skip"); done = {(a, b) for a, b, c in zip(p.uid, p.L, p.score) if str(c) not in ("", "nan")}
    fo = open(OUTF, "a", newline="")
else:
    fo = open(OUTF, "w", newline=""); csv.writer(fo).writerow(["uid", "lang", "speaker_id", "L", "n_frames", "score", "pred_offset"])
w = csv.writer(fo)
for n, r in enumerate(s.itertuples(), 1):
    todo = [L for L in LENS if (r.uid, L) not in done]
    if not todo:
        continue
    frames = read_frames(VER / r.uid / f"{V}.mp4"); x = wavfile.read(VER / r.uid / f"{V}.wav")[1]
    x = x.mean(axis=1).astype(np.int16) if x.ndim > 1 else x
    for L in todo:
        nf = len(frames) if L == "full" else min(len(frames), int(round(float(L) * FPS)))
        wav = TMP / f"{r.uid}__{L}.wav"
        try:
            wavfile.write(wav, SR, x[:int(nf / FPS * SR)].astype(np.int16))
            sp = stable_prep(frames[:nf])
            sc, pr = stable_score(sp, wav)[:2] if sp else (np.nan, np.nan)
            w.writerow([r.uid, r.group, r.speaker_id, L, nf, f"{sc:.6g}" if np.isfinite(sc) else "", f"{pr:.4g}" if np.isfinite(pr) else ""])
        except Exception as e:
            w.writerow([r.uid, r.group, r.speaker_id, L, nf, "", f"{type(e).__name__}"[:60]])
        wav.unlink(missing_ok=True)
    fo.flush()
    if n % 25 == 0:
        print(f"[checkpoint] {n}/{len(s)}", flush=True)
fo.close(); print("done", flush=True)
