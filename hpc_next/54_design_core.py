"""DESIGN: the three core judges (SyncNet v2, StableSyncNet, Synchformer) on the design clips, with the same
versions and shifts as 20_more_judges.py scores for the six extra judges, so ONE table covers all nine judges.
Judge code is the 08_judges.sbatch block, verbatim (JUDGE_LIB), so scores are comparable with judges.csv.
Per clip: version r100 at each of SHIFTS (audio delayed by k frames, as 08), version swap at shift 0.
Env: JUDGE_LIB, SAMPLE (manifest csv with uid), VERSIONS_DIR, OUT (csv), SHIFTS (default 0,-2,2,-5,5,-10,10),
     VERSIONS (default r100,swap), SHARD i/n, LIMIT (clips, 0 = all), TMP.
Synchformer score = p at the zero-point-corrected class (primary, as 24_streams p_corr); p_true column = 08_judges' class.
Output columns: uid, version, audio_shift, judge, score, pred_offset, p_true, error. Resumable.
"""
import csv, os
from pathlib import Path
exec(open(os.environ["JUDGE_LIB"]).read())      # read_frames, stable_prep/score, synch_prep/score, syncnet_score, shift_wav ...
import numpy as np, pandas as pd, torch
from scipy.io import wavfile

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

VER, OUT, TMP = Path(os.environ["VERSIONS_DIR"]), Path(os.environ["OUT"]), Path(os.environ["TMP"])
SHIFTS = [int(x) for x in os.environ.get("SHIFTS", "0,-2,2,-5,5,-10,10").split(",")]
VERSIONS = os.environ.get("VERSIONS", "r100,swap").split(",")
s = pd.read_csv(os.environ["SAMPLE"], dtype=str).drop_duplicates("uid").reset_index(drop=True)
if os.environ.get("SHARD"):
    i, n = (int(t) for t in os.environ["SHARD"].split("/")); s = s[s.index % n == i]
if int(os.environ.get("LIMIT", "0")):
    s = s.head(int(os.environ["LIMIT"]))
TMP.mkdir(parents=True, exist_ok=True); OUT.parent.mkdir(parents=True, exist_ok=True)
cols = ["uid", "version", "audio_shift", "judge", "score", "pred_offset", "p_true", "error"]
done = set()
if OUT.exists():
    prev = pd.read_csv(OUT, dtype=str, on_bad_lines="skip")
    done = {(a, b, int(float(c)), d) for a, b, c, d, sc in zip(prev.uid, prev.version, prev.audio_shift, prev.judge, prev.score)
            if str(sc) not in ("", "nan", "None")}
    fo = open(OUT, "a", newline="")
else:
    fo = open(OUT, "w", newline=""); csv.writer(fo).writerow(cols)
w = csv.writer(fo)
JUDGES = [j for j in os.environ.get("JUDGES", "syncnet_v2,stable_syncnet,synchformer").split(",") if j]
ZP_FRAMES = 5                                           # Synchformer zero point on our inputs (+0.2 s), 35b/D0


def synch_primary(prep, shift):
    """Synchformer p at the class that is correct for this clip and shift once the +5 frame zero point is
    included (24_streams' p_corr, the primary score), the predicted offset in frames, and p at the class 08_judges
    calls true (secondary, wrong by the zero point). Audio delayed by `shift` frames moves the prediction by -shift."""
    v, a, info = prep
    n = int(round(shift / FPS * info["audio_fps"]))
    if n > 0:
        a = torch.cat([torch.zeros(min(n, a.shape[0]), *a.shape[1:], dtype=a.dtype), a])[:len(a)]
    elif n < 0:
        a = torch.cat([a[-n:], torch.zeros(min(-n, a.shape[0]), *a.shape[1:], dtype=a.dtype)])[:len(a)]
    item = dict(video=v, audio=a, meta={"video": {"fps": [info["video_fps"]]}, "audio": {"framerate": [info["audio_fps"]]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.no_grad(), torch.autocast("cuda", enabled=bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV), b["audio"].to(DEV))
    p = torch.softmax(logits[0].float(), -1).cpu().numpy()
    corr = int(np.clip(np.argmin(np.abs(GRID - (ZP_FRAMES - shift) / FPS)), 0, LAST))
    truth = int(np.clip(np.argmin(np.abs(GRID + shift / FPS)), 0, LAST))
    return float(p[corr]), float(GRID[int(logits[0].argmax())]) * FPS, float(p[truth])


fmt = lambda v, k: f"{v:.{k}g}" if np.isfinite(v) else ""
for n, r in enumerate(s.itertuples(), 1):
    for v in VERSIONS:
        video, wav = VER / r.uid / f"{v}.mp4", VER / r.uid / f"{v}.wav"
        shifts = SHIFTS if v == "r100" else [0]
        if not (video.exists() and wav.exists()) or all((r.uid, v, k, j) in done for k in shifts for j in JUDGES):
            continue
        try:
            frames = read_frames(video); sp = stable_prep(frames); sy = synch_prep(frames, wav)
            _, x = wavfile.read(wav)
            for shift in shifts:
                sw = TMP / f"{r.uid}_{v}_{shift}.wav"
                shift_wav(x, int(round(shift * 16000 / 25)), sw)
                for judge, fn in (
                        ("syncnet_v2", lambda: (lambda c, d, o: (c, o, np.nan))(*syncnet_score(str(video), str(sw)))),
                        ("stable_syncnet", lambda: (*stable_score(sp, sw)[:2], np.nan) if sp else (np.nan,) * 3),
                        ("synchformer", lambda: synch_primary(sy, shift))):
                    if judge not in JUDGES or (r.uid, v, shift, judge) in done:
                        continue
                    try:
                        score, pred, pt = fn(); err = "" if np.isfinite(score) else "no score"
                    except Exception as e:                      # noqa: BLE001
                        score, pred, pt, err = np.nan, np.nan, np.nan, f"{type(e).__name__}: {e}"[:100]
                        torch.cuda.empty_cache()
                    w.writerow([r.uid, v, shift, judge, fmt(score, 6), fmt(pred, 4), fmt(pt, 6), err]); fo.flush()
                    done.add((r.uid, v, shift, judge))
                sw.unlink(missing_ok=True)
        except Exception as e:                                  # noqa: BLE001
            print("clip failed:", r.uid, v, type(e).__name__, e, flush=True); torch.cuda.empty_cache()
    if n % 50 == 0:
        os.fsync(fo.fileno()); print(f"[checkpoint] {n}/{len(s)} clips", flush=True)
fo.close(); print("done", flush=True)
