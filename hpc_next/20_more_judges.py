"""Score the extra judges of PREREG_JUDGES.md on the 577-clip study set.

Same grid and conventions as 08_judges.sbatch: WORK/versions/<uid>/<version>.mp4 + .wav,
audio shifted by SHIFTS frames (delay > 0, zero padded), one row per
(uid, version, audio_shift, judge). Resumable: scored keys are skipped.

Env:
  WORK        scratch root (default /scratch/$USER/indicsync_v2)
  VERSIONS_DIR  clip versions (default WORK/versions)
  RESULTS     output dir (writes judges_extra.csv)
  UIDS        csv with a uid column (default results_hpc/judge_sample.csv, the 08 sample)
  VERSIONS    default r076,r100,r132,r1null     SHIFTS  default 0,-2,2
  JUDGES      comma list (default: all primary judges, see REGISTRY)
  N_CLIPS     smoke test: first N uids per language (0 = all)
  SHARD       "i/n": score every n-th uid starting at i (the sbatch runs n shards side by side)
  JW          weights root (default WORK/software/judges), see hpcq/login/judges_setup.sh
  W2L_DIR     Wav2Lip checkout (default JW/Wav2Lip); SY_DIR Synchformer checkout
"""
import csv
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VERSIONS", "r076,r100,r132,r1null")
os.environ.setdefault("SHIFTS", "0,-2,2")
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
import torch                                        # noqa: E402
from scipy.io import wavfile                        # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common                                       # noqa: E402
import judges_extra as J                            # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
WORK = common.work_dir()
JW = Path(os.environ.get("JW", WORK / "software" / "judges"))
W2L = Path(os.environ.get("W2L_DIR", JW / "Wav2Lip"))
SY = Path(os.environ.get("SY_DIR", WORK / "software" / "Synchformer"))
HF = JW / "hf"
VDIR = Path(os.environ.get("VERSIONS_DIR", WORK / "versions"))   # hpc reads hpc5's copy

# name -> constructor. Primary judges first; *_rz / *_meta are the ROI-swap robustness arms.
REGISTRY = {
    "wav2lip_expert": lambda: J.Wav2LipExpert(W2L, JW / "lipsync_expert.pth", DEV),
    "synchformer_as": lambda: J.SynchformerJudge("synchformer_as", SY, "24-01-04T16-39-21", DEV),
    "avh_large_vsr": lambda: J.AVHubertJudge("avh_large_vsr", HF / "large_vox_433h", "meta", DEV),
    "avh_base_en": lambda: J.AVHubertJudge("avh_base_en", HF / "base_lrs3_iter5", "meta", DEV),
    "avh_base_vox": lambda: J.AVHubertJudge("avh_base_vox", HF / "base_vox_iter5", "meta", DEV),
    "avh_base_ja": lambda: J.AVHubertJudge("avh_base_ja", HF / "japanese-avhubert-base", "reazon", DEV),
    "avh_base_en_rz": lambda: J.AVHubertJudge("avh_base_en_rz", HF / "base_lrs3_iter5", "reazon", DEV),
    "avh_base_ja_meta": lambda: J.AVHubertJudge("avh_base_ja_meta", HF / "japanese-avhubert-base", "meta", DEV),
}
NAMES = [j for j in os.environ.get("JUDGES", ",".join(REGISTRY)).split(",") if j]
OUT = common.res_path(os.environ.get("OUT_NAME", "judges_extra"))   # shards: judges_extra_s<i>
COLS = ["uid", "version", "audio_shift", "judge", "score", "pred_offset", "p_true", "dist0",
        "face_rate", "error"]


def read_frames(path):
    import cv2
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def shifted(x, n):
    y = np.zeros_like(x)
    if n >= 0:
        y[n:] = x[:len(x) - n]
    else:
        y[:n] = x[-n:]
    return y


def fmt(v):
    return f"{v:.6g}" if v is not None and np.isfinite(v) else ""


def main():
    uids = pd.read_csv(os.environ.get("UIDS", HERE / "results_hpc" / "judge_sample.csv"),
                       dtype={"uid": str})
    n = int(os.environ.get("N_CLIPS", "0"))
    if n:
        uids = uids.groupby(uids["uid"].str[:2]).head(n)
    if os.environ.get("SHARD"):
        i, m = (int(t) for t in os.environ["SHARD"].split("/"))
        uids = uids.iloc[i::m]
    print(f"device {DEV}, {len(uids)} clips, versions {common.VERSIONS}, shifts {common.SHIFTS}, "
          f"judges {NAMES}", flush=True)

    done = set()
    if OUT.exists():
        prev = pd.read_csv(OUT, dtype=str)
        done = {(r.uid, r.version, int(float(r.audio_shift)), r.judge)
                for r in prev.itertuples() if str(r.score) not in ("", "nan")}
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow(COLS)

    judges = {}
    for name in NAMES:
        t = time.time()
        judges[name] = REGISTRY[name]()
        print(f"loaded {name} in {time.time() - t:.0f}s", flush=True)
    need_lm = any(isinstance(j, J.AVHubertJudge) for j in judges.values())

    with open(OUT, "a", newline="") as fo:
        w = csv.writer(fo)
        cache = {}
        for k, uid in enumerate(uids["uid"], 1):
            t0 = time.time()
            for v in common.VERSIONS:
                video, wavp = VDIR / uid / f"{v}.mp4", VDIR / uid / f"{v}.wav"
                if not (video.exists() and wavp.exists()):
                    continue
                todo = [j for j in NAMES if any((uid, v, s, j) not in done for s in common.SHIFTS)]
                if not todo:
                    continue
                # Versions that are symlinks to the same video (audio-only edits, swap negatives)
                # share frames, landmarks and per-judge video states: computed once per real file.
                key = os.path.realpath(video)
                if cache.get("key") != key:
                    frames = read_frames(video)
                    lm = common.mp_landmarks(frames) if need_lm else None
                    cache.clear(); cache.update(key=key, frames=frames, lm=lm, st={})
                frames, lm = cache["frames"], cache["lm"]
                _, x = wavfile.read(str(wavp))
                fr = np.mean([l is not None for l in lm]) if lm is not None else np.nan
                for name in todo:
                    jd = judges[name]
                    try:
                        if name not in cache["st"]:
                            cache["st"][name] = jd.prep_video(frames, lm)
                        st = cache["st"][name]
                        perr = "" if st is not None else "no video state (too short or no face)"
                    except Exception as e:                                   # noqa: BLE001
                        st, perr = None, f"prep {type(e).__name__}: {e}"[:120]
                    for s in common.SHIFTS:
                        if (uid, v, s, name) in done:
                            continue
                        res, err = J.NAN4, perr
                        if st is not None:
                            try:
                                xs = shifted(x, int(round(s * 16000 / common.FPS)))
                                res = (jd.score(st, xs, shift=s)
                                       if isinstance(jd, J.SynchformerJudge) else jd.score(st, xs))
                                err = "" if np.isfinite(res[0]) else "no score"
                            except Exception as e:                           # noqa: BLE001
                                err = f"{type(e).__name__}: {e}"[:120]
                                if DEV == "cuda":
                                    torch.cuda.empty_cache()
                        w.writerow([uid, v, s, name, *(fmt(r) for r in res), fmt(fr), err])
                fo.flush()
            print(f"[{k}/{len(uids)}] {uid} {time.time() - t0:.1f}s", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
