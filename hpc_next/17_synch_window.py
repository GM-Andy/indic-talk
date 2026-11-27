"""Window-length sweep inside Synchformer (prereg: hpc_next/PREREG_WINDOW.md).

For every sampled clip, one official Synchformer input pass per audio condition (true audio at
offsets -0.4, -0.2, 0, +0.2, +0.4 s, plus a same-language cross-speaker swap at 0 s), then the
transformer is re-read over S = 14, 7, 4, 2, 1 segments (4.8 .. 0.64 s), tiled across the same
4.8 s span. Raw model output, no zero-point correction.

Input (INPUT env): "full" (default) is the original clip CLIPS/<uid>.mp4, put into the official format
by the same ffmpeg command as Synchformer's example.py; "r1null" is the 08 natural-rate version
(VER/<uid>/r1null.mp4 frames + .wav audio), for comparison with the 08 numbers. The clip list is common.select_clips()
through common.judge_sample, so it reuses results/judge_sample.csv and scores the same clips as 08.

Env: WORK, CLIPS, SY_DIR, SY_CKPT, RESULTS, INPUT, SMOKE (=N clips per language; writes *_smoke.csv).
Output: RESULTS/synch_window[_tag].csv, one row per uid x condition x S x mode x tile. Resumable by uid.
"""
import csv
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import synch_window as SW  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
WORK = Path(os.environ.get("WORK", "/scratch/tanmay.mohan.ug24/indicsync_v2"))
SY = os.environ.get("SY_DIR", str(WORK / "software" / "Synchformer"))
EXP = os.environ.get("SY_CKPT", "23-12-23T18-33-57")
VER, CLIPS = WORK / "versions", Path(os.environ.get("CLIPS", WORK / "clips"))
OFFSETS = (-0.4, -0.2, 0.0, 0.2, 0.4)
CROP = 5.0                      # seconds the official test transform crops
OUT = common.res_path("synch_window" + ("" if os.environ.get("INPUT", "full") == "full" else "_r1null"))

model, tf, GRID, cfg = SW.load(SY, EXP, DEV)
HALF = bool(cfg.training.use_half_precision)
MAX_LEN = float(next((t.get("params", {}) or {}).get("clip_max_len_sec", 10) for t in cfg.transform_sequence_test
                     if str(t.target).endswith("EqualifyFromRight")))


INPUT = os.environ.get("INPUT", "full")     # "full": original clip; "r1null": the 08 version (crops)
TMPD = Path(os.environ.get("TMPD", str(WORK / "tmp_synchwin")))


def reencode(src, dst, with_audio=True):
    """The exact ffmpeg call of Synchformer's example.reencode_video: 25 fps, 256 short side, 16 kHz."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "panic", "-y", "-i", str(src), "-vf",
           "fps=25,scale=iw*256/'min(iw,ih)':ih*256/'min(iw,ih)',crop='trunc(iw/2)'*2:'trunc(ih/2)'*2"]
    cmd += ["-ar", "16000"] if with_audio else ["-an"]
    subprocess.run(cmd + [str(dst)], check=True)
    return dst


def load_av(uid):
    """(rgb TCHW uint8, mono audio float [-1, 1], meta) in the official input format, official reader.

    full:   CLIPS/<uid>.mp4, re-encoded by the example.py command when it is not already 25/256/16k.
    r1null: VER/<uid>/r1null.mp4 frames (re-encoded the same way) + VER/<uid>/r1null.wav audio.
    """
    sys.path.insert(0, SY)
    from dataset.dataset_utils import get_video_and_audio
    from scipy.io import wavfile
    if INPUT == "full":
        mp4, wav = CLIPS / f"{uid}.mp4", None
    else:
        mp4, wav = VER / uid / "r1null.mp4", VER / uid / "r1null.wav"
    if not mp4.exists() or (wav is not None and not wav.exists()):
        return None
    TMPD.mkdir(parents=True, exist_ok=True)
    enc = TMPD / f"{uid}_{INPUT}.mp4"
    try:
        rgb, aud, meta = get_video_and_audio(str(mp4), get_meta=True)
        ok = (abs(meta["video"]["fps"][0] - 25) < 1e-3 and min(rgb.shape[-2:]) == 256
              and (wav is not None or int(meta["audio"]["framerate"][0]) == 16000))
        if not ok:
            rgb, aud, meta = get_video_and_audio(str(reencode(mp4, enc, wav is None)), get_meta=True)
        if wav is not None:
            sr, x = wavfile.read(str(wav))
            x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
            aud = torch.from_numpy(x.mean(1) if x.ndim > 1 else x)
            meta["audio"]["framerate"] = [float(sr)]
    finally:
        if enc.exists():
            enc.unlink()
    if int(meta["audio"]["framerate"][0]) != 16000 or len(aud) == 0:
        raise ValueError(f"audio must be 16 kHz and non-empty, got {meta['audio']['framerate'][0]}")
    return rgb, aud, meta


def v_start(n_frames, n_audio, off):
    """Centre the 5 s video crop; keep the shifted audio crop inside the track. Frame-grid seconds."""
    dur = min(n_frames / 25.0, n_audio / 16000.0, MAX_LEN)  # the test transform keeps the first 10 s
    lo, hi = max(0.0, -off), dur - CROP - max(0.0, off)
    if hi < lo:
        return None
    return min(round(((lo + hi) / 2) * 25), math.floor(hi * 25)) / 25.0


def feats(rgb, aud, meta, off, vs):
    item = dict(video=rgb, audio=aud, meta=meta, path="x", split="test",
                targets={"v_start_i_sec": vs, "offset_sec": off})
    b = torch.utils.data.default_collate([tf(item)])
    return SW.features(model, b, DEV, HALF)


sel = common.judge_sample(common.select_clips())          # the same clips 08_judges scored
if os.environ.get("SMOKE"):
    sel = sel.groupby("group").head(int(os.environ["SMOKE"])).reset_index(drop=True)
    OUT = OUT.with_name(OUT.stem + "_smoke.csv")
done = set()
if OUT.exists():
    done = {r["uid"] for r in csv.DictReader(open(OUT)) if r["p_true"]}   # retry clips that only errored
cols = ["uid", "group", "speaker_id", "cond", "true_off", "S", "win_sec", "mode", "tile",
        "p_true", "p_true_pm1", "pred_off", "error"]
new = not OUT.exists()
fo = open(OUT, "a", newline="")
w = csv.writer(fo)
if new:
    w.writerow(cols)
by_lang = {g: list(d.uid) for g, d in sel.groupby("group")}
rng = random.Random(0)
n_ok = 0
for r in sel.itertuples():
    if r.uid in done:
        continue
    try:
        av = load_av(r.uid)
        if av is None:
            w.writerow([r.uid, r.group, r.speaker_id, "", "", "", "", "", "", "", "", "", "missing"]); continue
        rgb, aud, meta = av
        conds = [(f"true{o:+.1f}", o, aud) for o in OFFSETS]
        pool = [u for u in by_lang[r.group] if u != r.uid
                and sel.loc[sel.uid == u, "speaker_id"].iloc[0] != r.speaker_id]
        for _ in range(3):               # cross-speaker swap, same language, offset 0
            av2 = load_av(rng.choice(pool)) if pool else None
            if av2 is not None and min(len(av2[1]), len(aud)) >= (CROP + 0.2) * 16000:
                conds.append(("swap", 0.0, av2[1][:len(aud)])); break   # transform trims the longer stream
        for name, off, a in conds:
            vs = v_start(rgb.shape[0], len(a), off)
            if vs is None:
                w.writerow([r.uid, r.group, r.speaker_id, name, off, "", "", "", "", "", "", "", "too short"])
                continue
            v, au = feats(rgb, a, meta, off, vs)
            truth = int(np.argmin(np.abs(GRID - off)))
            for s in SW.WINDOWS:
                for mode in (("native",) if s == 14 else ("native", "start")):
                    for k in SW.tiles(s):
                        p = torch.softmax(SW.window_logits(model, v, au, k, s, mode, DEV, HALF)[0], -1)
                        p = p.cpu().numpy()
                        w.writerow([r.uid, r.group, r.speaker_id, name, off, s, f"{SW.window_sec(s):.2f}",
                                    mode, k, f"{p[truth]:.6g}",
                                    f"{p[max(0, truth - 1):truth + 2].sum():.6g}",
                                    f"{GRID[int(p.argmax())]:.2f}", ""])
        n_ok += 1
    except Exception as e:  # one bad clip must not kill the job; it is counted in the error column
        w.writerow([r.uid, r.group, r.speaker_id, "", "", "", "", "", "", "", "", "",
                    f"{type(e).__name__}: {e}"[:120]])
        if DEV == "cuda":
            torch.cuda.empty_cache()
    fo.flush()
print(f"done: {n_ok} clips scored this run; rows in {OUT}", flush=True)
