"""DESIGN pipeline step 1 (research/backlog/DESIGN.md): put every dataset through ONE preprocessing
path, so dataset differences cannot come from crops. Derived from 34_mt_versions.py (same S3FD
track, crop, XVID round trip), with three changes: the input table is the frozen design manifest
(uid, lang, speaker_id, video_id, dataset, split; any dataset), every output clip has exactly
FIXLEN frames (default 125 = 5.0 s, clips with a shorter face track are dropped and logged), and the
swap partner is a clip of another SPEAKER in the same dataset (not only another video).
Original docstring of 34:

Materialise MultiTalk clips as versions, so 20_more_judges.py (the six extra judges) scores the
same inputs that rep_judges.py gave the three core judges.

MultiTalk clips sit on scratch as raw clips (CLIPS/<uid>.mp4); no versions/<uid>/ exist for them,
which is why bk-extra-mt scored nothing. Per clip, as replication/rep_judges.py does: first 5.2 s,
S3FD (scale 0.25, conf 0.9) longest IoU track, median-13 smoothing, crop_scale 0.4, 224 crop, XVID
round trip; audio cut to the track span. The swap partner is rep_judges' rule: the next clip of
the same language (table order) from a different video, same audio span, zero-padded.
Writes OUT_VERSIONS/<uid>/r100.mp4 (crop, libx264 crf 18), r100.wav (16 kHz mono),
swap.mp4 (symlink to r100.mp4), swap.wav (partner audio), and OUT_VERSIONS/design_manifest[_iofk].csv.
Env: CLIP_TABLE, CLIPS, SW (software dir with syncnet_python), SFD (sfd_face.pth), OUT_VERSIONS,
SHARD i/k, LIMIT (clips per language, 0 = all). Resumable. Runs on GPU or CPU.
"""
import csv, os, subprocess, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.interpolate import interp1d
from scipy.io import wavfile

FPS, SR, SEG = 25, 16000, 5.2
FIXLEN = int(os.environ.get("FIXLEN", "125"))
CLIP_DIRS = [Path(p) for p in os.environ.get("CLIP_DIRS", os.environ["CLIPS"]).split(":") if p]


def src(uid):
    for d in CLIP_DIRS:
        if (d / f"{uid}.mp4").exists():
            return d / f"{uid}.mp4"
    return CLIP_DIRS[0] / f"{uid}.mp4"

SW, CLIPS, OUTV = Path(os.environ["SW"]), Path(os.environ["CLIPS"]), Path(os.environ["OUT_VERSIONS"])
OUTV.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
LIMIT = int(os.environ.get("LIMIT", "0"))

sys.path.insert(0, str(SW / "syncnet_python"))
_w = SW / "syncnet_python/detectors/s3fd/weights/sfd_face.pth"
if not _w.exists() and os.environ.get("SFD"):
    _w.parent.mkdir(parents=True, exist_ok=True); os.symlink(os.environ["SFD"], _w)
from detectors import S3FD  # noqa: E402
_cwd = os.getcwd(); os.chdir(SW / "syncnet_python"); DET = S3FD(device=DEV); os.chdir(_cwd)


def read_frames(p):
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def iou(a, b):
    xa, ya, xb, yb = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def track(frames_bgr, num_failed=25, min_track=25, min_face=40):      # = rep_judges.track
    faces = []
    for fi, fr in enumerate(frames_bgr):
        dets = DET.detect_faces(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), conf_th=0.9, scales=[0.25])
        faces.append([dict(frame=fi, bbox=b[:4].tolist()) for b in dets])
    tracks = []
    while True:
        tr = []
        for ff in faces:
            for face in list(ff):
                if not tr:
                    tr.append(face); ff.remove(face)
                elif face["frame"] - tr[-1]["frame"] <= num_failed:
                    if iou(face["bbox"], tr[-1]["bbox"]) > 0.5:
                        tr.append(face); ff.remove(face)
                        continue
                else:
                    break
        if not tr:
            break
        if len(tr) > min_track:
            fn = np.array([f["frame"] for f in tr]); bb = np.array([f["bbox"] for f in tr])
            fi = np.arange(fn[0], fn[-1] + 1)
            bi = np.stack([interp1d(fn, bb[:, k])(fi) for k in range(4)], 1)
            if max(np.mean(bi[:, 2] - bi[:, 0]), np.mean(bi[:, 3] - bi[:, 1])) > min_face:
                tracks.append((fi, bi, len(tr)))
    if not tracks:
        return None
    fi, bi, ndet = max(tracks, key=lambda t: len(t[0]))
    return fi, bi, ndet / len(frames_bgr)


def crop(frames_bgr, fi, bi, cs=0.4):                                   # = rep_judges.crop
    s = signal.medfilt(np.maximum(bi[:, 3] - bi[:, 1], bi[:, 2] - bi[:, 0]) / 2, 13)
    y = signal.medfilt((bi[:, 1] + bi[:, 3]) / 2, 13)
    x = signal.medfilt((bi[:, 0] + bi[:, 2]) / 2, 13)
    out = []
    for k, f in enumerate(fi):
        bs = s[k]; bsi = int(bs * (1 + 2 * cs))
        im = np.pad(frames_bgr[f], ((bsi, bsi), (bsi, bsi), (0, 0)), "constant", constant_values=(110, 110))
        my, mx = y[k] + bsi, x[k] + bsi
        face = im[int(my - bs):int(my + bs * (1 + 2 * cs)), int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
        out.append(cv2.resize(face, (224, 224)))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.avi")
        vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"XVID"), FPS, (224, 224))
        for o in out:
            vw.write(o)
        vw.release()
        return read_frames(p)


def load_clip(uid):
    """First SEG seconds of video (25 fps) and audio (16 kHz mono) on the container's common clock.
    ffmpeg puts the earliest stream start at 0 and `fps=start_time=0` / `aresample first_pts=0` pad the later stream,
    so a stream that starts late is not silently shifted onto the other one. (The 34_mt_versions loader read frames
    with cv2 and audio from the stream start, which mis-aligned TalkVid and MultiTalk clips by 2 to 10 frames,
    language-dependently; found 27 Nov by comparing SyncNet offsets with the 06_preprocess versions.)"""
    p = src(uid)
    cap = cv2.VideoCapture(str(p)); w, h = int(cap.get(3)), int(cap.get(4)); cap.release()
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(p), "-t", str(SEG), "-vf", f"fps={int(FPS)}:start_time=0",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    fr = list(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3))
    au = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(p), "-t", str(SEG), "-af", f"aresample={SR}:async=1:first_pts=0",
                         "-ac", "1", "-f", "s16le", "-"], capture_output=True).stdout
    return fr[:int(round(SEG * FPS))], np.frombuffer(au, dtype=np.int16).copy()[:int(SEG * SR)]


def write_mp4(frames, dst, crf=18):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", str(crf),
                          "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg encode failed")


# Same sample and partner rule as 20_rep_judges.sbatch + rep_judges.py.
t = pd.read_csv(os.environ["CLIP_TABLE"], dtype={"uid": str, "speaker_id": str})
S = pd.DataFrame(dict(uid=t.uid, lang=t.lang, youtube_id=t.video_id, speaker_id=t.speaker_id, dataset=t.dataset))
S["rank"] = S.groupby(["dataset", "lang"]).cumcount()
have = [src(u).exists() for u in S.uid]
print(f"device {DEV}; table {len(S)} clips, {sum(have)} found under {CLIP_DIRS}", flush=True)
S = S[have].sort_values(["dataset", "lang", "rank"]).reset_index(drop=True)
partner = {}
for ds, g in S.groupby("dataset"):          # partner: same dataset, another speaker, any language, seeded order
    rows = g.sample(frac=1, random_state=0).to_dict("records")
    for i, r in enumerate(rows):
        for j in range(1, len(rows)):
            q = rows[(i + j) % len(rows)]
            if q["speaker_id"] != r["speaker_id"] and q["youtube_id"] != r["youtube_id"]:
                partner[r["uid"]] = q["uid"]; break
S = S[S.index % sk == si]
if LIMIT:
    S = S.groupby(["dataset", "lang"]).head(LIMIT)

man = OUTV / f"design_manifest{'' if sk == 1 else f'_{si}of{sk}'}.csv"
cols = ["uid", "lang", "partner", "face_rate", "n_frames", "track_start", "sec", "error"]
done = set(pd.read_csv(man, dtype=str).uid) if man.exists() else set()
fo = open(man, "a", newline=""); w = csv.writer(fo)
if not done:
    w.writerow(cols)
T0 = time.time()
for n, r in enumerate(S.itertuples(), 1):
    if r.uid in done:
        continue
    t1, d = time.time(), OUTV / r.uid
    pu = partner.get(r.uid, "")
    try:
        fr, au = load_clip(r.uid)
        tk = track(fr)
        if tk is None:
            w.writerow([r.uid, r.lang, pu, 0, len(fr), "", "", "no face track"]); fo.flush(); continue
        fi, bi, rate = tk
        crops = crop(fr, fi, bi)
        if len(crops) < FIXLEN:
            w.writerow([r.uid, r.lang, pu, f"{rate:.4g}", len(crops), int(fi[0]), "", f"short track {len(crops)} < {FIXLEN}"]); fo.flush(); continue
        crops = crops[:FIXLEN]
        a0 = int(fi[0] / FPS * SR); a1 = a0 + int(round(FIXLEN / FPS * SR))
        d.mkdir(parents=True, exist_ok=True)
        write_mp4(crops, d / "r100.mp4")
        wavfile.write(d / "r100.wav", SR, au[a0:a1])
        if pu:
            xs = load_clip(pu)[1][a0:a1]
            xs = np.pad(xs, (0, max(0, (a1 - a0) - len(xs))))
            wavfile.write(d / "swap.wav", SR, xs.astype(np.int16))
            (d / "swap.mp4").unlink(missing_ok=True); os.symlink("r100.mp4", d / "swap.mp4")
        w.writerow([r.uid, r.lang, pu, f"{rate:.4g}", len(crops), int(fi[0]), f"{time.time() - t1:.1f}", ""])
    except Exception as e:                                               # noqa: BLE001
        w.writerow([r.uid, r.lang, pu, "", "", "", "", f"{type(e).__name__}: {e}"[:120]])
    fo.flush()
    if n % 25 == 0:
        print(f"{n}/{len(S)} clips, {time.time() - T0:.0f}s", flush=True)
fo.close()
m = pd.read_csv(man)
print("done:", len(m), "clips;", int(m.error.isna().sum()), "materialised;",
      m.error.value_counts().head(5).to_dict(), flush=True)
