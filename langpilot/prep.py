"""Crop faces and compute mel spectrograms for the pilot's raw clips (CPU; research/langpilot/PREREG.md).

usage: python prep.py UTTS_CSV TRACKS_NPZ RAW_DIR CROP_DIR SHARD(i/k) [N_PROC]

Per clip: decode at 25 fps (VoxBlink2's frame rate, so frame i matches track row i); scale
VoxBlink2's face boxes from its <=720p frame to ours (box_scale = our height / 720 when the
track does not fit our frame as is, as in the wave 2 downloader); smooth each box coordinate
over 5 frames; square crop on the box centre, side = max(w, h); resize to 96x96 (BGR, as in
Wav2Lip); keep the lower half (48x96). Audio: 16 kHz mono, Wav2Lip's mel (80 x 80 fps).
Face check (rule added 7 Dec after a contact sheet of the first crops, before any training): OpenCV's Haar
detector on 5 evenly spaced frames must find a face overlapping the scaled track box (IoU >= 0.3) in >= 3
of them; when the track fits both unscaled and scaled (a <720p source) the better scale is kept. Drops
cuts, overlays, animated characters and wrong start times. face_iou column = share of the 5 frames that
pass; pass rates are reported per language.
Writes CROP_DIR/<uid>.npz (frames uint8 [n, 48, 96, 3], mel float16 [80, m]) and
CROP_DIR/_prep_<i>of<k>.csv (uid, ok, error, n_frames, box_scale, oob_frac, src_h).
A clip fails if more than 10% of its tracked boxes fall outside our frame after scaling.
"""
import csv, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

utts_csv, tracks_npz, raw, crop = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
si, sk = (int(x) for x in sys.argv[5].split("/"))
nproc = int(sys.argv[6]) if len(sys.argv) > 6 else 8
crop.mkdir(parents=True, exist_ok=True)
_MEL = None


def w2l_mel(x):
    """Wav2Lip audio.melspectrogram (same port as hpc_next/judges_extra.py)."""
    global _MEL
    import librosa
    from scipy import signal
    if _MEL is None:
        _MEL = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    D = librosa.stft(y=signal.lfilter([1, -0.97], [1], x), n_fft=800, hop_length=200, win_length=800)
    S = 20 * np.log10(np.maximum(1e-5, _MEL @ np.abs(D))) - 20
    return np.clip(8 * ((S + 100) / 100) - 4, -4, 4).astype(np.float32)


def decode(p):
    q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip().split(",")
    w, h = int(q[0]), int(q[1])
    v = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(p), "-vf", "fps=25", "-f", "rawvideo",
                        "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    fr = np.frombuffer(v, np.uint8).reshape(-1, h, w, 3)
    a = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(p), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                       capture_output=True).stdout
    return fr, np.frombuffer(a, np.int16).astype(np.float32) / 32768, w, h


def smooth(x, k=5):
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(x.shape[1])], 1)


def iou(b, d):
    ax0, ay0, ax1, ay1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    bx0, by0, bx1, by1 = d[0], d[1], d[0] + d[2], d[1] + d[3]
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    u = b[2] * b[3] + d[2] * d[3] - iw * ih
    return float(iw * ih / u) if u > 0 else 0.0


HAAR = None


def one(args):
    global HAAR
    import cv2
    if HAAR is None:
        HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    uid, track = args
    dst = crop / f"{uid}.npz"
    try:
        fr, au, w, h = decode(raw / f"{uid}.mp4")
        tr = track.astype(np.float32)                          # x, y, w, h in VoxBlink2's frame
        fits = (tr[:, 0] + tr[:, 2]).max() <= w * 1.02 and (tr[:, 1] + tr[:, 3]).max() <= h * 1.02
        cands = [1.0] if h >= 720 else ([1.0, h / 720] if fits else [h / 720])
        # face check on 5 evenly spaced frames: OpenCV's Haar detector must find a face overlapping the
        # scaled track box (IoU >= 0.3) in >= 3 of them. It picks the scale when both fit, and drops clips
        # whose track does not hold a real face (cuts, overlays, animated characters, wrong start times).
        nn_ = min(len(fr), len(tr)); ks = np.linspace(0, nn_ - 1, 5).astype(int)
        dets = [HAAR.detectMultiScale(cv2.cvtColor(fr[k], cv2.COLOR_BGR2GRAY), 1.1, 4, minSize=(20, 20)) for k in ks]
        hits = [np.mean([max([iou(tr[k] * c, d) for d in dk], default=0.0) >= 0.3 for k, dk in zip(ks, dets)]) for c in cands]
        sc = cands[int(np.argmax(hits))]; fiou = float(max(hits))
        if fiou < 0.6:
            return uid, 0, "no face in track", len(fr), round(sc, 3), "", h, round(fiou, 2)
        tr = smooth(tr * sc)
        n = min(len(fr), len(tr))
        if n < 40 or len(au) < 16000:
            return uid, 0, "too short", n, sc, "", h, fiou
        x0, y0, bw, bh = tr[:n, 0], tr[:n, 1], tr[:n, 2], tr[:n, 3]
        oob = ((x0 < -0.02 * w) | (y0 < -0.02 * h) | (x0 + bw > 1.02 * w) | (y0 + bh > 1.02 * h)).mean()
        if oob > 0.1:
            return uid, 0, "box outside frame", n, sc, round(float(oob), 3), h, fiou
        side = np.maximum(bw, bh); cx, cy = x0 + bw / 2, y0 + bh / 2
        out = np.empty((n, 48, 96, 3), np.uint8)
        for i in range(n):
            s = max(int(round(side[i])), 8)
            l, t = int(round(cx[i] - s / 2)), int(round(cy[i] - s / 2))
            pad = s
            img = cv2.copyMakeBorder(fr[i], pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            face = img[t + pad:t + pad + s, l + pad:l + pad + s]
            out[i] = cv2.resize(face, (96, 96), interpolation=cv2.INTER_AREA)[48:]
        mel = w2l_mel(au[: int(round(n / 25 * 16000))])
        np.savez(dst, frames=out, mel=mel.astype(np.float16))
        return uid, 1, "", n, round(sc, 3), round(float(oob), 3), h, round(fiou, 3)
    except Exception as e:
        return uid, 0, f"{type(e).__name__}: {e}"[:160], "", "", "", "", ""


rows = [r for r in csv.DictReader(open(utts_csv)) if (raw / f"{r['uid']}.mp4").exists()]
rows = [r for j, r in enumerate(sorted(rows, key=lambda r: r["uid"])) if j % sk == si]
st = crop / f"_prep_{si}of{sk}.csv"
seen = {r["uid"] for r in csv.DictReader(open(st))} if st.exists() else set()
tracks = np.load(tracks_npz)
todo = [(r["uid"], tracks[r["uid"]]) for r in rows if r["uid"] not in seen]
print(f"shard {si}/{sk}: {len(rows)} raw clips, {len(todo)} to prepare", flush=True)
with open(st, "a", newline="") as f, ProcessPoolExecutor(nproc) as ex:
    wr = csv.writer(f)
    if not seen:
        wr.writerow(["uid", "ok", "error", "n_frames", "box_scale", "oob_frac", "src_h", "face_frac"])
    for i, res in enumerate(ex.map(one, todo, chunksize=8), 1):
        wr.writerow(res)
        if i % 500 == 0:
            f.flush(); print(i, "prepared", flush=True)
