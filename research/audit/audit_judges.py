"""Experiment 3: the audit table. Every judge, real clips, inserted offsets and wrong audio.

Per clip (raw 5.2 s mp4): S3FD track and 224 face crop exactly as replication/rep_judges.py
(syncnet_python run_pipeline recipe, XVID round trip); audio cut to the track span. Every judge
sees the same crops. Audio conditions, each scored by every judge:
  shift s in SHIFTS frames (default 0,+-1,+-3,+-5,+-10; s > 0 = audio delayed, zero padded)
  os  audio of another speaker, same language (next clip in table order from another cluster)
  ss  audio of the same speaker from a different clip (VoxBlink2: a different video), if any
Judges (normal readout; higher = more in sync for every score):
  syncnet_v2       LSE-C (median minus min of the offset-averaged distance, +-15 frames)
  stable_syncnet   same construction on StableSyncNet (LatentSync 1.5+)
  synchformer      Synchformer LRS3 ckpt 23-12-23T18-33-57 on the crops; score = p(offset 0)
  synchformer_full same ckpt on the full frame resized to 256 (its example.py input)
  synchformer_as   Synchformer AudioSet ckpt 24-01-04T16-39-21 (MMAudio DeSync); p(offset 0)
  wav2lip_expert   Wav2Lip SyncNet_color on the tight face box inside the crop, LSE-C construction
  avh_*            AV-HuBERT unimodal passes (AVS_u), LSE-C construction: en (LRS3 base),
                   vox (VoxCeleb2 base), ja (ReazonSpeech base), large_vsr (large, Vox 433h)
pred_offset: the judge's own offset estimate in frames (Synchformer: argmax class x 25).
Synchformer's classes are 0.2 s apart, so shifts of 1 and 3 frames fall inside its zero class.

Usage: python audit_judges.py --table T.csv --out OUT.csv --sw SOFTWARE --w WEIGHTS --jw JUDGES_W
       [--shard i/k] [--limit N] [--judges a,b] [--shifts 0,1,-1,...]
T.csv: uid, lang, dataset, cluster, path (raw mp4). Resumable per clip.
"""
import argparse, csv, math, os, subprocess, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.interpolate import interp1d

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sw", required=True, help="dir with syncnet_python, LatentSync, Synchformer")
ap.add_argument("--w", required=True, help="dir with syncnet_v2.model, sfd_face.pth, stable_syncnet.pt")
ap.add_argument("--jw", required=True, help="extra judge weights (lipsync_expert.pth, Wav2Lip/, hf/)")
ap.add_argument("--hpcnext", default=str(Path(__file__).resolve().parents[2] / "hpc_next"))
ap.add_argument("--clips", default="", help="replaces a leading CLIPS/ in table paths")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--limit", type=int, default=0, help="clips per (dataset, lang); 0 = all")
ap.add_argument("--judges", default="")
ap.add_argument("--shifts", default="0,1,-1,3,-3,5,-5,10,-10")
A = ap.parse_args()
SW, W, JW = Path(A.sw), Path(A.w), Path(A.jw)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HALF = DEV == "cuda"
FPS, SR, SEG = 25, 16000, 5.2
SHIFTS = [int(x) for x in A.shifts.split(",")]
T0 = time.time()
sys.path.insert(0, A.hpcnext)
import common                                       # noqa: E402  (MediaPipe landmarks)
import judges_extra as J                            # noqa: E402

# ------------------------------------------------------------------ SyncNet v2 + S3FD (rep_judges.py)
import python_speech_features                       # noqa: E402
sys.path.insert(0, str(SW / "syncnet_python"))
from SyncNetInstance import SyncNetInstance, calc_pdist  # noqa: E402
from detectors import S3FD                          # noqa: E402

SN = SyncNetInstance(device=DEV)
SN.loadParameters(str(W / "syncnet_v2.model"))
SN.__S__.to(DEV).eval()

_wdst = SW / "syncnet_python/detectors/s3fd/weights/sfd_face.pth"
if not (_wdst.exists() and _wdst.stat().st_size > 1_000_000):  # Kaggle turns dangling links into empty files
    _wdst.parent.mkdir(parents=True, exist_ok=True)
    if _wdst.exists() or _wdst.is_symlink():
        _wdst.unlink()
    try:
        os.symlink(W / "sfd_face.pth", _wdst)
    except FileExistsError:  # another shard got there first
        pass
_cwd = os.getcwd(); os.chdir(SW / "syncnet_python"); DET = S3FD(device=DEV); os.chdir(_cwd)


def s3fd(image_rgb):
    return DET.detect_faces(image_rgb, conf_th=0.9, scales=[0.25])


def iou(a, b):
    xa, ya, xb, yb = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    return inter / float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def track(frames_bgr, num_failed=25, min_track=25, min_face=40):
    """Longest IoU track (run_pipeline.track_shot logic) -> frame idx, bboxes, face_rate."""
    faces = []
    for fi, fr in enumerate(frames_bgr):
        faces.append([dict(frame=fi, bbox=b[:4].tolist()) for b in s3fd(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))])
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


def crop(frames_bgr, fi, bi, cs=0.4):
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
    # XVID round trip, as run_pipeline writes and run_syncnet reads an .avi
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "c.avi")
        vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"XVID"), FPS, (224, 224))
        for o in out:
            vw.write(o)
        vw.release()
        return read_frames(p)


def read_frames(p):
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


@torch.no_grad()
def syncnet_feats(crops):
    im = np.stack(crops, axis=3)[None].transpose(0, 3, 4, 1, 2)
    imtv = torch.from_numpy(im.astype(np.float32))
    last = len(crops) - 5
    feats = []
    for i in range(0, last, 20):
        b = [imtv[:, :, v:v + 5] for v in range(i, min(last, i + 20))]
        feats.append(SN.__S__.forward_lip(torch.cat(b, 0).to(DEV)).cpu())
    return torch.cat(feats, 0)


@torch.no_grad()
def syncnet_score(im_feat_all, audio_i16, vshift=15):
    """Exact SyncNetInstance.evaluate maths -> (LSE-C, pred offset, LSE-D at offset 0)."""
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio_i16, SR))])
    cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
    n = min(im_feat_all.shape[0] + 5, math.floor(len(audio_i16) / 640))
    last = n - 5
    cc = []
    for i in range(0, last, 20):
        b = [cct[:, :, :, v * 4:v * 4 + 20] for v in range(i, min(last, i + 20))]
        cc.append(SN.__S__.forward_aud(torch.cat(b, 0).to(DEV)).cpu())
    cc = torch.cat(cc, 0)
    dists = calc_pdist(im_feat_all[:last], cc, vshift=vshift)
    md = torch.mean(torch.stack(dists, 1), 1)
    mv, mi = torch.min(md, 0)
    return float(torch.median(md) - mv), float(vshift - mi), float(md[vshift])


# ------------------------------------------------------------------ StableSyncNet (rep_judges.py)
LS = SW / "LatentSync"
sys.path.insert(0, str(LS))
_cwd = os.getcwd(); os.chdir(LS)
from omegaconf import OmegaConf                     # noqa: E402
from einops import rearrange                        # noqa: E402
from latentsync.models.stable_syncnet import StableSyncNet  # noqa: E402
from latentsync.utils.audio import melspectrogram   # noqa: E402
os.chdir(_cwd)
scfg = OmegaConf.load(LS / "configs/syncnet/syncnet_16_pixel_attn.yaml")
NF, VS, MEL = int(scfg.data.num_frames), 15, 80
MELW, RES = math.ceil(NF / 5 * 16), int(scfg.data.resolution)
DT = torch.float16 if HALF else torch.float32
emb = lambda net, x: torch.nn.functional.normalize(net(x).reshape(x.shape[0], -1).float(), dim=1)


def load_ssn():
    m = StableSyncNet(OmegaConf.to_container(scfg.model)).to(DEV)
    sd = torch.load(W / "stable_syncnet.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    return (m.half() if HALF else m.float()).eval()


@torch.no_grad()
def stable_prep(ssn, crops):
    pix = torch.from_numpy(np.stack([cv2.resize(c, (RES, RES)) for c in crops])).permute(0, 3, 1, 2).float() / 127.5 - 1
    pix = pix[:, :, pix.shape[2] // 2:, :]
    i0, i1 = VS, pix.shape[0] - NF - VS
    if i1 - i0 < 8:
        return None
    ve = torch.cat([emb(ssn.visual_encoder, torch.stack(
        [rearrange(pix[i:i + NF], "f c h w -> (f c) h w") for i in range(c, min(c + 16, i1))]).to(DEV, DT))
        for c in range(i0, i1, 16)])
    return ve, i0, i1


@torch.no_grad()
def stable_score(ssn, prep, audio_i16):
    ve, i0, i1 = prep
    mel = melspectrogram(audio_i16.astype(np.float32) / 32768)
    Tm = mel.shape[1]
    if Tm < MELW:
        mel = np.pad(mel, ((0, 0), (0, MELW - Tm))); Tm = MELW
    st = np.array([[max(0, min(int(MEL * (i + d) / FPS), Tm - MELW)) for i in range(i0, i1)]
                   for d in range(-VS, VS + 1)])
    uniq, inv = np.unique(st, return_inverse=True)
    ae = torch.cat([emb(ssn.audio_encoder, torch.from_numpy(np.stack([mel[:, s:s + MELW] for s in uniq[b:b + 512]]))
                        .unsqueeze(1).to(DEV, DT)) for b in range(0, len(uniq), 512)])
    ae = ae[torch.from_numpy(inv.reshape(st.shape)).to(ae.device)]
    ds = (1 - (ve.unsqueeze(0) * ae).sum(-1)).mean(1).cpu().numpy()
    k = int(ds.argmin())
    return float(np.median(ds) - ds.min()), float(VS - k), float(ds[VS])


# ------------------------------------------------------------------ Synchformer (posterior, any ckpt)
def five_sec(v, a):
    """rep_judges fix for spans under 5 s: loop video and audio together to 5 s."""
    need, dur = 5.0, min(len(a) / SR, v.shape[0] / FPS)
    if dur < need - 1e-6:
        nf, ns = int(dur * FPS), int(dur * SR); reps = int(math.ceil(need / dur))
        v = v[:nf].repeat(reps, 1, 1, 1)[:int(round(need * FPS))]
        a = a[:ns].repeat(reps)[:int(need * SR)]
    return v, a


@torch.no_grad()
def synch_post(jd, v, wav):
    a = torch.from_numpy(wav.astype(np.float32) / 32768.0)
    v, a = five_sec(v, a)
    item = dict(video=v, audio=a, meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([jd.tf(item)])
    with torch.autocast("cuda", enabled=bool(jd.cfg.training.use_half_precision) and DEV == "cuda"):
        _, logits = jd.m(b["video"].to(DEV), b["audio"].to(DEV))
    return torch.softmax(logits[0].float(), -1).cpu().numpy()


# ------------------------------------------------------------------ registry
SY = SW / "Synchformer"; HF = JW / "hf"
REG = {
    "syncnet_v2": None, "stable_syncnet": load_ssn,
    "synchformer": lambda: J.SynchformerJudge("synchformer", SY, "23-12-23T18-33-57", DEV),
    "synchformer_full": "synchformer",
    "synchformer_as": lambda: J.SynchformerJudge("synchformer_as", SY, "24-01-04T16-39-21", DEV),
    "wav2lip_expert": lambda: J.Wav2LipExpert(JW / "Wav2Lip", JW / "lipsync_expert.pth", DEV),
    "avh_base_en": lambda: J.AVHubertJudge("avh_base_en", HF / "base_lrs3_iter5", "meta", DEV),
    "avh_base_vox": lambda: J.AVHubertJudge("avh_base_vox", HF / "base_vox_iter5", "meta", DEV),
    "avh_base_ja": lambda: J.AVHubertJudge("avh_base_ja", HF / "japanese-avhubert-base", "reazon", DEV),
    "avh_large_vsr": lambda: J.AVHubertJudge("avh_large_vsr", HF / "large_vox_433h", "meta", DEV),
}
# Pilot judges trained from scratch on one language (experiment 5, langpilot/): lp_<run name>, run dir
# under $LP_RUNS. Crops follow langpilot/prep.py (square box crop, side max(w, h), 96 px, lower half),
# here on the S3FD track instead of VoxBlink2's boxes.
LP_RUNS = Path(os.environ.get("LP_RUNS", "/scratch/tanmay.mohan.ug24/indicsync_v2/langpilot/runs"))


def load_lp(name):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "langpilot"))
    from tfjudge import build
    ck = torch.load(LP_RUNS / name[3:] / "model.pt", map_location=DEV)
    m = build(ck["args"].get("arch", "syncnet"), ck["args"].get("head", "w2l")).to(DEV)
    sd = ck["model"]; sd.setdefault("log_s", m.log_s.data); sd.setdefault("b", m.b.data)
    m.load_state_dict(sd); m.eval()
    return m


def lp_crops(frames_bgr, fi, bi):
    k = np.ones(5) / 5
    sm = [np.convolve(np.pad(bi[:, j], 2, mode="edge"), k, "valid") for j in range(4)]
    out = np.empty((len(fi), 48, 96, 3), np.uint8)
    for i, f in enumerate(fi):
        x0, y0, x1, y1 = (v[i] for v in sm)
        s = max(int(round(max(x1 - x0, y1 - y0))), 8)
        l, t = int(round((x0 + x1) / 2 - s / 2)), int(round((y0 + y1) / 2 - s / 2))
        img = cv2.copyMakeBorder(frames_bgr[f], s, s, s, s, cv2.BORDER_CONSTANT)
        out[i] = cv2.resize(img[t + s:t + 2 * s, l + s:l + 2 * s], (96, 96), interpolation=cv2.INTER_AREA)[48:]
    return out


_LPMEL = None


def lp_score(m, frames, audio_i16):
    global _LPMEL
    import librosa
    from sync import clip_curve
    if _LPMEL is None:
        _LPMEL = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    x = audio_i16.astype(np.float32) / 32768
    D_ = librosa.stft(y=signal.lfilter([1, -0.97], [1], x), n_fft=800, hop_length=200, win_length=800)
    S = 20 * np.log10(np.maximum(1e-5, _LPMEL @ np.abs(D_))) - 20
    mel = np.clip(8 * ((S + 100) / 100) - 4, -4, 4).astype(np.float32)
    with torch.no_grad():
        d, _ = clip_curve(m, frames, mel, DEV)
    if d is None:
        return np.nan, np.nan, np.nan
    return float(np.median(d) - d.min()), int(np.argmin(d)) - 15, float(d[15])


NAMES = [j for j in (A.judges.split(",") if A.judges else REG)]
M = {}
for n in NAMES:
    f = (lambda n=n: load_lp(n)) if n.startswith("lp_") else REG[n]
    if callable(f):
        t = time.time(); M[n] = f(); print(f"loaded {n} in {time.time() - t:.0f}s", flush=True)
if "synchformer_full" in NAMES and "synchformer" not in M:
    M["synchformer"] = REG["synchformer"]()
NEED_LM = any(n.startswith("avh_") for n in NAMES)


# ------------------------------------------------------------------ data
def read_frames_25(path):
    """Frames at 25 fps. Clips already at 25 fps are decoded with OpenCV (as rep_judges.py); others
    (TalkVid raw clips keep their native rate) are resampled by ffmpeg's fps filter first."""
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    if abs(fps - FPS) < 0.01:
        return read_frames(path)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "v25.mp4")
        subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-i", str(path), "-an", "-vf", f"fps={FPS}",
                        "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", p], check=True)
        return read_frames(p)


def load_clip(path):
    fr = read_frames_25(path)
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True).stdout
    au = np.frombuffer(raw, dtype=np.int16).copy()
    return fr[:int(round(SEG * FPS))], au[:int(SEG * SR)]


def shifted(x, n):
    y = np.zeros_like(x)
    if n == 0:
        return x.copy()
    if n > 0:
        y[n:] = x[:len(x) - n]
    else:
        y[:n] = x[-n:]
    return y


def fit(x, n):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


T = pd.read_csv(A.table, dtype={"uid": str, "cluster": str})
T["path"] = [A.clips.rstrip("/") + p[5:] if A.clips and p.startswith("CLIPS/") else p for p in T.path]
T = T.sort_values(["dataset", "lang", "uid"]).reset_index(drop=True)
# partners: os = next clip of the same dataset and language from another cluster; ss = another clip of
# the same cluster (speaker), choosing the next one in uid order
OS, SS = {}, {}
for (ds, lg), g in T.groupby(["dataset", "lang"]):
    rows = g.to_dict("records")
    for i, r in enumerate(rows):
        for j in range(1, len(rows)):
            q = rows[(i + j) % len(rows)]
            if q["cluster"] != r["cluster"]:
                OS[r["uid"]] = q; break
for (ds, cl), g in T.groupby(["dataset", "cluster"]):
    rows = g.to_dict("records")
    if len(rows) > 1:
        for i, r in enumerate(rows):
            SS[r["uid"]] = rows[(i + 1) % len(rows)]
si, sk = map(int, A.shard.split("/"))
T = T[T.index % sk == si]
if A.limit:
    T = T.groupby(["dataset", "lang"]).head(A.limit)

COLS = ["uid", "dataset", "lang", "cond", "shift", "partner", "judge", "score", "pred_offset", "p0",
        "p_true", "dist0", "face_rate", "n_frames", "error"]
out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
done = set(pd.read_csv(out, dtype=str).uid) if out.exists() and out.stat().st_size > 0 else set()
fo = open(out, "a", newline=""); w = csv.writer(fo)
if not done:
    w.writerow(COLS)
print(f"device {DEV}; {len(T)} clips, {len(done)} done; judges {NAMES}; load {time.time() - T0:.0f}s", flush=True)
fmt = lambda x: "" if x is None or not np.isfinite(x) else f"{x:.6g}"


def row(r, cond, s, pid, judge, res, rate, nf, err=""):
    w.writerow([r.uid, r.dataset, r.lang, cond, s, pid, judge, *(fmt(v) for v in res), fmt(rate), nf, err])


for k, r in enumerate(T.itertuples(), 1):
    if r.uid in done:
        continue
    t = time.time()
    try:
        fr, au = load_clip(r.path)
        tk = track(fr)
        if tk is None:
            row(r, "meta", 0, "", "track", (np.nan,) * 5, 0, len(fr), "no face track"); fo.flush(); continue
        fi, bi, rate = tk
        crops = crop(fr, fi, bi)
        nf = len(crops)
        a0, a1 = int(fi[0] / FPS * SR), int((fi[-1] + 1) / FPS * SR)
        span = a1 - a0
        conds = [("shift", s, "", shifted(au[a0:a1], int(round(s * SR / FPS)))) for s in SHIFTS]
        for cond, P in (("os", OS.get(r.uid)), ("ss", SS.get(r.uid))):
            if P is not None:
                pa = load_clip(P["path"])[1]
                conds.append((cond, 0, P["uid"], fit(pa[a0:a1], span)))
        # full-frame audio for synchformer_full: the same conditions on the whole 5.2 s
        full_aud = {("shift", s): shifted(au, int(round(s * SR / FPS))) for s in SHIFTS}
        for cond, P in (("os", OS.get(r.uid)), ("ss", SS.get(r.uid))):
            if P is not None:
                full_aud[(cond, 0)] = fit(load_clip(P["path"])[1], len(au))
        lm = common.mp_landmarks(crops) if NEED_LM else None
        st = {}
        for n in NAMES:
            try:
                if n == "syncnet_v2":
                    st[n] = syncnet_feats(crops)
                elif n == "stable_syncnet":
                    st[n] = stable_prep(M[n], crops)
                elif n == "synchformer_full":
                    st[n] = M["synchformer"].prep_video([cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in fr])
                elif n.startswith("lp_"):
                    st[n] = st.get("_lp") if "_lp" in st else st.setdefault("_lp", lp_crops(fr, fi, bi))
                elif n == "wav2lip_expert":
                    # Wav2Lip's expert was trained on tight S3FD face boxes (bottom padded 10 px). In our
                    # 224 crop (crop_scale 0.4) the face box spans rows 0-160 and columns 32-192.
                    st[n] = M[n].prep_video([c[0:170, 32:192] for c in crops], lm)
                else:
                    st[n] = M[n].prep_video(crops, lm)
            except Exception as e:                                           # noqa: BLE001
                st[n] = e
        for cond, s, pid, wav in conds:
            for n in NAMES:
                S = st[n]
                if S is None or isinstance(S, Exception):
                    row(r, cond, s, pid, n, (np.nan,) * 5, rate, nf, f"prep: {S}"[:100]); continue
                try:
                    if n == "syncnet_v2":
                        sc, po, d0 = syncnet_score(S, wav); res = (sc, po, np.nan, np.nan, d0)
                    elif n == "stable_syncnet":
                        sc, po, d0 = stable_score(M[n], S, wav); res = (sc, po, np.nan, np.nan, d0)
                    elif n.startswith("lp_"):
                        sc, po, d0 = lp_score(M[n], S, wav); res = (sc, po, np.nan, np.nan, d0)
                    elif n.startswith("synchformer"):
                        jd = M["synchformer" if n == "synchformer_full" else n]
                        x = full_aud[(cond, s)] if n == "synchformer_full" else wav
                        p = synch_post(jd, S, x)
                        i0 = int(np.argmin(np.abs(jd.grid)))
                        it = int(np.clip(np.argmin(np.abs(jd.grid + s / FPS)), 0, len(jd.grid) - 1))
                        res = (p[i0], float(jd.grid[int(p.argmax())]) * FPS, p[i0], p[it], np.nan)
                    else:
                        sc, po, _, d0 = M[n].score(S, wav); res = (sc, po, np.nan, np.nan, d0)
                    row(r, cond, s, pid, n, res, rate, nf)
                except Exception as e:                                       # noqa: BLE001
                    row(r, cond, s, pid, n, (np.nan,) * 5, rate, nf, f"{type(e).__name__}: {e}"[:100])
                    if DEV == "cuda":
                        torch.cuda.empty_cache()
        row(r, "meta", 0, "", "timing", (time.time() - t, np.nan, np.nan, np.nan, np.nan), rate, nf)
    except Exception as e:                                                   # noqa: BLE001
        row(r, "meta", 0, "", "error", (np.nan,) * 5, np.nan, 0, f"{type(e).__name__}: {e}"[:120])
    fo.flush()
    if k % 10 == 0:
        print(f"{k}/{len(T)} clips, {time.time() - T0:.0f}s", flush=True)
print("done", time.time() - T0, flush=True)
