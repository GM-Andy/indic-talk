"""Score MultiTalk clips with SyncNet v2, StableSyncNet and Synchformer (PREREG_REPLICATION.md).

Usage: python rep_judges.py --clips DIR --sample mt_sample.csv --out judges.csv
                            --sw SOFTWARE_DIR --w WEIGHTS_DIR [--limit N] [--shard i/k]
SOFTWARE_DIR holds syncnet_python (907c0b5), LatentSync (a229c39), Synchformer (b66668a).
WEIGHTS_DIR holds syncnet_v2.model, sfd_face.pth, stable_syncnet.pt, sy.pt, sy_cfg.yaml.

Per clip: S3FD tracking and 224 crops as in syncnet_python run_pipeline.py (scale 0.25,
conf 0.9, IoU 0.5 tracking, median-13 smoothing, crop_scale 0.4, XVID round trip). Every
judge sees the same crop video. Scores the true pair and one swapped-audio pair (audio
from the next clip of the same language from a different video). Synchformer is also run
on the full 512 frame resized to 256 (its official example.py input), as "synchformer_full".
Resumable: clips already in --out are skipped.
"""
import argparse, csv, math, os, subprocess, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import signal
from scipy.interpolate import interp1d
from scipy.io import wavfile

ap = argparse.ArgumentParser()
ap.add_argument("--clips", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sw", required=True)
ap.add_argument("--w", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--only-syncnet", action="store_true", help="skip StableSyncNet and Synchformer (offset checks on CPU)")
ap.add_argument("--skip", default="", help="judges CSV from an earlier batch; its uids are not rescored")
A = ap.parse_args()
SW, W, CLIPS = Path(A.sw), Path(A.w), Path(A.clips)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FPS, SR, SEG = 25, 16000, 5.2
T0 = time.time()

# ------------------------------------------------------------------ SyncNet v2 + S3FD
sys.path.insert(0, str(SW / "syncnet_python"))
from SyncNetInstance import SyncNetInstance, calc_pdist  # noqa: E402
import python_speech_features  # noqa: E402
from detectors import S3FD  # noqa: E402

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
    """Exact SyncNetInstance.evaluate maths -> (LSE-C, LSE-D, offset frames)."""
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
    return float(torch.median(md) - mv), float(mv), float(vshift - mi)


# ------------------------------------------------------------------ StableSyncNet + Synchformer
LS, SYD = SW / "LatentSync", SW / "Synchformer"
sys.path[:0] = [str(SYD), str(LS)]
_cwd = os.getcwd(); os.chdir(LS)
from omegaconf import OmegaConf  # noqa: E402
from einops import rearrange  # noqa: E402
import torchvision  # noqa: E402
from latentsync.models.stable_syncnet import StableSyncNet  # noqa: E402
from latentsync.utils.audio import melspectrogram  # noqa: E402
os.chdir(_cwd)
sys.path.insert(0, str(SYD / "model/modules/feat_extractors/visual"))
from utils.utils import instantiate_from_config  # noqa: E402

HALF = DEV == "cuda"
scfg = OmegaConf.load(LS / "configs/syncnet/syncnet_16_pixel_attn.yaml")
ssn = StableSyncNet(OmegaConf.to_container(scfg.model)).to(DEV)
sd = torch.load(W / "stable_syncnet.pt", map_location="cpu", weights_only=True)
ssn.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
ssn = (ssn.half() if HALF else ssn.float()).eval()
DT = torch.float16 if HALF else torch.float32
NF, VS, MEL = int(scfg.data.num_frames), 15, 80
MELW, RES = math.ceil(NF / 5 * 16), int(scfg.data.resolution)
emb = lambda net, x: torch.nn.functional.normalize(net(x).reshape(x.shape[0], -1).float(), dim=1)


@torch.no_grad()
def stable_prep(crops):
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
def stable_score(prep, audio_i16):
    ve, i0, i1 = prep
    mel = melspectrogram(audio_i16.astype(np.float32) / 32768)
    Tm = mel.shape[1]
    if Tm < MELW:
        mel = np.pad(mel, ((0, 0), (0, MELW - Tm))); Tm = MELW
    # Each distinct mel window is embedded once and reused across the 31 shifts (same maths as
    # embedding per shift; fp16 batching changes scores by < 1e-4, offsets unchanged).
    st = np.array([[max(0, min(int(MEL * (i + d) / FPS), Tm - MELW)) for i in range(i0, i1)]
                   for d in range(-VS, VS + 1)])
    uniq, inv = np.unique(st, return_inverse=True)
    ae = torch.cat([emb(ssn.audio_encoder, torch.from_numpy(np.stack([mel[:, s:s + MELW] for s in uniq[b:b + 512]]))
                        .unsqueeze(1).to(DEV, DT)) for b in range(0, len(uniq), 512)])
    ae = ae[torch.from_numpy(inv.reshape(st.shape)).to(ae.device)]          # [shifts, T, D]
    ds = (1 - (ve.unsqueeze(0) * ae).sum(-1)).mean(1).cpu().numpy()
    k = int(ds.argmin())
    return float(np.median(ds) - ds.min()), float(ds.min()), float(VS - k)


cfg = OmegaConf.load(W / "sy_cfg.yaml")
for k in ("afeat_extractor", "vfeat_extractor"):
    cfg.model.params[k].params.ckpt_path = None
cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
    ".modules.feature_selector.", ".sync_model.")
_cwd = os.getcwd(); os.chdir(SYD)
synch = instantiate_from_config(cfg.model)
synch.load_state_dict(torch.load(W / "sy.pt", map_location="cpu", weights_only=False)["model"])
synch = synch.to(DEV).eval()
tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
os.chdir(_cwd)
GRID = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls))
I0 = int(np.argmin(np.abs(GRID)))


@torch.no_grad()
def synch_score(frames_bgr, audio_i16):
    """-> (p of zero-offset class, max(p0, p+0.2s), predicted offset in frames, max p)."""
    v = torch.from_numpy(np.asarray(frames_bgr)[..., ::-1].copy()).permute(0, 3, 1, 2)
    a = torch.from_numpy(audio_i16.astype(np.float32) / 32768.0)
    # Short clips (< 5 s, e.g. a short face track) used to fail Synchformer's length assertion. Same fix as
    # hpc_next/08_judges.sbatch (c2467d0): crop video and audio to the common duration, loop the pair
    # together until 5 s. Clips of 5 s or more are untouched.
    need_s, dur = 5.0, min(len(a) / SR, v.shape[0] / FPS)
    if dur < need_s - 1e-6:
        nf, ns = int(dur * FPS), int(dur * SR)
        reps = int(math.ceil(need_s / dur))
        v = v[:nf].repeat(reps, 1, 1, 1)[:int(round(need_s * FPS))]
        a = a[:ns].repeat(reps)[:int(need_s * SR)]
    item = dict(video=v, audio=a, meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.autocast("cuda", enabled=HALF and bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV).float(), b["audio"].to(DEV).float())
    p = torch.softmax(logits[0].float(), -1).cpu().numpy()
    return float(p[I0]), float(max(p[I0], p[I0 + 1])), float(GRID[int(p.argmax())] * FPS), float(p.max())


# ------------------------------------------------------------------ data
def load_clip(uid):
    p = CLIPS / f"{uid}.mp4"
    fr = read_frames(p)
    raw = subprocess.run(["ffmpeg", "-v", "quiet", "-i", str(p), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                         capture_output=True).stdout
    au = np.frombuffer(raw, dtype=np.int16).copy()
    n = int(round(SEG * FPS))
    return fr[:n], au[:int(SEG * SR)]


S = pd.read_csv(A.sample)
S = S[[(CLIPS / f"{u}.mp4").exists() for u in S.uid]].sort_values(["lang", "rank"]).reset_index(drop=True)
partner = {}
for lang, g in S.groupby("lang"):
    rows = g.to_dict("records")
    for i, r in enumerate(rows):
        for j in range(1, len(rows)):
            q = rows[(i + j) % len(rows)]
            if q["youtube_id"] != r["youtube_id"]:
                partner[r["uid"]] = q["uid"]; break
si, sk = map(int, A.shard.split("/"))
if A.skip:
    _sk = set(pd.read_csv(A.skip).uid)
    S = S[~S.uid.isin(_sk)].reset_index(drop=True)
S = S[S.index % sk == si]
if A.limit:
    S = S.groupby("lang").head(A.limit)

COLS = ["uid", "lang", "pair", "partner", "judge", "score", "dist", "pred_offset", "p0_or_next",
        "face_rate", "n_frames", "sec", "error"]
out = Path(A.out)
done = set(pd.read_csv(out).uid) if out.exists() else set()
fo = open(out, "a", newline=""); w = csv.writer(fo)
if not done:
    w.writerow(COLS)
print(f"device {DEV}; {len(S)} clips, {len(done)} done; load {time.time() - T0:.0f}s", flush=True)


def fmt(x):
    return "" if x is None or not np.isfinite(x) else f"{x:.6g}"


for n, r in enumerate(S.itertuples(), 1):
    if r.uid in done:
        continue
    t = time.time()
    try:
        fr, au = load_clip(r.uid)
        tk = track(fr)
        if tk is None:
            w.writerow([r.uid, r.lang, "true", "", "track", "", "", "", "", 0, len(fr), "", "no face track"]); fo.flush()
            continue
        fi, bi, rate = tk
        crops = crop(fr, fi, bi)
        a0 = int(fi[0] / FPS * SR); a1 = int((fi[-1] + 1) / FPS * SR)
        aud_t = au[a0:a1]
        pu = partner.get(r.uid)
        aud_s = load_clip(pu)[1][a0:a1] if pu else None
        if aud_s is not None and len(aud_s) < len(aud_t):
            aud_s = np.pad(aud_s, (0, len(aud_t) - len(aud_s)))
        feats = syncnet_feats(crops)
        sp = None if A.only_syncnet else stable_prep(crops)
        full = [cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA) for f in fr]
        for pair, aud, pid in (("true", aud_t, ""), ("swap", aud_s, pu)):
            if aud is None:
                continue
            c, d, o = syncnet_score(feats, aud)
            w.writerow([r.uid, r.lang, pair, pid, "syncnet_v2", fmt(c), fmt(d), fmt(o), "", fmt(rate), len(crops), "", ""])
            if sp is not None:
                c, d, o = stable_score(sp, aud)
                w.writerow([r.uid, r.lang, pair, pid, "stable_syncnet", fmt(c), fmt(d), fmt(o), "", fmt(rate), len(crops), "", ""])
            sy_jobs = [("synchformer", crops, aud),
                       ("synchformer_full", full, (au if pair == "true" else load_clip(pu)[1]))]
            for name, frames, audx in ([] if A.only_syncnet else sy_jobs):
                try:
                    p0, p01, o, pm = synch_score(frames, audx)
                    w.writerow([r.uid, r.lang, pair, pid, name, fmt(p0), fmt(pm), fmt(o), fmt(p01), fmt(rate), len(frames), "", ""])
                except Exception as e:
                    w.writerow([r.uid, r.lang, pair, pid, name, "", "", "", "", fmt(rate), len(frames), "", f"{type(e).__name__}: {e}"[:100]])
        w.writerow([r.uid, r.lang, "meta", "", "timing", "", "", "", "", fmt(rate), len(crops), f"{time.time() - t:.2f}", ""])
    except Exception as e:
        w.writerow([r.uid, r.lang, "true", "", "error", "", "", "", "", "", "", "", f"{type(e).__name__}: {e}"[:120]])
        if DEV == "cuda":
            torch.cuda.empty_cache()
    fo.flush()
    if n % 25 == 0:
        print(f"{n}/{len(S)} clips, {time.time() - T0:.0f}s", flush=True)
print("done", time.time() - T0, flush=True)
