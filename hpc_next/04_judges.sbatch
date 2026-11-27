#!/bin/bash
# GPU job, RTX 6000 only (never the H200). For every talking clip (en/ja/ko/zh/hi): StableSyncNet
# (LatentSync's judge) confidence/offset and Synchformer offset + p of the true (zero) offset,
# each on the true audio, a 5-frame shift (0.2 s at 25 fps) and a cross-speaker swap.
# Appends to results/judges_all.csv; checkpoints every 200 clips so a killed job resumes.
# Submit: sbatch -p <GPU partition> --gres=gpu:1 04_judges.sbatch   (check with `sinfo`)
#SBATCH --job-name=indicsync_judges
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none

CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}  # TODO: adjust if conda lives elsewhere
ENV_NAME=${ENV_NAME:-indicsync2}
WORK=${WORK:-/scratch/$USER/indicsync_v2}
export LS_DIR=${LS_DIR:-$WORK/software/LatentSync} SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
export CLIPS=${CLIPS:-$WORK/clips} TMP=$WORK/tmp_judges
export SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}   # LRS3 Full Scene

REPO_DIR=${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}; export RESULTS=${RESULTS:-$REPO_DIR/results} REPO_DIR WORK
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
mkdir -p "$RESULTS" "$TMP"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
source "$CONDA_SH"; conda activate "$ENV_NAME"

python - <<'PY'
import os, sys, csv, math, subprocess
import numpy as np, pandas as pd, torch, torchvision
from einops import rearrange
from omegaconf import OmegaConf
from scipy.io import wavfile

sys.path.insert(0, os.environ["REPO_DIR"])
import common
REPO, WORK = os.environ["REPO_DIR"], os.environ["WORK"]
LS, SY, CLIPS, TMP, RESULTS = (os.environ[k] for k in ("LS_DIR", "SY_DIR", "CLIPS", "TMP", "RESULTS"))
DEV, LANGS = "cuda", ["ja", "en", "ko", "hi", "zh"]
sys.path[:0] = [SY, LS]  # Synchformer's utils/model + LatentSync's latentsync packages
os.chdir(LS)             # latentsync.utils.audio reads configs/audio.yaml at import time
from utils.utils import instantiate_from_config
from latentsync.models.stable_syncnet import StableSyncNet
from latentsync.utils.image_processor import VideoProcessor
from latentsync.utils.audio import melspectrogram

def ffmpeg(*a): subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *a], check=True)

def prep(p):  # 25 fps / 16 kHz / 256-side reencode: the input format both judges expect
    e = f"{TMP}/{os.path.basename(p)}.enc.mp4"
    ffmpeg("-i", p, "-vf", "fps=25,scale=iw*256/'min(iw,ih)':ih*256/'min(iw,ih)',crop='trunc(iw/2)'*2:'trunc(ih/2)'*2",
           "-ar", "16000", "-c:a", "aac", e)
    return e

# ---- Synchformer, mirroring the repo's example.py; 21 offset classes over +/-2 s in 0.2 s steps
EXP = os.environ["SY_CKPT"]
cfg = OmegaConf.load(f"{SY}/logs/sync_models/{EXP}/cfg-{EXP}.yaml")
for k in ("afeat_extractor", "vfeat_extractor"):  # their weights ship inside the sync ckpt
    cfg.model.params[k].params.ckpt_path = None
cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
    ".modules.feature_selector.", ".sync_model.")  # old checkpoint module name
synch = instantiate_from_config(cfg.model).to(DEV).eval()
synch.load_state_dict(torch.load(f"{SY}/logs/sync_models/{EXP}/{EXP}.pt", map_location="cpu",
                                 weights_only=False)["model"])
tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
GRID = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls))
ZERO = int(np.argmin(np.abs(GRID)))  # index of the true (zero) offset class

def synch_score(path):
    v, a, info = torchvision.io.read_video(path, pts_unit="sec")
    item = dict(video=v.permute(0, 3, 1, 2), audio=a.mean(0),
                meta={"video": {"fps": [info["video_fps"]]}, "audio": {"framerate": [info["audio_fps"]]}},
                path=path, split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.no_grad(), torch.autocast("cuda", enabled=bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV), b["audio"].to(DEV))
    p = torch.softmax(logits[0].float(), -1).cpu().numpy()
    return float(p[ZERO]), float(GRID[int(logits[0].argmax())])  # p(zero), predicted offset (s)

# ---- StableSyncNet, scored like eval/syncnet/syncnet_eval.py but with its 16-frame windows,
# mel audio and cosine distance; vshift=15 and conf = median - min, as in syncnet_python
scfg = OmegaConf.load(f"{LS}/configs/syncnet/syncnet_16_pixel_attn.yaml")  # pairs with stable_syncnet.pt
ssn = StableSyncNet(OmegaConf.to_container(scfg.model)).to(DEV).half().eval()
sd = torch.load(f"{LS}/checkpoints/stable_syncnet.pt", map_location="cpu", weights_only=True)
ssn.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
vp = VideoProcessor(int(scfg.data.resolution), DEV)  # LatentSync's insightface face alignment
NF, FPS, VS = int(scfg.data.num_frames), 25, 15
MELW, MEL = math.ceil(NF / 5 * 16), 80  # 52 mel frames per 16-frame window, 80 per second
emb = lambda net, x: torch.nn.functional.normalize(net(x).reshape(x.shape[0], -1).float(), dim=1)

def stable_score(enc):
    wav = enc + ".wav"
    ffmpeg("-i", enc, "-async", "1", "-ac", "1", "-vn", "-acodec", "pcm_s16le", "-ar", "16000", wav)
    frames = vp.affine_transform_video(enc)  # (T, 256, 256, 3) aligned face crops
    _, x = wavfile.read(wav); mel = melspectrogram(x.astype(np.float32) / 32768); os.remove(wav)
    pix = rearrange(torch.from_numpy(frames), "t h w c -> t c h w").float() / 127.5 - 1  # [-1, 1]
    pix = pix[:, :, pix.shape[2] // 2:, :]  # lower half of the face, as in eval_syncnet_acc.py
    T, Tm, i0, i1 = pix.shape[0], mel.shape[1], VS, pix.shape[0] - NF - VS
    if i1 - i0 < 8 or Tm < MELW + 4: return None  # clip too short to score
    ve = torch.cat([emb(ssn.visual_encoder, torch.stack(  # (n_windows, C) unit vectors
        [rearrange(pix[i:i + NF], "f c h w -> (f c) h w") for i in range(c, min(c + 16, i1))]
    ).half().to(DEV)) for c in range(i0, i1, 16)])
    ds = []
    for d in range(-VS, VS + 1):  # audio window start moved by d video frames
        aw = np.stack([mel[:, max(0, min(int(MEL * (i + d) / FPS), Tm - MELW)):][:MELW] for i in range(i0, i1)])
        ae = emb(ssn.audio_encoder, torch.from_numpy(aw).unsqueeze(1).half().to(DEV))
        ds.append((1 - (ve * ae).sum(1)).mean().item())
    ds = np.array(ds)
    k = int(ds.argmin())  # conf = depth of the dip; offset sign matches syncnet_python
    return float(np.median(ds) - ds.min()), float(VS - k)

# ---- clips: one shared selection rule in common.select_clips
sel = common.select_clips()
sel["gender"] = sel.gender.fillna("Unknown")
print(f"selected clips on disk: {len(sel)}", flush=True)
donor = {}  # deterministic swap partner: same language and gender, different speaker
for _, sub in sel.groupby(["group", "gender"]):
    uids, spk = list(sub.uid), list(sub.speaker_id)
    for i, u in enumerate(uids):
        donor[u] = next((uids[(i + s) % len(uids)] for s in (1, 2, 3)
                         if spk[(i + s) % len(uids)] != spk[i]), None)

OUT = f"{RESULTS}/judges_all.csv"
done = ({(r.uid, r.judge, r.variant) for r in pd.read_csv(OUT, dtype=str, on_bad_lines="skip").itertuples()} if os.path.exists(OUT) else set())
fo, w = open(OUT, "a", newline=""), csv.writer(fo)
if not done:
    w.writerow(["uid", "judge", "variant", "score", "offset", "error"])

def put(uid, judge, variant, res=None, err=""):
    w.writerow([uid, judge, variant] + ([f"{res[0]:.6g}", f"{res[1]:.6g}", ""] if res else ["", "", err]))
    fo.flush()

def neg(dst, *args):  # build a negative variant once; .part rename avoids half files after a kill
    try:
        if not os.path.exists(dst):
            ffmpeg(*args, dst + ".part"); os.replace(dst + ".part", dst)
        return True
    except Exception:
        return False

for n, r in enumerate(sel.itertuples(), 1):
    variants = [("true", f"{CLIPS}/{r.uid}.mp4")]
    sh, sw = f"{TMP}/{r.uid}.shift5.mp4", f"{TMP}/{r.uid}.swap.mp4"
    if neg(sh, "-i", f"{CLIPS}/{r.uid}.mp4", "-af", "adelay=200:all=1", "-c:v", "copy"):  # 5 frames at 25 fps
        variants.append(("shift5", sh))
    dn = donor.get(r.uid)
    if dn and neg(sw, "-i", f"{CLIPS}/{r.uid}.mp4", "-i", f"{CLIPS}/{dn}.mp4",
                  "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-shortest"):
        variants.append(("swap", sw))
    for vname, vpath in variants:
        try:
            enc = prep(vpath)
        except Exception as e:
            for j in ("stable_syncnet", "synchformer"):
                if (r.uid, j, vname) not in done: put(r.uid, j, vname, err=f"ffmpeg: {e}"[:100])
            continue
        for judge, fn in (("stable_syncnet", stable_score), ("synchformer", synch_score)):
            if (r.uid, judge, vname) in done: continue
            try:
                res = fn(enc)
                put(r.uid, judge, vname, res, "" if res else "clip too short / no face")
            except Exception as e:
                put(r.uid, judge, vname, err=f"{type(e).__name__}: {e}"[:100])
        os.remove(enc)
    [os.remove(p) for p in (sh, sw) if os.path.exists(p)]
    if n % 200 == 0:  # checkpoint to disk so a killed job resumes
        fo.flush(); os.fsync(fo.fileno())
        print(f"[checkpoint] {n}/{len(sel)} clips", flush=True)
print("done; rows in judges_all.csv:", sum(1 for _ in open(OUT)) - 1, flush=True)
PY
