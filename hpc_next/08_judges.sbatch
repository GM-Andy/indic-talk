#!/bin/bash
# GPU job, RTX 6000 only: all three judges on every sampled clip x version x audio
# offset probe, plus MediaPipe and FAN lip measures on every version.
# Replaces 04_judges.sbatch for the study.
# Runtime: ~40 s per clip (78 probe conditions x 3 judges ~25 s, lip measures ~15 s).
# 150 clips (MAX_PER_LANG=30, five languages) ~= 1.7 GPU hours. Raise MAX_PER_LANG
# only if the budget allows; the sample is written to results/judge_sample.csv.
# Resumable: finished (uid, version, shift, judge) rows are skipped.
# Submit: sbatch -p <GPU partition> --gres=gpu:1 08_judges.sbatch
#SBATCH --job-name=indicsync_judges2
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none

CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}   # TODO: adjust if conda lives elsewhere
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
export REPO_DIR
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export CLIPS=${CLIPS:-$WORK/clips}
export RESULTS=${RESULTS:-$REPO_DIR/results}
export SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}       # LRS3 Full Scene, used by 02 and 04 too
export LS_DIR=${LS_DIR:-$WORK/software/LatentSync}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer}
export MAX_PER_LANG=${MAX_PER_LANG:-30}
mkdir -p "$RESULTS"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "$CONDA_SH"; conda activate "$ENV_NAME"; fi

# SYNCNET_PY must point at the indic-talk repo file exposing
#   syncnet_score(video, wav) -> (conf LSE-C, dist LSE-D, offset in frames)
# This script does not reimplement that port.
export SYNCNET_PY=${SYNCNET_PY:-}

(while true; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; sleep 60; done) \
    > "$RESULTS/gpumem_${SLURM_JOB_ID:-local}.log" 2>&1 &
SMI_PID=$!
python - <<'PY'
import csv, importlib.util, math, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torchvision
from einops import rearrange
from omegaconf import OmegaConf
from scipy.io import wavfile

sys.path.insert(0, os.environ["REPO_DIR"])
import common

WORK, RESULTS, DEV = common.work_dir(), common.results_dir(), "cuda"
LS, SY = os.environ["LS_DIR"], os.environ["SY_DIR"]
VER, EXP = (Path(os.environ["VERSIONS_DIR"]) if os.environ.get("VERSIONS_DIR") else WORK / "versions"), os.environ["SY_CKPT"]
OUT = common.res_path(os.environ.get("JUDGES_NAME", "judges"))   # e.g. judges_ft_ja
FPS = common.FPS


def hook():
    p = os.environ.get("SYNCNET_PY", "")
    if not p or not os.path.exists(p):
        sys.exit("SYNCNET_PY is not set or missing. Point it at the indic-talk file that\n"
                 "exposes syncnet_score(video, wav) -> (conf, dist, offset_frames).")
    spec = importlib.util.spec_from_file_location("repo_syncnet", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    if not hasattr(mod, "syncnet_score"):
        sys.exit(f"{p} does not define syncnet_score(video, wav)")
    return mod.syncnet_score


# ---- Synchformer: same construction as 04, LRS3 checkpoint
sys.path[:0] = [SY, LS, f"{SY}/model/modules/feat_extractors/visual"]   # motionformer_src (Kaggle RUNLOG bug 1)
os.chdir(LS)                       # latentsync.utils.audio reads configs/audio.yaml at import
from utils.utils import instantiate_from_config
from latentsync.models.stable_syncnet import StableSyncNet
from latentsync.utils.audio import melspectrogram

cfg = OmegaConf.load(f"{SY}/logs/sync_models/{EXP}/cfg-{EXP}.yaml")
for k in ("afeat_extractor", "vfeat_extractor"):
    cfg.model.params[k].params.ckpt_path = None
cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
    ".modules.feature_selector.", ".sync_model.")       # old checkpoint module name
synch = instantiate_from_config(cfg.model).to(DEV).eval()
synch.load_state_dict(torch.load(f"{SY}/logs/sync_models/{EXP}/{EXP}.pt", map_location="cpu",
                                 weights_only=False)["model"])
tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
GRID = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec),
                   int(cfg.data.num_off_cls))
LAST = int(cfg.data.num_off_cls) - 1


def synch_prep(frames, wav):
    """Build (video [T,3,H,W] RGB uint8, audio float32 [S], info) from frames + wav."""
    v = torch.from_numpy(np.asarray(frames)[..., ::-1].copy()).permute(0, 3, 1, 2)
    sr, arr = wavfile.read(str(wav))
    arr = arr.astype(np.float32) / (32768.0 if arr.dtype == np.int16 else 1.0)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    # Clips under 5 s (the Synchformer window) used to fail an assertion and were skipped, which biased the
    # sample towards long clips. Crop video and audio to their common duration, then loop that pair
    # (frames and samples together, so sync is kept inside each loop) until 5 s. Clips of 5 s or more
    # are untouched. A seam flag is left in info["looped"].
    need_s, dur = 5.0, min(len(arr) / sr, v.shape[0] / FPS)
    looped = dur < need_s - 1e-6
    if looped:
        nf, ns = int(dur * FPS), int(dur * sr)
        reps = int(np.ceil(need_s / dur))
        v = v[:nf].repeat(reps, 1, 1, 1)[:int(round(need_s * FPS))]
        arr = np.tile(arr[:ns], reps)[:int(need_s * sr)]
    return v, torch.from_numpy(arr), {"video_fps": float(FPS), "audio_fps": float(sr), "looped": looped}


def synch_score(prep, shift, wav=None):
    """Probability of the true offset class and the predicted offset, in frames."""
    v, a, info = prep
    n = int(round(shift / FPS * info["audio_fps"]))
    if n > 0:                              # delay the audio by n samples
        a = torch.cat([torch.zeros(min(n, a.shape[0]), *a.shape[1:], dtype=a.dtype), a])[:len(a)]
    elif n < 0:                            # advance it, zero pad at the end
        a = torch.cat([a[-n:], torch.zeros(min(-n, a.shape[0]), *a.shape[1:],
                                           dtype=a.dtype)])[:len(a)]
    item = dict(video=v, audio=a,
                meta={"video": {"fps": [info["video_fps"]]},
                      "audio": {"framerate": [info["audio_fps"]]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([tf(item)])
    with torch.no_grad(), torch.autocast("cuda", enabled=bool(cfg.training.use_half_precision)):
        _, logits = synch(b["video"].to(DEV), b["audio"].to(DEV))
    p = torch.softmax(logits[0].float(), -1).cpu().numpy()
    truth = int(np.clip(np.argmin(np.abs(GRID + shift / FPS)), 0, LAST))
    pred = float(GRID[int(logits[0].argmax())]) * FPS
    return float(p[truth]), pred


# ---- StableSyncNet: 16-frame windows, 80-mel audio, cosine distance, vshift 15
scfg = OmegaConf.load(f"{LS}/configs/syncnet/syncnet_16_pixel_attn.yaml")
ssn = StableSyncNet(OmegaConf.to_container(scfg.model)).to(DEV).half().eval()
# STABLE_CKPT: score with a fine-tuned checkpoint (15_ft_syncnet) instead of the public one
sd = torch.load(os.environ.get("STABLE_CKPT") or f"{LS}/checkpoints/stable_syncnet.pt",
                map_location="cpu", weights_only=True)
ssn.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
NF, VS, MELW, MEL = int(scfg.data.num_frames), 15, math.ceil(int(scfg.data.num_frames) / 5 * 16), 80
RES = int(scfg.data.resolution)
emb = lambda net, x: torch.nn.functional.normalize(net(x).reshape(x.shape[0], -1).float(), dim=1)


@torch.no_grad()
def stable_prep(frames):
    """Aligned 224 crops -> 256, lower half, and the visual embeddings once per version."""
    import cv2
    if not frames:
        return None
    rsz = [cv2.resize(fr, (RES, RES)) for fr in frames]
    pix = torch.from_numpy(np.stack(rsz)).permute(0, 3, 1, 2).float() / 127.5 - 1
    pix = pix[:, :, pix.shape[2] // 2:, :]
    i0, i1 = VS, pix.shape[0] - NF - VS
    if i1 - i0 < 8:
        return None
    ve = torch.cat([emb(ssn.visual_encoder, torch.stack(
        [rearrange(pix[i:i + NF], "f c h w -> (f c) h w") for i in range(c, min(c + 16, i1))]
    ).half().to(DEV)) for c in range(i0, i1, 16)])
    return ve, i0, i1, pix.shape[0]


@torch.no_grad()
def stable_score(prep, wav):
    ve, i0, i1, _ = prep
    _, x = wavfile.read(wav)
    mel = melspectrogram(x.astype(np.float32) / 32768)
    Tm = mel.shape[1]
    if Tm < MELW:
        mel = np.pad(mel, ((0, 0), (0, MELW - Tm)))
        Tm = MELW
    # Each distinct mel window is embedded once and reused across the 31 shifts (same maths;
    # fp16 batching changes scores by < 1e-4, offsets unchanged). Set STABLE_PER_SHIFT=1 for the old loop.
    st = np.array([[max(0, min(int(MEL * (i + d) / FPS), Tm - MELW)) for i in range(i0, i1)]
                   for d in range(-VS, VS + 1)])
    if os.environ.get("STABLE_PER_SHIFT") == "1":
        ds = np.array([(1 - (ve * emb(ssn.audio_encoder, torch.from_numpy(np.stack([mel[:, s:s + MELW] for s in row]))
                                          .unsqueeze(1).half().to(DEV))).sum(1)).mean().item() for row in st])
    else:
        uniq, inv = np.unique(st, return_inverse=True)
        ae = torch.cat([emb(ssn.audio_encoder, torch.from_numpy(np.stack([mel[:, s:s + MELW] for s in uniq[b:b + 512]]))
                            .unsqueeze(1).half().to(DEV)) for b in range(0, len(uniq), 512)])
        ae = ae[torch.from_numpy(inv.reshape(st.shape)).to(ae.device)]
        ds = (1 - (ve.unsqueeze(0) * ae).sum(-1)).mean(1).cpu().numpy()
    k = int(ds.argmin())
    return float(np.median(ds) - ds.min()), float(VS - k)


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


def shift_wav(x, samples, dst):
    """Delay (samples > 0) or advance (samples < 0) the audio, zero padded."""
    y = np.zeros_like(x)
    if samples >= 0:
        y[samples:] = x[:len(x) - samples]
    else:
        y[:samples] = x[-samples:]
    wavfile.write(dst, 16000, y.astype(np.int16))


syncnet_score = hook()
sel = common.judge_sample(common.select_clips())
JUDGES = [j for j in os.environ.get("JUDGES", "syncnet_v2,stable_syncnet,synchformer").split(",") if j]
cols = ["uid", "version", "audio_shift", "judge", "score", "pred_offset", "p_true",
        "lip_speed_mp", "coupling_mp", "lip_speed_fan", "coupling_fan", "error"]
done, fo = set(), None
if OUT.exists():
    prev = pd.read_csv(OUT, dtype=str, on_bad_lines="skip")
    done = {(r.uid, r.version, int(float(r.audio_shift)), r.judge)
            for r in prev.itertuples()
            if str(r.score) not in ("", "nan", "None")}
else:
    fo = open(OUT, "w", newline=""); csv.writer(fo).writerow(cols); fo.flush()
fo = fo or open(OUT, "a", newline="")
w = csv.writer(fo)

for n, r in enumerate(sel.itertuples(), 1):
    dest = VER / r.uid
    for v in common.VERSIONS:
        video, wav = dest / f"{v}.mp4", dest / f"{v}.wav"
        if not (video.exists() and wav.exists()):
            continue
        if all((r.uid, v, s, j) in done for s in common.SHIFTS
               for j in JUDGES):
            continue
        try:
            frames = read_frames(video)
            sp = stable_prep(frames)
            sy = synch_prep(frames, wav)
            _, x = wavfile.read(wav)
            lip = None if os.environ.get("SKIP_LIP") == "1" else common.measure_frames(frames, wav, FPS)
            for shift in common.SHIFTS:
                sw = WORK / "tmp_judges" / f"{r.uid}_{v}_{shift}_{os.getpid()}.wav"   # per process: concurrent lanes shared this path and raced
                sw.parent.mkdir(parents=True, exist_ok=True)
                shift_wav(x, int(round(shift * 16000 / FPS)), sw)
                for judge, fn in (
                        ("syncnet_v2", lambda: (lambda c, d, o: (c, o, np.nan))(
                            *syncnet_score(str(video), str(sw)))),
                        ("stable_syncnet", lambda: (*stable_score(sp, sw)[:2], np.nan)
                         if sp else (np.nan, np.nan, np.nan)),
                        ("synchformer", lambda: (lambda r: (r[0], r[1], r[0]))(
                            synch_score(sy, shift)))):
                    if judge not in JUDGES or (r.uid, v, shift, judge) in done:
                        continue
                    try:
                        score, pred, pt = fn()
                        err = "" if np.isfinite(score) else "no score"
                    except Exception as e:
                        score, pred, pt, err = np.nan, np.nan, np.nan, f"{type(e).__name__}: {e}"[:100]
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    w.writerow([r.uid, v, shift, judge, f"{score:.6g}" if np.isfinite(score) else "",
                                f"{pred:.4g}" if np.isfinite(pred) else "",
                                f"{pt:.6g}" if np.isfinite(pt) else "",
                                *(f"{lip[k]:.6g}" if lip and lip.get(k) is not None else ""
                                  for k in ("lip_speed_mp", "coupling_mp", "lip_speed_fan",
                                            "coupling_fan")), err])
                    done.add((r.uid, v, shift, judge))
                    fo.flush()
                if sw.exists():
                    sw.unlink()
        except Exception as e:
            print("clip version failed:", r.uid, v, type(e).__name__, e, flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if n % 200 == 0:            # checkpoint: every row is already flushed, fsync here
        os.fsync(fo.fileno())
        print(f"[checkpoint] {n}/{len(sel)} clips", flush=True)
print("done; rows:", sum(1 for _ in open(OUT)) - 1, flush=True)
if torch.cuda.is_available():
    print(f"peak GPU memory (torch): {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved, "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated", flush=True)
PY
kill $SMI_PID 2>/dev/null
