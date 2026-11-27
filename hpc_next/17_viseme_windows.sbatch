#!/bin/bash
# GPU job, RTX slice only: inputs for the viseme-matched window test (PREREG_VISEME.md).
# Per clip, on the unedited version r100 (25 fps face crop + 16 kHz audio):
#   1. faster-whisper transcript (language forced to the clip's group)
#   2. phones: CMUdict (en) or pyopenjtalk (ja), written as Latin letters
#   3. MMS_FA forced alignment of those letters -> per-phone times
#   4. SyncNet v2 per-window distances at all 31 offsets -> per-window valley depth
#   5. MediaPipe inner-lip aperture per frame
# Writes results/viseme_phones.csv (one row per phone) and results/viseme_windows.csv
# (one row per SyncNet window). Resumable by uid.
# Estimate [estimate]: ~3 s per clip on a 24 GB slice -> ~20 min for ~300 en+ja clips.
# Smoke first:  N_CLIPS=3 sbatch --export=ALL 17_viseme_windows.sbatch
#SBATCH --job-name=indicsync_viseme
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -euo pipefail

CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")" && pwd)}
export REPO_DIR
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export CLIPS=${CLIPS:-$WORK/clips}
export RESULTS=${RESULTS:-$REPO_DIR/results}
export WHISPER_MODEL=${WHISPER_MODEL:-large-v3}
export VERSION=${VERSION:-r100}
export N_CLIPS=${N_CLIPS:-0}          # 0 = all en and ja clips in the judge sample
mkdir -p "$RESULTS"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; else source "$CONDA_SH"; conda activate "$ENV_NAME"; fi
python -c "import pyopenjtalk, cmudict" 2>/dev/null || pip install -q pyopenjtalk-plus cmudict

python - <<'PY'
import math, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torchaudio
from scipy.io import wavfile
sys.path.insert(0, os.environ["REPO_DIR"])
import common, viseme
import syncnet_kaggle_bridge as snb      # set SYNCNET_PY_DIR to the syncnet_python checkout

DEV = os.environ.get("DEVICE", "cuda")   # cpu only for local smoke tests
VER = common.work_dir() / "versions"
OUT_P, OUT_W = common.res_path("viseme_phones"), common.res_path("viseme_windows")

# en and ja clips that were judged (the 577-clip sample when results_hpc is present)
js = pd.read_csv(common.res_path("judge_sample"), dtype={"uid": str})
grp = "group" if "group" in js else "language"
js = js[js[grp].isin(["en", "ja"])].rename(columns={grp: "group"})
if int(os.environ["N_CLIPS"]):
    js = js.groupby("group").head(int(os.environ["N_CLIPS"]))
done = set(pd.read_csv(OUT_W, usecols=["uid"]).uid) if OUT_W.exists() else set()
todo = [r for r in js.itertuples() if r.uid not in done]
print(f"clips: {len(js)} | done: {len(done)} | to do: {len(todo)}", flush=True)

from faster_whisper import WhisperModel
whisper = WhisperModel(os.environ["WHISPER_MODEL"], device=DEV,
                       compute_type="float16" if DEV == "cuda" else "int8")
bundle = torchaudio.pipelines.MMS_FA
mms = bundle.get_model(with_star=False).to(DEV).eval()
tok, aligner = bundle.get_tokenizer(), bundle.get_aligner()


def load_wav(p):
    sr, a = wavfile.read(str(p))
    a = a.astype(np.float32) / (32768.0 if a.dtype == np.int16 else 1.0)
    a = a.mean(1) if a.ndim > 1 else a
    w = torch.from_numpy(a)
    return torchaudio.functional.resample(w, sr, 16000) if sr != 16000 else w


def align(wav, lang):
    segs, _ = whisper.transcribe(wav.numpy(), language=lang, beam_size=5, vad_filter=False)
    text = " ".join(s.text.strip() for s in segs).strip()
    words, oov = viseme.g2p(text, lang)
    if not words:
        return text, 1.0, 0, []
    oov = oov / len(words)                       # share of words not in CMUdict (en only)
    lw, counts = viseme.to_tokens(words, lang)
    with torch.inference_mode():
        em, _ = mms(wav.unsqueeze(0).to(DEV))
    spans = aligner(em[0], tok(lw))
    lsp = [[(s.start, s.end) for s in w] for w in spans]
    return text, oov, sum(map(len, words)), viseme.group_spans(words, counts, lsp, lang)


def syncnet_windows(video, wav_path):
    """Per-window distances d[i, j] (video window i vs audio i + j - 15), as in the bridge."""
    import python_speech_features, cv2
    s = snb._get_syncnet(); s.__S__.eval()
    sr, audio = wavfile.read(str(wav_path))
    audio = audio.mean(1) if audio.ndim > 1 else audio
    assert sr == 16000, f"expected 16 kHz audio, got {sr}"
    if audio.dtype != np.int16:
        audio = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, 16000))])
    cct = torch.from_numpy(mfcc[None, None].astype(float)).float()
    cap, imgs = cv2.VideoCapture(str(video)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        imgs.append(cv2.resize(fr, (224, 224)) if fr.shape[:2] != (224, 224) else fr)
    cap.release()
    im = torch.from_numpy(np.transpose(np.stack(imgs, 3)[None], (0, 3, 4, 1, 2)).astype(float)).float()
    last = min(len(imgs), math.floor(len(audio) / 640)) - 5
    vf, af = [], []
    with torch.no_grad():
        for i in range(0, last, 20):
            idx = range(i, min(last, i + 20))
            vf.append(s.__S__.forward_lip(torch.cat([im[:, :, k:k + 5] for k in idx]).to(s.device)).cpu())
            af.append(s.__S__.forward_aud(torch.cat([cct[:, :, :, 4 * k:4 * k + 20] for k in idx]).to(s.device)).cpu())
    vf, af = torch.cat(vf), torch.cat(af)
    import SyncNetInstance
    d = torch.stack(SyncNetInstance.calc_pdist(vf, af, vshift=15)).numpy()   # (windows, 31)
    return d, imgs


rows_p, rows_w = [], []
for n, r in enumerate(todo, 1):
    lang, vdir = r.group, VER / r.uid
    video, wavp = vdir / f"{os.environ['VERSION']}.mp4", vdir / f"{os.environ['VERSION']}.wav"
    try:
        wav = load_wav(wavp)
        text, oov, nph, phones = align(wav, lang)
        d, imgs = syncnet_windows(video, wavp)
        mdist = d.mean(0)
        jstar = int(mdist.argmin()); offset = 15 - jstar
        lse_c = float(np.median(mdist) - mdist[jstar])
        depth = np.median(d, 1) - d[:, jstar]           # primary: per-window valley depth
        dist = d[:, jstar]                              # secondary: distance at best offset
        ap = common.mp_aperture(imgs)                   # takes BGR frames, as cv2 reads them
        feats = viseme.window_features(phones, len(depth) + viseme.WIN, offset)
        for i in range(len(depth)):
            f = feats[i] if i < len(feats) else None
            if f is None:
                continue
            rows_w.append(dict(uid=r.uid, language=lang, speaker_id=r.speaker_id, win=i,
                               offset=offset, lse_c=lse_c, oov=oov, n_phones=nph, depth=depth[i], dist=dist[i],
                               **f, **viseme.motion_features(ap, i)))
        for p in phones:
            rows_p.append(dict(uid=r.uid, language=lang, **p))
        print(f"{r.uid}: {len(phones)} phones, oov {oov:.0%}, {len(depth)} windows, "
              f"offset {offset}, LSE-C {lse_c:.2f}", flush=True)
        if n == 1 or n % 25 == 0 or n == len(todo):
            pd.DataFrame(rows_w).to_csv(OUT_W, mode="a", header=not OUT_W.exists(), index=False)
            pd.DataFrame(rows_p).to_csv(OUT_P, mode="a", header=not OUT_P.exists(), index=False)
            rows_p, rows_w = [], []
    except Exception as e:
        print(f"{r.uid}: FAILED {type(e).__name__}: {e}"[:200], flush=True)
if rows_w:
    pd.DataFrame(rows_w).to_csv(OUT_W, mode="a", header=not OUT_W.exists(), index=False)
    pd.DataFrame(rows_p).to_csv(OUT_P, mode="a", header=not OUT_P.exists(), index=False)
w = pd.read_csv(OUT_W)
print("valid window rows per language:", w.groupby("language").size().to_dict(), flush=True)
print("clips per language:", w.groupby("language").uid.nunique().to_dict(), flush=True)
PY
