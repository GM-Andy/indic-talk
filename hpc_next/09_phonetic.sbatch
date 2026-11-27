#!/bin/bash
# GPU job, RTX 6000 only: Step 7 speech content controls.
# faster-whisper large-v3 (language forced to the clip's group) -> MMS forced aligner
# (en: CMUdict phones; ja: pyopenjtalk phones; hi/ko/zh: uroman letters) -> per clip
# syllables (morae for ja) per second of speech time, share of speech time in p/b/m,
# labiodentals and rounded vowels. Writes results/phonetic.csv.
# 26 Nov fix: Japanese no longer goes through uroman (it read kanji as Mandarin), and rates
# divide by speech time, not by summed letter spans. Old phonetic.csv rows are invalid.
# Estimate: ~2 s per clip -> ~45 min for 1,300 clips. Resumable by uid.
# Submit: sbatch -p <GPU partition> --gres=gpu:1 09_phonetic.sbatch
#SBATCH --job-name=indicsync_phon
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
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
export WHISPER_MODEL=${WHISPER_MODEL:-large-v3}
mkdir -p "$RESULTS"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1); echo "GPU: $GPU_NAME"
case "$GPU_NAME" in *H200*) [ "${ALLOW_H200:-0}" = 1 ] || { echo "Refusing H200 (set ALLOW_H200=1)." >&2; exit 1; } ;; esac
source "$CONDA_SH"; conda activate "$ENV_NAME"
python -c "import pyopenjtalk, cmudict" 2>/dev/null || pip install -q pyopenjtalk-plus cmudict

python - <<'PY'
import os, re, sys
import numpy as np, pandas as pd, torch, torchaudio
sys.path.insert(0, os.environ["REPO_DIR"])
import common, viseme

DEV = os.environ.get("DEVICE", "cuda")   # cpu only for local smoke tests
OUT = common.res_path("phonetic")
sel = common.select_clips()
bundle = torchaudio.pipelines.MMS_FA
mms = bundle.get_model(with_star=False).to(DEV).eval()
tok, aligner = bundle.get_tokenizer(), bundle.get_aligner()
labels = bundle.get_labels()
from faster_whisper import WhisperModel
try:
    whisper = WhisperModel(os.environ["WHISPER_MODEL"], device=DEV,
                       compute_type="float16" if DEV == "cuda" else "int8")
    # Quick probe to catch missing libcublas.so.12 before loop starts
    import ctypes
    ctypes.CDLL("libcublas.so.12")
except Exception as _we:
    print(f"Whisper CUDA unavailable ({_we}); falling back to CPU int8", flush=True)
    whisper = WhisperModel(os.environ["WHISPER_MODEL"], device="cpu", compute_type="int8")
LANG = {"en": "en", "ja": "ja", "ko": "ko", "zh": "zh", "hi": "hi"}

# Broad espeak-IPA classes. The exact symbol set is checked in the RUNLOG on three clips.
VOWEL = set("aeiouyɑɐɒæɘəɚɛɜɞɤɪɨɯʊʉʌɔœøɵɶ")
ROUND = set("ouɔʊʉœøɵɒyɤ")
LABIAL = {"p", "b", "m"}
_U = None


def romanize(text):
    """uroman is what MMS_FA expects for non-Latin scripts. Its API differs by release."""
    global _U
    import uroman
    _U = _U or (uroman.Uroman() if hasattr(uroman, "Uroman") else uroman)
    for name in ("romanize_string", "romanize"):
        if hasattr(_U, name):
            return getattr(_U, name)(text)
    return _U.uroman(text)


def phonetics(wav_path, lang):
    """en and ja: phones from CMUdict / pyopenjtalk (viseme.py), timed with MMS_FA.
    hi, ko, zh: uroman letters as before (letter classes only; see PREREG.md addendum).
    The old version sent Japanese through uroman, which reads kanji as Mandarin."""
    from scipy.io import wavfile
    sr, arr = wavfile.read(str(wav_path))
    arr = arr.astype(np.float32) / (32768.0 if arr.dtype == np.int16 else 1.0)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    wav = torch.from_numpy(arr).unsqueeze(0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    segs, _ = whisper.transcribe(wav.squeeze(0).numpy(), language=LANG.get(lang, "en"), beam_size=5,
                                 vad_filter=False)
    text = " ".join(s.text.strip() for s in segs).strip()
    if not text:
        return None
    try:
        if lang in ("en", "ja"):
            words, oov = viseme.g2p(text, lang)
            oov = oov / max(len(words), 1)
            lw, counts = viseme.to_tokens(words, lang)
        else:
            oov = float("nan")
            lw = [re.sub(r"[^a-z']", "", w.lower()) for w in romanize(text).split()]
            lw = [w for w in lw if w]
            words = [list(w) for w in lw]
            counts = [[1] * len(w) for w in lw]
        tokens = tok(lw)
        if not tokens:
            return None
        with torch.inference_mode():     # MMS emission runs at 50 frames per second
            emission, _ = mms(wav.mean(0).unsqueeze(0).to(DEV))
        spans = aligner(emission[0], tokens)
    except Exception as e:
        return dict(align_ok=False, error=f"{type(e).__name__}: {e}"[:120], text=text[:200])
    lsp = [[(sp.start, sp.end) for sp in w] for w in spans]
    if lang in ("en", "ja"):
        phones = viseme.group_spans(words, counts, lsp, lang)
    else:                                # letter classes, as in the old script
        phones = []
        for w, sp in zip(words, lsp):
            for ch, (a, b) in zip(w, sp):
                cls = ("bilabial" if ch in LABIAL else "rounded" if ch in "ou" else "other")
                phones.append(dict(phone=("a" if ch in VOWEL else ch), cls=cls,
                                   start_s=a / 50.0, end_s=b / 50.0))
        for x in phones:                 # vowel letters count as syllable nuclei
            if x["phone"] == "a":
                x["phone"] = "AA"
    res = viseme.clip_controls(phones, "en" if lang not in ("en", "ja") else lang)
    if res is None:
        return None
    return dict(align_ok=True, text=text[:200], n_words=len(words), oov=oov, **res, error="")


done = set(pd.read_csv(OUT, on_bad_lines="skip").uid) if OUT.exists() else set()
todos = [r for r in sel.itertuples() if r.uid not in done]
print(f"selected: {len(sel)} | done: {len(done)} | to do: {len(todos)}", flush=True)
rows = []
for n, r in enumerate(todos, 1):
    wav = common.work_dir() / "preprocessed" / f"{r.uid}.wav"
    rec = dict(uid=r.uid, language=r.group)
    try:
        res = phonetics(wav, r.group) if wav.exists() else None
        rec.update(res or dict(align_ok=False, error="no wav / no speech"))
    except Exception as e:
        rec.update(align_ok=False, error=f"{type(e).__name__}: {e}"[:120])
    rows.append(rec)
    if n % 100 == 0:
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
        rows = []
        print(f"[checkpoint] {n}/{len(todos)}", flush=True)
if rows:
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
print("phonetic rows:", len(pd.read_csv(OUT)), flush=True)
PY
