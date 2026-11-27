#!/bin/bash
# GPU job, RTX 6000 only: Step 7 speech content controls.
# faster-whisper large-v3 (language forced to the clip's group) -> MMS forced aligner
# (text romanised with uroman) -> per clip syllables (morae for ja) per second, share of
# speech time in p/b/m, share in rounded vowels. Writes results/phonetic.csv.
# Estimate: ~2 s per clip -> ~45 min for 1,300 clips. Resumable by uid.
# Submit: sbatch -p <GPU partition> --gres=gpu:1 09_phonetic.sbatch
#SBATCH --job-name=indicsync_phon
#SBATCH --partition=rtx

#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none

CONDA_SH=${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}   # TODO: adjust if conda lives elsewhere
ENV_NAME=${ENV_NAME:-indicsync2}
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")" && pwd)}
export REPO_DIR
export CLIP_TABLE=${CLIP_TABLE:-$REPO_DIR/../team_per_clip.csv}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export CLIPS=${CLIPS:-$WORK/clips}
export RESULTS=${RESULTS:-$REPO_DIR/results}
export WHISPER_MODEL=${WHISPER_MODEL:-large-v3}
mkdir -p "$RESULTS"
echo CPU run
case "$GPU_NAME" in *H200*) echo "Refusing: never the H200s." >&2; exit 1 ;; esac
source "$CONDA_SH"; conda activate "$ENV_NAME"

python - <<'PY'
import os, re, sys
import numpy as np, pandas as pd, torch, torchaudio
sys.path.insert(0, os.environ["REPO_DIR"])
import common

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = common.res_path("phonetic")
sel = common.select_clips()
bundle = torchaudio.pipelines.MMS_FA
mms = bundle.get_model(with_star=False).to(DEV).eval()
tok, aligner = bundle.get_tokenizer(), bundle.get_aligner()
labels = bundle.get_labels()
from faster_whisper import WhisperModel
try:
    whisper = WhisperModel(os.environ["WHISPER_MODEL"], device="cuda", compute_type="float16")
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
        words = [re.sub(r"[^a-z']", "", w.lower()) for w in romanize(text).split()]
        words = [w for w in words if w]
        tokens = tok(words)
        if not tokens:
            return None
        with torch.inference_mode():     # MMS emission runs at 50 frames per second
            emission, _ = mms(wav.mean(0).unsqueeze(0).to(DEV))
        spans = aligner(emission[0], tokens)
    except Exception as e:
        return dict(align_ok=False, error=f"{type(e).__name__}: {e}"[:120], text=text[:200])
    dur, lab, rnd, nuclei = 0.0, 0.0, 0.0, 0
    mora = lang == "ja"
    # Speaking time = sum of word extents (first letter start to last letter end).
    # The old `speech_s` summed CTC letter spikes (1-2 frames each), so it was ~4x too
    # short and inflated syll_rate (bug found 17 Nov 2026; kept as spike_s for reference).
    word_s = sum((ts[-1].end - ts[0].start) / 50.0 for ts in spans if len(ts))
    for token_spans in spans:
        for sp in token_spans:
            ph = labels[sp.token]
            b = ph[0] if ph else ""
            d = (sp.end - sp.start) / 50.0
            dur += d
            if b in LABIAL:
                lab += d
            if b in ROUND:
                rnd += d
            if b in VOWEL or (mora and ph in ("N", "n", "Q", "q")):
                nuclei += 1
    if dur <= 0:
        return None
    return dict(align_ok=True, text=text[:200], speech_s=word_s, spike_s=dur, n_words=len(words),
                syll_rate=nuclei / word_s if word_s > 0 else np.nan,
                morae_rate=(nuclei / word_s) if mora and word_s > 0 else np.nan,
                labial_share=lab / dur, rounding_share=rnd / dur, error="")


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
