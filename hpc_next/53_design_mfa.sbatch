#!/bin/bash
# DESIGN reference measure, en and ja first (research/backlog/DESIGN.md section A).
# whisper transcript -> MFA phones -> TextGrids -> 51_native_offset.py (lip aperture from MediaPipe) with
# injected shifts 0,+-3,+-6 frames. Reads $WORK/design_versions/<uid>/r100.{mp4,wav}; writes
# $RESULTS/native_offset.csv and a count of TextGrids. Needs hpcq/login/viseme_setup.sh done (mfa_env, models, whisper).
#SBATCH --job-name=design_mfa
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}; VENV=${VENV:-$WORK/envs/indicsync2}; PY=$VENV/bin/python
RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}; mkdir -p "$RESULTS"
MANIFEST=${MANIFEST:-$REPO_DIR/results_hpc/design_manifest.csv}
VERS=${VERSIONS_DIR:-$WORK/design_versions}; LANGS=${LANGS:-en,ja}
MFA_ENV=$WORK/mfa_env; M=$WORK/mfa_models; C=$WORK/design_mfa_corpus; TG=$WORK/design_mfa/textgrids
export MFA_ROOT_DIR=$WORK/mfa_root PATH="$MFA_ENV/bin:$PATH" HF_HOME=${HF_HOME:-$WORK/cache/huggingface} HF_HUB_OFFLINE=1
export MP_TASK=${MP_TASK:-$WORK/software/face_landmarker.task} MPLCONFIGDIR=$WORK/cache/mpl
export DEVICE=$(nvidia-smi >/dev/null 2>&1 && echo cuda || echo cpu)
PYLIB=$WORK/software/streams_pylib; [ -d "$PYLIB" ] && export PYTHONPATH=$PYLIB${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$TG" "$WORK/design_mfa/win"
# 1. pseudo viseme_windows.csv so 20_mfa_phones.py corpus can be reused (columns uid, language, speaker_id).
"$PY" - "$MANIFEST" "$LANGS" "$WORK/design_mfa/win/viseme_windows.csv" "$VERS" <<'PY'
import sys, os, pandas as pd
m = pd.read_csv(sys.argv[1], dtype=str); m = m[m.lang.isin(sys.argv[2].split(","))]
m = m[[os.path.exists(f"{sys.argv[4]}/{u}/r100.wav") for u in m.uid]]
m.assign(language=m.lang)[["uid", "language", "speaker_id"]].to_csv(sys.argv[3], index=False); print(len(m), "clips for alignment")
PY
# 2. transcripts and corpus
DEVICE=cpu "$PY" "$REPO_DIR/20_mfa_phones.py" corpus --results "$WORK/design_mfa/win" --versions "$VERS" --corpus "$C"
# 3. align (en: ARPA dictionary, ja: per-corpus dictionary, as 21_mfa_viseme.sh)
for L in ${LANGS//,/ }; do
  [ -d "$C/$L" ] || continue
  if [ $L = en ]; then D=$M/en.dict; A=$M/en.zip; else D=$C/ja_dict.txt; A=$M/ja_nolang.zip; fi
  mfa align "$C/$L" "$D" "$A" "$C/${L}_out" --clean --beam 100 --retry_beam 400 -j "${NJ:-6}" -q
done
find "$C"/*_out -name '*.TextGrid' -exec cp {} "$TG"/ \;
echo "TextGrids: $(ls "$TG" | wc -l)" | tee "$RESULTS/textgrid_count.txt"
# 4. judge-free native offset with injected shifts
"$PY" "$REPO_DIR/51_native_offset.py" run "$MANIFEST" "$VERS" "$TG" "$RESULTS/native_offset.csv" --inject 0,3,-3,6,-6
