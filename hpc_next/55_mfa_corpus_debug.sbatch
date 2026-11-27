#!/bin/bash
# CPU debug of the whisper corpus step of 53_design_mfa: 10 en + 10 ja dev clips, prints stderr, wav listing, .lab count.
#SBATCH --job-name=mfa_corpus_debug
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
REPO_DIR=${REPO_DIR:-${HPCQ_SCRIPT_DIR:-$(cd "$(dirname "$0")" && pwd)}}
WORK=${WORK:-/scratch/$USER/indicsync_v2}; PY=${VENV:-$WORK/envs/indicsync2}/bin/python
RESULTS=${RESULTS:-${HPCQ_OUT:-$REPO_DIR/results}}; mkdir -p "$RESULTS"
VERS=${VERSIONS_DIR:-$WORK/design_versions}; MANIFEST=${MANIFEST:-$REPO_DIR/results_hpc/design_manifest_dev.csv}
export PATH="$WORK/bin:$PATH" HF_HOME=$WORK/cache/huggingface HF_HUB_OFFLINE=1 DEVICE=cpu MPLCONFIGDIR=$WORK/cache/mpl
PYLIB=$WORK/software/streams_pylib; [ -d "$PYLIB" ] && export PYTHONPATH=$PYLIB${PYTHONPATH:+:$PYTHONPATH}
T=$WORK/tmp_mfa_debug; rm -rf "$T"; mkdir -p "$T/win"
"$PY" - "$MANIFEST" "$VERS" "$T/win/viseme_windows.csv" <<'PY'
import sys, os, pandas as pd
m = pd.read_csv(sys.argv[1], dtype=str); m = m[m.lang.isin(["en", "ja"])]
have = m[[os.path.exists(f"{sys.argv[2]}/{u}/r100.wav") for u in m.uid]]
print("manifest en/ja:", len(m), "with r100.wav:", len(have)); print(have.groupby("lang").size().to_string())
s = pd.concat([have[have.lang == l].head(10) for l in ("en", "ja")])
s.assign(language=s.lang)[["uid", "language", "speaker_id"]].to_csv(sys.argv[3], index=False); print(len(s), "clips in debug sample")
for u in s.uid.head(3): print(u, os.listdir(f"{sys.argv[2]}/{u}"))
PY
ls -l "$VERS" | head -3
"$PY" "$REPO_DIR/20_mfa_phones.py" corpus --results "$T/win" --versions "$VERS" --corpus "$T/corpus" 2>&1 | grep -v "inference_feedback\|onnxruntime" | tail -60
echo "exit=${PIPESTATUS[0]}"
echo ".lab: $(find $T/corpus -name '*.lab' | wc -l)  .wav: $(find $T/corpus -name '*.wav' | wc -l)"
find "$T/corpus" | head -20
cp -r "$T/corpus" "$RESULTS/corpus_debug" 2>/dev/null; find "$RESULTS/corpus_debug" -name '*.wav' -delete 2>/dev/null
