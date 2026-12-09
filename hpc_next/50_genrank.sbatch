#!/bin/bash
# Generator rankings by language (research/genrank/PREREG.md). One script, one step per MODE:
#   inputs            donor wavs + real/none anchors (CPU is enough)
#   w2l | w2lgan      Wav2Lip / Wav2Lip-GAN (indicsync2 venv, any GPU)
#   muse              MuseTalk 1.5 (musetalk venv, torch 2.0.1 cu118: H200 only, not the Blackwell rtx slices)
#   ls                LatentSync 1.6 (latentsync_gen venv, ~18 GB)
#   gens              w2l, w2lgan, muse and ls one after another (one H200 job)
#   table             scoring table of every arm's outputs -> $GR/score_table.csv
#   judges            research/audit/audit_judges.py on the table (JUDGES list, SHIFTS default 0, os partner)
#   articsync         research/genrank/score_articsync.py (features, then ArticSync seeds; EXTRACT_ONLY=1 for shards)
# Env: SHARD i/k, LIMIT n (rows per language, smoke), GR (work dir, default $WORK/genrank).
# Needs hpcq/login/genrank_setup.sh (READY files) and, for ls, LatentSync_gen/READY.
#SBATCH --job-name=genrank
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export HPCQ_CODE=$CODE
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export PATH=$WORK/bin:$PATH CLIPS_ROOT=$WORK
export HF_HOME=$WORK/cache/huggingface XDG_CACHE_HOME=$WORK/cache/xdg MPLCONFIGDIR=$WORK/cache/mpl TORCH_HOME=$WORK/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
S=$WORK/software/genrank GR=${GR:-$WORK/genrank}
export W2L=$S/Wav2Lip MUSE=$S/MuseTalk GEN_LS=$WORK/software/LatentSync_gen
OUT=${OUT:-${HPCQ_OUT:-$GR/out}}
mkdir -p "$GR/scores" "$OUT" "$MPLCONFIGDIR"
DES=$GR/design.csv
if [ -n "${LIMIT:-}" ]; then
  "$WORK/envs/indicsync2/bin/python" -c "import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); d.groupby('lang').head(int(sys.argv[3])).to_csv(sys.argv[2],index=False)" \
    "$CODE/research/genrank/data/design.csv" "$DES" "$LIMIT"
else cp "$CODE/research/genrank/data/design.csv" "$DES"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
t0=$(date +%s)
step() {  # step ARM
  case $1 in
    inputs|w2l|w2lgan) PY=$WORK/envs/indicsync2/bin/python ;;
    muse) PY=$WORK/envs/musetalk/bin/python ;;
    ls) PY=$WORK/envs/latentsync_gen/bin/python
        [ -s "$GEN_LS/LIBSTDCXX" ] && export LD_LIBRARY_PATH=$(cat "$GEN_LS/LIBSTDCXX")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ;;
  esac
  echo "== $1 $(date -u +%H:%M:%S)"
  "$PY" -u "$CODE/research/genrank/gen.py" "$1" "$DES" "$GR" "${SHARD:-0/1}" 2>&1 | grep --line-buffered -v -i -E "warn|it/s\]|s/it\]" | tail -n 40
  cat "$GR"/logs/"$1"_*.csv > "$OUT/genlog_$1_$(echo ${SHARD:-0/1} | tr / of).csv" 2>/dev/null
}
# MODE=a,b,c runs each mode in order in this job (e.g. gens,table,judges,articsync)
if [[ ${MODE:?} == *,* ]]; then
  for m in ${MODE//,/ }; do MODE=$m bash "$0" || echo "mode $m failed"; done
  exit 0
fi
case $MODE in
  gens) A_=${ARMS:-w2l,w2lgan,muse,ls}; for a in ${A_//,/ }; do step $a; done ;;
  table)
    "$WORK/envs/indicsync2/bin/python" - "$DES" "$GR" <<'PY'
import sys, pandas as pd
from pathlib import Path
d, gr = pd.read_csv(sys.argv[1], dtype=str), Path(sys.argv[2])
rows = []
for arm in ("real", "none", "w2l", "w2lgan", "muse", "ls"):
    for r in d.itertuples():
        f = gr / "gen" / arm / f"{r.face_uid}.mp4"
        if f.exists():
            rows.append(dict(uid=f"{arm}__{r.face_uid}", lang=r.lang, dataset=arm, cluster=r.spk, path=str(f)))
t = pd.DataFrame(rows); t.to_csv(gr / "score_table.csv", index=False)
print(t.groupby(["dataset", "lang"]).size().unstack())
PY
    cp "$GR/score_table.csv" "$OUT/" ;;
  judges)
    SOFT=$WORK/software JW=$WORK/software/judges RW=$WORK/rep_weights
    export PYTHONPATH=$JW/pylib${PYTHONPATH:+:$PYTHONPATH}
    for f in syncnet_v2.model sfd_face.pth stable_syncnet.pt; do [ -s "$RW/$f" ] || { echo "MISSING $RW/$f" >&2; exit 2; }; done
    ON=${OUT_NAME:-judges_$(echo ${SHARD:-0/1} | tr / of)}
    "$WORK/envs/indicsync2/bin/python" -u "$CODE/research/audit/audit_judges.py" --table "${TABLE:-$GR/score_table.csv}" \
      --out "$GR/scores/$ON.csv" --sw "$SOFT" --w "$RW" --jw "$JW" --hpcnext "$CODE/hpc_next" --shard "${SHARD:-0/1}" \
      --shifts "${SHIFTS:-0}" ${JUDGES:+--judges "$JUDGES"} 2>&1 | grep --line-buffered -v -i warn | tail -n 60
    cp "$GR/scores/$ON.csv" "$OUT/" ;;
  articsync)
    export PYTHONPATH=$WORK/software/modern/pylib${PYTHONPATH:+:$PYTHONPATH} TMPDIR=$GR/tmp
    mkdir -p "$TMPDIR"
    cd "$CODE"
    "$WORK/envs/indicsync2/bin/python" -u research/genrank/score_articsync.py --work "$WORK" --table "${TABLE:-$GR/score_table.csv}" \
      --out "$GR/scores/articsync.csv" --shard "${SHARD:-0/1}" ${EXTRACT_ONLY:+--extract_only} 2>&1 | grep --line-buffered -v -i warn | tail -n 60
    [ -n "${EXTRACT_ONLY:-}" ] || cp "$GR/scores/articsync.csv" "$OUT/" ;;
  *) step "$MODE" ;;
esac
echo "elapsed $(( $(date +%s) - t0 )) s"
