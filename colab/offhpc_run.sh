#!/bin/bash
# Launch backlog tasks off-HPC as background processes, one per task, on one GPU runtime.
# Usage: offhpc_run.sh WORK OUT TASK [TASK...]; TASK = streams:I/K | lang:I/K | embed:all
# Each process runs the backlog sbatch script unchanged (bash, no Slurm), with the same env as
# hpcq/backlog/round2.json apart from paths. Logs: OUT/<task>.log; exit code: OUT/<task>.rc.
set -uo pipefail
WORK=$1 OUT=$2; shift 2
R=$WORK/code/hpc_next; mkdir -p "$OUT"
export WORK VENV=$WORK/venv PATH=$WORK/bin:$PATH REPO_DIR=$R HPCQ_CODE=$WORK/code
NG=$(nvidia-smi -L | wc -l); g=0
for t in "$@"; do
  kind=${t%%:*} shard=${t#*:}; tag=${kind}_$(echo "$shard" | tr / of)
  export CUDA_VISIBLE_DEVICES=$((g % NG)); g=$((g + 1))
  case $kind in
    streams) ( export SHARD=$shard RESULTS=$OUT/streams OMP_NUM_THREADS=${OMP:-4} HPCQ_RUN=$WORK/run_$tag
               bash "$R/24_streams.sbatch" > "$OUT/$tag.log" 2>&1; echo $? > "$OUT/$tag.rc" ) & ;;
    lang)    ( export SHARD=$shard SAMPLE_IN=$R/results_hpc/lang_sample.csv CLIPS=$WORK/lang_clips \
                 OUT_NAME=judges_lang_${shard%%/*} LIMIT=0 HPCQ_OUT=$OUT/lang SOFT=$WORK/software OMP_NUM_THREADS=${OMP:-2}
               bash "$R/20_rep_judges.sbatch" > "$OUT/$tag.log" 2>&1; echo $? > "$OUT/$tag.rc" ) & ;;
    embed)   ( export EMB_ROOT=$WORK/backlog_emb RESULTS=$OUT/embed HPCQ_OUT=$OUT/embed LIMIT=${LIMIT:-0} BOOT=${BOOT:-2000} OMP_NUM_THREADS=${OMP:-4}
               bash "$R/25_embed.sbatch" > "$OUT/$tag.log" 2>&1; echo $? > "$OUT/$tag.rc" ) & ;;
    *) echo "unknown task $t" >&2 ;;
  esac
  echo "started $tag on GPU $CUDA_VISIBLE_DEVICES"
done
