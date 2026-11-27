#!/bin/bash
# One H200 (141 GB), several independent workloads side by side. Each lane writes its own
# outputs and log; none measures wall-clock time, so sharing the GPU does not change results.
#   lane A: Synchformer window sweep chain (smoke, full, r1null, 17b analysis)
#   lane B: viseme test: 17_viseme_windows on the 577-clip en+ja sample, then MFA phones + 19 match (CPU)
# Usage: h200_pack.sbatch [lanes]   e.g. "A B" (default), or "B" to run one lane.
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=08:00:00
set -uo pipefail
lanes=${*:-A B}
H=$HPCQ_CODE/hpc_next; T=/scratch/tanmay.mohan.ug24/indicsync_v2; R=/scratch/rohan.gupta.ug24/indicsync_v2
export PATH=$T/bin:$PATH ALLOW_H200=1 SLURM_OVERLAP=1 VENV=$T/envs/indicsync2
export XDG_CACHE_HOME=$T/cache/xdg MPLCONFIGDIR=$T/cache/mpl HF_HOME=$T/cache/huggingface HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 60; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; done ) > "$HPCQ_OUT/gpu_usage.log" 2>&1 &
mon=$!
laneA() {
  export WORK=$R CLIPS=$R/clips SY_DIR=$T/software/Synchformer TMPD=$HPCQ_RUN/tmp_synch
  bash "$HPCQ_CODE/hpcq/jobs/synchwin_chain.sbatch"
}
laneB() {
  export WORK=$T SYNCNET_PY_DIR=$T/software/syncnet_python RESULTS=$HPCQ_RUN/viseme_results
  # whisper weights: hpc5's complete HF cache copy (shared read-only), as a local model path
  WC=${WHISPER_CACHE:-/scratch/rohan.gupta.ug24/hf_cache/hub/models--Systran--faster-whisper-large-v3}
  for i in $(seq 90); do   # setup jobs may still be finishing: wait up to 90 min for weights and MFA
    ls "$WC"/snapshots/*/model.bin >/dev/null 2>&1 && [ -x "$T/mfa_env/bin/mfa" ] && [ -f "$T/mfa_models/ja_nolang.zip" ] && break
    echo "waiting for whisper cache and MFA env ($i)"; sleep 60
  done
  export WHISPER_MODEL=${WHISPER_MODEL:-$(ls -d "$WC"/snapshots/*/ | head -1)}
  echo "whisper: $WHISPER_MODEL"; ls -la "$WHISPER_MODEL"
  mkdir -p "$RESULTS"; cp -n "$H/results_hpc/judge_sample.csv" "$RESULTS/"
  (cd "$H" && HPCQ_SCRIPT_DIR=$H REPO_DIR=$H bash 17_viseme_windows.sbatch) || return 1
  PY=$VENV/bin/python OUT=$HPCQ_OUT/viseme_mfa NJ=12 DEVICE=cpu bash "$HPCQ_CODE/hpcq/jobs/mfa_viseme.sbatch" || return 1
  for f in "$RESULTS"/viseme_*.csv; do          # hpcq returns files up to 5 MB: split bigger ones
    if [ "$(stat -c %s "$f")" -gt 4000000 ]; then
      n=$(basename "$f" .csv); head -1 "$f" > "$HPCQ_RUN/hdr"
      tail -n +2 "$f" | split -C 3900000 -d -a 2 - "$HPCQ_RUN/$n.part"
      for p in "$HPCQ_RUN/$n".part??; do cat "$HPCQ_RUN/hdr" "$p" > "$HPCQ_OUT/$(basename "$p").csv"; done
    else cp "$f" "$HPCQ_OUT/"; fi
  done
}
pids=()
for l in $lanes; do
  ( "lane$l" ) > "$HPCQ_OUT/lane$l.log" 2>&1 & pids+=($!); echo "lane $l pid $!"
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill $mon 2>/dev/null
for l in $lanes; do echo "== lane $l (tail)"; tail -n 15 "$HPCQ_OUT/lane$l.log"; done
exit $rc
