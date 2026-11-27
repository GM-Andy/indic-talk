#!/bin/bash
# Second H200 (141 GB): lane C, six extra judges (PREREG_JUDGES.md; hpc_next/20_more_judges.sbatch),
# smoke (N_CLIPS=3) then full. Lane D: Z-norm fix pilot F1-F3 (research/fix/PREREG_FIX.md;
# fix/run_fix_hpc.sbatch), smoke LIMIT=3 then the 577-clip run (< 3 GB GPU, ~20 min).
# Lanes share the GPU; none measures wall time. Needs hpcq/login/judges_setup.sh done first.
# Usage: h200_pack2.sbatch [lanes]   (default "C D")
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=10:00:00
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail
lanes=${*:-C D}
H=$HPCQ_CODE/hpc_next; T=/scratch/tanmay.mohan.ug24/indicsync_v2
export ALLOW_H200=1 SLURM_OVERLAP=1 WORK=$T VENV=$T/envs/indicsync2 HPCQ_SCRIPT_DIR=$H REPO_DIR=$H
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 60; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; done ) > "$HPCQ_OUT/gpu_usage.log" 2>&1 &
mon=$!
laneC() {
  cd "$H"
  rc=${JUDGES_SETUP_RC:-/scratch/tanmay.mohan.ug24/hpcq/runs/judges-setup-1/exit_code}
  for i in $(seq 120); do [ -f "$rc" ] && break; echo "waiting for judges setup ($i)"; sleep 60; done
  [ "$(cat "$rc" 2>/dev/null)" = 0 ] || { echo "judges setup not finished or failed (rc file $rc)"; return 1; }
  export RESULTS=$HPCQ_RUN/judges_extra_smoke; mkdir -p "$RESULTS"
  N_CLIPS=3 bash 20_more_judges.sbatch || return 1
  cp "$RESULTS/judges_extra.csv" "$HPCQ_OUT/judges_extra_smoke.csv"
  export RESULTS=$HPCQ_RUN/judges_extra; mkdir -p "$RESULTS"
  bash 20_more_judges.sbatch || return 1
  f=$RESULTS/judges_extra.csv
  if [ "$(stat -c %s "$f")" -gt 4000000 ]; then
    head -1 "$f" > "$HPCQ_RUN/hdr"; tail -n +2 "$f" | split -C 3900000 -d -a 2 - "$HPCQ_RUN/je.part"
    for p in "$HPCQ_RUN"/je.part??; do cat "$HPCQ_RUN/hdr" "$p" > "$HPCQ_OUT/judges_extra.$(basename "$p" | cut -d. -f2).csv"; done
  else cp "$f" "$HPCQ_OUT/"; fi
}
laneD() {
  export REPO_DIR=$HPCQ_CODE SYNCNET_DIR=$T/software/syncnet_python XDG_CACHE_HOME=$T/.cache
  cd "$HPCQ_CODE"
  OUT=$HPCQ_RUN/fix_smoke RESULTS_DIR=$HPCQ_RUN/fix_smoke_res LIMIT=3 bash fix/run_fix_hpc.sbatch
  n=$(ls "$HPCQ_RUN/fix_smoke" | wc -l); echo "smoke feature files: $n"   # analysis needs >= 20 en clips
  [ "$n" -gt 1 ] || { echo "smoke produced no features; stopping lane D"; return 1; }
  OUT=$HPCQ_RUN/fix_feats RESULTS_DIR=$HPCQ_OUT/fix_results bash fix/run_fix_hpc.sbatch
  cp "$HPCQ_RUN/fix_feats"/extract_log_*.csv "$HPCQ_OUT/fix_results/" 2>/dev/null
}
pids=()
for l in $lanes; do ( "lane$l" ) > "$HPCQ_OUT/lane$l.log" 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill $mon 2>/dev/null
for l in $lanes; do echo "== lane $l (tail)"; tail -n 25 "$HPCQ_OUT/lane$l.log"; done
exit $rc
