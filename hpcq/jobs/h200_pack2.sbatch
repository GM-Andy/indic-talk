#!/bin/bash
# Second H200 (141 GB): lane C, six extra judges (PREREG_JUDGES.md; hpc_next/20_more_judges.sbatch),
# smoke (N_CLIPS=3) then full. Lane D slot reserved for the Z-norm extract once it reads local clips.
# Lanes share the GPU; none measures wall time. Needs hpcq/login/judges_setup.sh done first.
# Usage: h200_pack2.sbatch [lanes]   (default "C")
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=10:00:00
set -uo pipefail
lanes=${*:-C}
H=$HPCQ_CODE/hpc_next; T=/scratch/tanmay.mohan.ug24/indicsync_v2
export ALLOW_H200=1 SLURM_OVERLAP=1 WORK=$T VENV=$T/envs/indicsync2 HPCQ_SCRIPT_DIR=$H REPO_DIR=$H
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 60; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; done ) > "$HPCQ_OUT/gpu_usage.log" 2>&1 &
mon=$!
laneC() {
  cd "$H"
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
pids=()
for l in $lanes; do ( "lane$l" ) > "$HPCQ_OUT/lane$l.log" 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill $mon 2>/dev/null
for l in $lanes; do echo "== lane $l (tail)"; tail -n 25 "$HPCQ_OUT/lane$l.log"; done
exit $rc
