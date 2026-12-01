#!/bin/bash
# Long-lived CPU worker (no GPU, qos general, 12:00:00): runs backlog tasks with "gpu": "none" side by
# side (hpcq/worker.py, CPU_WORKER=1): preprocessing for GPU runs, analyses, ablation grids.
# Works on both accounts; the venv is the account's own indicsync2.
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=24:00:00
set -uo pipefail
# Keep this worker alive: no idle exit, and queue a successor that starts when this job ends (max 8 hops).
export IDLE_MIN=${IDLE_MIN:-100000}
_hop=${CHAIN:-0}
if [ "$_hop" -lt 8 ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  _cmd=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1)
  [ -f "$_cmd" ] && sbatch --parsable --dependency=afterany:$SLURM_JOB_ID --export=ALL,CHAIN=$((_hop+1)) "$_cmd" | sed 's/^/successor job: /' || echo "no successor (script path not found)"
fi
export CPU_WORKER=1 BACKLOG=${BACKLOG:-/scratch/$USER/hpcq/backlog}
case $USER in
  rohan.gupta.ug24) W=/scratch/rohan.gupta.ug24/indicsync_v2; export VENV=${VENV:-/scratch/rohan.gupta.ug24/venvs/indicsync2} ;;
  *) W=/scratch/$USER/indicsync_v2; export VENV=${VENV:-$W/envs/indicsync2} ;;
esac
export XDG_CACHE_HOME=$W/cache/xdg MPLCONFIGDIR=$W/cache/mpl HF_HOME=$W/cache/huggingface HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
PY=$(command -v python3); [ -x "$VENV/bin/python" ] && PY=$VENV/bin/python
( while sleep 120; do echo "$(date +%T) load $(cut -d' ' -f1 /proc/loadavg) mem $(free -g | awk '/Mem/ {print $3}')G"; done ) > "$HPCQ_OUT/cpu_usage.log" 2>&1 &
mon=$!
"$PY" "$HPCQ_CODE/hpcq/worker.py" 2>&1 | tee "$HPCQ_OUT/worker.log"
kill $mon 2>/dev/null
