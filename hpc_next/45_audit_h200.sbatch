#!/bin/bash
# Data check: the exp 3 audit table (research/audit/audit_judges.py) on one H200, NPAR shards side by side.
# Env: TABLE (absolute path), NAME (output prefix), NPAR (default 10), JUDGES, SHIFTS as in 40_audit_judges.sbatch.
# Outputs $WORK/datacheck/audit_$NAME/<NAME>_<i>of<NPAR>.csv (resumable), copied to the job output at the end.
#SBATCH --job-name=audit_h200
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --partition=h200
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=24:00:00
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
CODE=${HPCQ_CODE:?}
HO=${HPCQ_OUT:-$WORK/datacheck/out}; D=$WORK/datacheck/audit_${NAME:?}; mkdir -p "$D" "$HO"
N=${NPAR:-10}
export OMP_NUM_THREADS=3
for i in $(seq 0 $((N-1))); do
  ( OUT=$D SHARD=$i/$N OUT_NAME=${NAME}_${i}of$N HPCQ_OUT=$D bash "$CODE/hpc_next/40_audit_judges.sbatch" > "$D/log_$i.txt" 2>&1 ) &
  sleep 20
done
wait
for i in $(seq 0 $((N-1))); do tail -3 "$D/log_$i.txt"; done
for f in "$D"/${NAME}_*of$N.csv; do   # harvest limit 5 MB per file: split with the header repeated
  b=$(basename "$f" .csv); head -1 "$f" > "$HO/hdr"
  tail -n +2 "$f" | split -C 4500000 -d - "$HO/${b}_part"
  for p in "$HO/${b}"_part*; do cat "$HO/hdr" "$p" > "$p.csv"; rm "$p"; done
done
rm -f "$HO/hdr"
ls -la "$HO"
