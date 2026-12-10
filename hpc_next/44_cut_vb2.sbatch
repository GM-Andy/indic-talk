#!/bin/bash
# Data check: cut 5.2 s audit clips (Split A/B recipe) from downloaded VoxBlink2 utterances, CPU only.
# Env: SEL (selection dir under $WORK/langpilot, default sel_c), ROLE (eval|all|audit_en), DATASET (table label),
#      NAME (output dir and table name under $WORK/datacheck), SHARD i/k (default 0/1), NPROC (default 30).
#SBATCH --job-name=cut_vb2
#SBATCH --account=tapas.pandit
#SBATCH --qos=faculty
#SBATCH --partition=rtx
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=06:00:00
export WORK=${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}
export PATH=$WORK/bin:$PATH
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
OUT=${HPCQ_OUT:-$WORK/datacheck/out}; LP=$WORK/langpilot; SELD=$LP/${SEL:-sel_c}; D=$WORK/datacheck
mkdir -p "$OUT" "$D/clips_${NAME:?}"
S=${SHARD:-0/1}
"$WORK/envs/indicsync2/bin/python" -u "$CODE/research/datacheck/cut_vb2.py" "$SELD/utts.csv" "$SELD/tracks.npz" \
  "${RAW:-$LP/raw}" "$D/clips_$NAME" "$D/table_${NAME}_${S/\//of}.csv" "${DATASET:?}" --role "${ROLE:-eval}" \
  --shard "$S" --nproc "${NPROC:-30}" --ref_h "${REF_H:-0}"
rc=$?
cp "$D/clips_$NAME/_cut_${S/\//of}.csv" "$D/table_${NAME}_${S/\//of}.csv" "$OUT/"
python3 -c "import csv,collections; r=list(csv.DictReader(open('$OUT/_cut_${S/\//of}.csv'))); print(collections.Counter((x['ok'],x['error'][:40]) for x in r).most_common(8))"
exit $rc
