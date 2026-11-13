#!/usr/bin/env bash
# IndicSync v2: environment check, run on the LOGIN node before anything else.
# Read-only: nothing is installed, nothing runs longer than 2 minutes, and no
# passwords or keys are printed, stored or asked for.

# ---- check with `sinfo` and edit before running ----
GPU_PARTITION=${GPU_PARTITION:-rtx}     # partition with the 2x RTX 6000 (48 GB); never the H200 one
GRES=${GRES:-gpu:1g.24gb:1}                     # gres spec for one GPU; check `scontrol show node <node>`
ACCOUNT=${ACCOUNT:-}                    # SLURM account if the cluster requires one; empty otherwise
OLD_DATA=${OLD_DATA:-/scratch/$USER/indicsync}   # earlier raw data, may be unusable

ACC=()
[ -n "$ACCOUNT" ] && ACC=(--account "$ACCOUNT")

section() { printf '\n===== %s =====\n' "$1"; }

section "1. Partitions (sinfo -s)"
sinfo -s
echo
echo "Default GPU_PARTITION='$GPU_PARTITION'; edit the variables at the top of this file"
echo "if the RTX 6000 nodes live somewhere else."

section "2. Disk quota and free space"
quota -s 2>/dev/null || echo "quota -s not available on this system"
df -h "$HOME" /scratch/"$USER" 2>/dev/null || echo "df failed"

section "3. Old data at $OLD_DATA (top 2 levels, sizes)"
if [ -d "$OLD_DATA" ]; then
    echo "exists: yes"
    ls -la "$OLD_DATA" 2>/dev/null | head -30
    echo "--- sizes (maxdepth 2, may take a minute) ---"
    timeout 180 du -h --max-depth=2 "$OLD_DATA" 2>/dev/null | sort -h | tail -40
    echo "total files: $(find "$OLD_DATA" -type f 2>/dev/null | wc -l)"
else
    echo "exists: no (the new scripts use /scratch/\$USER/indicsync_v2 instead)"
fi

section "4. GPUs: 2-minute srun on partition '$GPU_PARTITION' (expect RTX 6000)"
srun "${ACC[@]}" --partition="$GPU_PARTITION" --gres="$GRES" --time=2 \
    --job-name=indicsync_chk bash -c 'hostname; echo; nvidia-smi' \
    || echo "srun GPU check FAILED (wrong partition/gres name? see sinfo -s and scontrol show node)"

section "5. Internet from a compute node (youtube.com and huggingface.co)"
srun "${ACC[@]}" --partition="$GPU_PARTITION" --time=2 \
    --job-name=indicsync_net bash -c '
    for u in https://www.youtube.com https://huggingface.co; do
        code=$(curl -sI --max-time 20 -o /dev/null -w "%{http_code}" "$u") \
            && echo "$u -> HTTP $code" || echo "$u -> UNREACHABLE"
    done' \
    || echo "srun internet check FAILED"

section "6. What to do with this output"
cat <<'EOF'
- Note the real partition names and set GPU_PARTITION (and the CPU partition used when
  submitting 03_coupling.sbatch) accordingly.
- If the compute node cannot reach youtube.com, run 01_download.sh on the login node.
- If compute nodes cannot reach huggingface.co / a3s.fi, run 02_env.sh where there is
  internet: it downloads every weight exactly once.
- The old /scratch/$USER/indicsync data is not used by the new scripts; they only check
  that it exists (above) in case its clips can be salvaged later.
EOF
