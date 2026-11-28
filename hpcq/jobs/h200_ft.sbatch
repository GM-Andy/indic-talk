#!/bin/bash
# One H200: fine-tuned StableSyncNet seeds, side by side (each lane needs ~6 GB scoring and
# fits a 24 GB slice for training, so four trainings share the GPU without changing results).
#   lane E42: score the existing en-FT seed-42 checkpoint on TalkVid (rerun of job 15428)
#   lanes ja43 ja44 en43 en44: fine-tune with FT_SEED (same N, steps, batch as seed 42), then
#             score on TalkVid exactly like judges_ft_ja.csv (stable_syncnet, r076 r100 r132 r1null)
# Usage: h200_ft.sbatch [lanes]   (default: all five). FT_STEPS override for a smoke run.
# A lane with an existing final.pt only scores (FT_RETRAIN=1 forces training). Scoring resumes from the
# rows already in res_<name>/<name>.csv. FT_VERSIONS and SHIFTS narrow the scoring grid.
#SBATCH --account=h200_general
#SBATCH --qos=h200_general_qos
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=10:00:00
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail
lanes=${*:-E42 ja43 ja44 en43 en44}
H=$HPCQ_CODE/hpc_next; T=/scratch/tanmay.mohan.ug24/indicsync_v2; R=/scratch/rohan.gupta.ug24/indicsync_v2
export ALLOW_H200=1 SLURM_OVERLAP=1 VENV=$T/envs/indicsync2 WORK=$T CLIPS=$T/clips
export XDG_CACHE_HOME=$T/cache/xdg MPLCONFIGDIR=$T/cache/mpl HF_HOME=$T/cache/huggingface HF_HUB_OFFLINE=1
export LS_DIR=$T/software/LatentSync SY_DIR=$T/software/Synchformer SYNCNET_PY=$H/syncnet_kaggle_bridge.py
export SYNCNET_PY_DIR=$T/software/syncnet_python CLIP_TABLE=$HPCQ_CODE/team_per_clip_hpc.csv
export FT_LISTS=${FT_LISTS:-$R/mt_train/lists} FT_STEPS=${FT_STEPS:-3000} FT_BS=${FT_BS:-64}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 60; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; done ) > "$HPCQ_OUT/gpu_usage.log" 2>&1 &
mon=$!
score() {  # score <ckpt> <name>: TalkVid r-versions, stable_syncnet only, the 577-clip sample
  local res=${FT_RES_ROOT:-$HPCQ_RUN}/res_$2; mkdir -p "$res"; cp -n "$H/results_hpc/judge_sample.csv" "$res/"
  (cd "$H" && SKIP_LIP=1 RESULTS=$res STABLE_CKPT=$1 JUDGES=stable_syncnet JUDGES_NAME=$2 VERSIONS=${FT_VERSIONS:-r076,r100,r132,r1null} \
     HPCQ_SCRIPT_DIR=$H REPO_DIR=$H bash 08_judges.sbatch) || return 1
  cp "$res/$2.csv" "$HPCQ_OUT/"
}
lane() {
  case $1 in
    E42) score "$R/ft/en/train-2026_11_22-00:24:44/checkpoints/checkpoint-3000.pt" judges_ft_en ;;
    *) local L=${1:0:2} S=${1:2}; local O=$T/ft_seeds/${L}_s$S
       if [ -e "$O/final.pt" ] && [ "${FT_RETRAIN:-0}" != 1 ]; then
         echo "final.pt exists ($(readlink -f "$O/final.pt")): skip training, score only"   # a requeue must not retrain (rows would mix checkpoints)
       else
         (cd "$H" && FT_LANG=$L FT_SEED=$S FT_OUT=$O bash 15_ft_syncnet.sbatch) || return 1
       fi
       grep -h "Validation loss" "$O"/train-*/*.log > "$HPCQ_OUT/val_${L}_s$S.txt" 2>/dev/null
       [ -e "$O/final.pt" ] || { echo "no final.pt in $O"; return 1; }
       score "$(readlink -f "$O/final.pt")" "judges_ft_${L}_s$S" ;;
  esac
}
pids=()
for l in $lanes; do
  ( lane "$l" ) > "$HPCQ_OUT/lane_$l.log" 2>&1 & pids+=($!); echo "lane $l pid $!"
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
kill $mon 2>/dev/null
for l in $lanes; do echo "== lane $l (tail)"; tail -n 12 "$HPCQ_OUT/lane_$l.log"; done
exit $rc
