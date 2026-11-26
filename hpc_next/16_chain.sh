#!/usr/bin/env bash
# Submission chain for the 17 Nov review items (21 Nov 2026). Runs on the login node in
# tmux. Throttles to the course QoS limit (10 submitted jobs, array tasks count singly).
#   1. manipulation check (CPU) after the k re-render K_RENDER_JOB
#   2. waits for the MultiTalk download (11_multitalk.sh) to finish, then:
#      fine-tune prep (CPU) -> StableSyncNet fine-tunes on ja and en (equal N)
#      MultiTalk test set: 06 -> 10 -> 09 (CPU) -> 07 (8 versions) -> 08 (all judges)
#      fine-tuned judges scored on TalkVid and MultiTalk (stable_syncnet only)
# Every job id is appended to $LOGS/jobs.txt.
set -uo pipefail
source /scratch/$USER/hpcenv.sh
LOGS=/scratch/$USER/logs
H=$REPO_DIR
K_RENDER_JOB=${K_RENDER_JOB:?}
A=(--account=courses --qos=course --parsable)
O() { echo "--output=$LOGS/slurm-%x-%j.log"; }
log() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/jobs.txt"; }
throttle() { while [ "$(squeue -u "$USER" -h -r | wc -l)" -ge "${1:-9}" ]; do sleep 120; done; }
# sub [VAR=value ...] <sbatch args>: env assignments go through env(1), so comma lists
# such as VERSIONS reach the job intact (sbatch --export=A=x,y would split them).
sub() {
    throttle
    local envs=()
    while [[ $# -gt 0 && $1 != -* && $1 == *=* ]]; do envs+=("$1"); shift; done
    env "${envs[@]}" sbatch "${A[@]}" "$@"
}

RV=r076,r100,r132,r1null
ALLV=r076,r100,r132,r1null,k070,k100,k140,k1null

# 1. manipulation check on TalkVid, all 8 versions, after the k re-render
M=$(sub VERSIONS=$ALLV --export=ALL -p rtx -c 8 --mem=24G --time=04:00:00 -J manip_check "$(O)" \
    --dependency=afterok:$K_RENDER_JOB --wrap "source $CONDA_SH; conda activate $ENV_NAME; cd $H; python 13_manip_check.py --n 24")
log "chain: manip_check=$M"

# 2. wait for the download
until grep -q '^EXIT=' "$LOGS/multitalk_dl.log" 2>/dev/null; do sleep 300; done
log "chain: download finished: $(tail -3 "$LOGS/multitalk_dl.log" | tr '\n' ' ')"
MT="CLIP_SET=multitalk CLIP_TABLE=$RESULTS/multitalk_clips.csv"

P=$(sub --export=ALL --gres=gpu:1 "$(O)" "$H/15_ft_prep.sbatch")
FJ=$(sub FT_LANG=ja --export=ALL --gres=gpu:1 --dependency=afterok:$P "$(O)" "$H/15_ft_syncnet.sbatch")
FE=$(sub FT_LANG=en --export=ALL --gres=gpu:1 --dependency=afterok:$P "$(O)" "$H/15_ft_syncnet.sbatch")
log "chain: ft_prep=$P ft_ja=$FJ ft_en=$FE"

M06=$(sub $MT --export=ALL --gres=gpu:1 "$(O)" "$H/06_preprocess.sbatch")
M10=$(sub $MT --export=ALL --gres=gpu:1 --dependency=afterok:$M06 "$(O)" "$H/10_asd.sbatch")
M09=$(sub $MT --export=ALL --dependency=afterok:$M06 "$(O)" "$H/09_phonetic_cpu.sbatch")
M07=$(sub $MT VERSIONS=$ALLV --export=ALL --gres=gpu:1 --array=0-3 --time=03:00:00 \
      --dependency=afterok:$M10 --output="$LOGS/slurm-%x-%A_%a.log" "$H/07_interventions.sbatch")
M08=$(sub $MT VERSIONS=$ALLV --export=ALL --gres=gpu:1 --time=12:00:00 \
      --dependency=afterok:$M07 "$(O)" "$H/08_judges.sbatch")
log "chain: multitalk 06=$M06 10=$M10 09=$M09 07=$M07 08=$M08"

for L in ja en; do
    F=$([ $L = ja ] && echo $FJ || echo $FE)
    CK=$WORK/ft/$L/final.pt
    S1=$(sub STABLE_CKPT=$CK JUDGES=stable_syncnet JUDGES_NAME=judges_ft_$L VERSIONS=$RV \
         --export=ALL --gres=gpu:1 --time=06:00:00 --dependency=afterok:$F "$(O)" "$H/08_judges.sbatch")
    S2=$(sub $MT STABLE_CKPT=$CK JUDGES=stable_syncnet JUDGES_NAME=judges_ft_$L VERSIONS=$RV \
         --export=ALL --gres=gpu:1 --time=06:00:00 --dependency=afterok:$F:$M07 "$(O)" "$H/08_judges.sbatch")
    log "chain: ft_$L scoring talkvid=$S1 multitalk=$S2"
done
log "chain: all submitted"
