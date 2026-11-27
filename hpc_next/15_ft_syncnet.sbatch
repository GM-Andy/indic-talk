#!/bin/bash
# Judge fine-tune, step 2 (21 Nov 2026): continue training StableSyncNet from the public
# checkpoint on one language of MultiTalk, with identical N, steps, seed and settings for
# every language. FT_LANG=ja is the "judge trained on Japanese" the 17 Nov review asked
# for (none is public); FT_LANG=en is the control. If the Japanese penalty is caused by
# the judge's English-heavy training data, ja-FT should shrink the ja gap and en-FT should
# not. Input: 15_ft_prep.sbatch track lists. Then score with: STABLE_CKPT=$WORK/ft/<lang>/final.pt JUDGES=stable_syncnet 08_judges.
# Submit: FT_LANG=ja sbatch --account=courses --qos=course --gres=gpu:1 15_ft_syncnet.sbatch
#SBATCH --job-name=ft_syncnet
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -euo pipefail
: "${FT_LANG:?set FT_LANG=ja or en}"
WORK=${WORK:-/scratch/$USER/indicsync_v2}
LS=${LS_DIR:-$WORK/software/LatentSync}
STEPS=${FT_STEPS:-3000} BS=${FT_BS:-64}
OUT=${FT_OUT:-$WORK/ft/$FT_LANG} LISTS=${FT_LISTS:-$WORK/mt_train/lists}
FT_SEED=${FT_SEED:-}   # empty keeps the config seed (42, the first run)
mkdir -p "$OUT/mel"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"
elif [ -n "${CONDA_SH:-}" ]; then source "$CONDA_SH"; conda activate "${ENV_NAME:-indicsync2}"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python - "$LS" "$OUT" "$LISTS" "$FT_LANG" "$STEPS" "$BS" "$FT_SEED" <<'PY'
import sys
from omegaconf import OmegaConf
ls, out, lists, lang, steps, bs, seed = sys.argv[1:8]
c = OmegaConf.load(f"{ls}/configs/syncnet/syncnet_16_pixel_attn.yaml")
c.ckpt.resume_ckpt_path = f"{ls}/checkpoints/stable_syncnet.pt"
c.ckpt.save_ckpt_steps = 1000
c.data.train_output_dir = out
c.data.train_fileslist = f"{lists}/train_{lang}.txt"
c.data.train_data_dir = ""
c.data.val_fileslist = f"{lists}/val_{lang}.txt"
c.data.val_data_dir = ""
c.data.audio_mel_cache_dir = f"{out}/mel"
c.data.batch_size = int(bs)
c.data.num_workers = 6
c.data.num_val_samples = 4 * int(bs)
c.run.max_train_steps = int(steps)
c.run.validation_steps = 500
if seed:
    holder = c.run if "seed" in c.run else c
    if "seed" not in holder:
        sys.exit("no seed key in the LatentSync config")
    holder.seed = int(seed)
    print("seed:", holder.seed)
OmegaConf.save(c, f"{out}/config.yaml")
print(OmegaConf.to_yaml(c.data), OmegaConf.to_yaml(c.run))
PY

cd "$LS"
# The public checkpoint may carry no global_step; training then counts from 0 to STEPS.
# insightface needs GLIBCXX_3.4.32; the cluster libstdc++ is older, the mfa_env copy is new enough
LD_PRELOAD=${NEW_LIBSTDCXX:-${WORK:-/scratch/tanmay.mohan.ug24/indicsync_v2}/mfa_env/lib/libstdc++.so.6} \
torchrun --nnodes=1 --nproc_per_node=1 --master_port=$((20000 + RANDOM % 9000)) \
    -m scripts.train_syncnet --config_path "$OUT/config.yaml"
# train_syncnet writes $OUT/train-<timestamp>/checkpoints/checkpoint-<step>.pt
last=$(ls -t "$OUT"/train-*/checkpoints/checkpoint-*.pt 2>/dev/null | head -1 || true)
[ -n "$last" ] && ln -sf "$last" "$OUT/final.pt" && echo "final checkpoint: $last"
grep -h "Validation loss" "$OUT"/train-*/*.log 2>/dev/null || true
