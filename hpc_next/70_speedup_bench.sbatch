#!/bin/bash
# Speed-up benchmark (speedup/README.md): old vs fast code on real clips, one 24 GB slice lane, ~40 min [estimate].
# Writes everything to $RESULTS (the queue output): bench_*.txt, streams_{old,fast}/streams.csv, ft_{old,fast}/train_log.csv,
# and SUMMARY.txt with the pass/fail lines. Reads only; touches no running task's directories.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
export RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/speedup/results}}
VENV=${VENV:-$WORK/envs/indicsync2}
export SYNCNET_PY_DIR=${SYNCNET_PY_DIR:-$WORK/software/syncnet_python}
export SY_DIR=${SY_DIR:-$WORK/software/Synchformer} SY_CKPT=${SY_CKPT:-23-12-23T18-33-57}
export VERSIONS_DIR=${VERSIONS_DIR:-$WORK/versions}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLCONFIGDIR=$WORK/cache/mpl XDG_CACHE_HOME=$WORK/cache/xdg
RUN=${HPCQ_RUN:-$WORK/tmp_speedup}/speedup_$$
mkdir -p "$RESULTS" "$RUN"
source "$VENV/bin/activate"
nvidia-smi -L | head -2 | tee "$RESULTS/gpu.txt"
cd "$CODE"
S=$RESULTS/SUMMARY.txt; : > "$S"
sec() { date +%s.%N; }

# 1. SyncNet scorer: bridge vs fast_judges on 20 r100 clips x 3 shifts
python speedup/bench_syncnet.py --manifest hpc_next/results_hpc/judge_sample.csv --versions_dir "$VERSIONS_DIR" \
  --limit 20 --tmp "$RUN" --out "$RESULTS/bench_syncnet.csv" > "$RESULTS/bench_syncnet.txt" 2>&1
tail -3 "$RESULTS/bench_syncnet.txt" | sed 's/^/syncnet: /' >> "$S"

# 2. Synchformer: full model per shift vs visual cache, 6 clips x 7 shifts + 1 swap
V=$(python - <<'PY'
import os, pandas as pd
s = pd.read_csv("hpc_next/results_hpc/judge_sample.csv", dtype=str)
s = s.groupby("group").head(2).head(6)
print(",".join(f"{os.environ['VERSIONS_DIR']}/{u}/r100.mp4" for u in s.uid))
PY
)
python speedup/bench_synch.py --videos "$V" --sy_dir "$SY_DIR" --ckpt "$SY_CKPT" > "$RESULTS/bench_synch.txt" 2>&1
tail -2 "$RESULTS/bench_synch.txt" | sed 's/^/synch: /' >> "$S"

# 3. 24_streams end to end, 4 clips per language, 3 conditions, FAST_JUDGES=0 vs 1
for M in old fast; do
  F=0; [ $M = fast ] && F=1
  t0=$(sec)
  FAST_JUDGES=$F LIMIT=4 CONDS=a_null,v_null,v_crf34 RESULTS=$RESULTS/streams_$M STREAM_TMP=$RUN/st_$M BRIDGE_TMP=$RUN/br_$M \
    HPCQ_OUT= REPO_DIR=$CODE/hpc_next VENV=$VENV bash hpc_next/24_streams.sbatch > "$RESULTS/streams_$M.log" 2>&1
  echo "streams $M seconds $(python -c "print(round($(sec)-$t0))")" >> "$S"
done
python - >> "$S" <<'PY'
import os, pandas as pd
R = os.environ["RESULTS"]
k = ["uid", "cond", "audio_uid", "judge"]
o = pd.read_csv(f"{R}/streams_old/streams.csv"); f = pd.read_csv(f"{R}/streams_fast/streams.csv")
m = o.merge(f, on=k, suffixes=("_o", "_f"))
for j, g in m.groupby("judge"):
    print(f"streams {j}: rows {len(g)}, max |d score| {(g.score_o - g.score_f).abs().max():.2e}, "
          f"pred equal {(g.pred_offset_o == g.pred_offset_f).mean():.3f}")
PY

# 4. Course fine-tune: original loader + stacked windows vs fast loader + sliding lip, 300 steps, seed 0
CW=$WORK/course/mt
for M in old fast; do
  F=0; [ $M = fast ] && F=1
  python speedup/train_fix_fast.py --crops "$CW/crops" --log "$CW/log.csv" --manifest "$CW/mt_en.csv" \
    --exclude_speakers hpc_next/results_hpc/judge_sample.csv --syncnet_dir "$SYNCNET_PY_DIR" --arm softmax --norm run \
    --seed 0 --L 24 --steps 300 --save_every 300 --workers 3 --fast_data $F --sliding_lip $F \
    --meta_cache "$RUN/clipmeta.npz" --out "$RUN/ft_$M" > "$RESULTS/ft_$M.log" 2>&1
  mkdir -p "$RESULTS/ft_$M"; cp "$RUN/ft_$M/train_log.csv" "$RESULTS/ft_$M/" 2>/dev/null
done
python - >> "$S" <<'PY'
import os, pandas as pd
R = os.environ["RESULTS"]
o = pd.read_csv(f"{R}/ft_old/train_log.csv"); f = pd.read_csv(f"{R}/ft_fast/train_log.csv")
to, tf = o[o.split == "train"], f[f.split == "train"]
m = to.merge(tf, on="step", suffixes=("_o", "_f"))
rate = lambda t: (t.sec.iloc[-1] - t.sec.iloc[1]) / (t.step.iloc[-1] - t.step.iloc[1])
print(f"finetune s/step old {rate(to):.3f} fast {rate(tf):.3f} (fast includes no meta time; see ft_fast.log)")
print(f"finetune peak GB old {to.peak_gb.max()} fast {tf.peak_gb.max()}")
print(f"finetune max |d train loss| over logged steps {(m.loss_o - m.loss_f).abs().max():.2e}; "
      f"val loss old {o[o.split=='val'].loss.iloc[-1]:.4f} fast {f[f.split=='val'].loss.iloc[-1]:.4f}")
PY
cat "$S"
rm -rf "$RUN"
