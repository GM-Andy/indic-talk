#!/bin/bash
# Modern-judge tests (research/modern, prereg research/modern/PREREG_MODERN.md). Dev split only: design dev
# (TalkVid v2, MultiTalk v2, VoxBlink2 split A dev); never split B, never the design test split.
# MODE=prep        CPU: dev.csv and train.csv (English MultiTalk fine-tune tracks minus dev speakers, one per speaker)
# MODE=feat        GPU: frozen features, GROUP=core (SyncNet, VTP, MultiVSR, MMS) or pe (PE-AV), SET=dev|train, SHARD=i/k
# MODE=train       GPU: one sync head per visual feature x seed (ARMS), English tracks only
# MODE=score       GPU: score dev clips, all doses, all judges
# MODE=zipa        CPU: audio visible-articulation count + judge-free closure timing (ZIPA + MediaPipe)
# MODE=analyse     CPU: metrics, paired bootstrap tests, summary tables
# MODE=smoke       all of the above on a few clips in $MOD/smoke
# Features and runs stay on scratch under $MOD; only CSV/JSON/MD/logs go to RESULTS.
#SBATCH --job-name=modern
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%j.log
set -uo pipefail
CODE=${HPCQ_CODE:-$(cd "$(dirname "$0")/.." && pwd)}
export WORK=${WORK:-/scratch/$USER/indicsync_v2}
VENV=${VENV:-$WORK/envs/indicsync2}; SN=${SYNCNET_DIR:-$WORK/software/syncnet_python}
RESULTS=${RESULTS:-${HPCQ_OUT:-$CODE/research/modern/results}}
SW=$WORK/software/modern; MOD=${MOD_ROOT:-$WORK/modern}; MODE=${MODE:?}
[ "$MODE" = smoke ] && MOD=$MOD/smoke
MP=${MP_TASK:-$WORK/software/face_landmarker.task}
export XDG_CACHE_HOME=$WORK/cache/xdg TORCH_HOME=$WORK/cache/torch MPLCONFIGDIR=$WORK/cache/mpl HF_HUB_OFFLINE=1 \
       TRANSFORMERS_OFFLINE=1 PATH=$WORK/bin:$PATH PYTHONPATH=$SW/pylib
RUNS=$MOD/${RUNS_NAME:-runs_v2}   # runs_v2: heads trained on the 29 Nov training set (LEDGER C)
mkdir -p "$RESULTS" "$MOD"/{feats_core,feats_pe} "$RUNS" "$MPLCONFIGDIR"
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1
cd "$CODE/research/modern"
SH=${SHARD:-0/1}; SI=${SH%%/*}; SK=${SH##*/}
DOSES=${DOSES:-clean,null18,fps8,crf40,occ75,occfh75}
ARMS=${ARMS:-"sn_v:0 sn_v:1 sn_v:2 vtp:0 vtp:1 vtp:2 mvsr:0 mvsr:1 mvsr:2 pe_v:0 pe_v:1 pe_v:2"}; ARMS=${ARMS//[;@]/ }
FEATS="$MOD/feats_core,$MOD/feats_pe"
lim() { [ "$MODE" = smoke ] && echo "--limit $1"; }
rc=0

prep() {
  python - "$MOD" "$WORK" "${N_TRAIN:-1500}" "$MODE" <<'PY' || return 1
import hashlib, os, sys
import pandas as pd
MOD, W, NT, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
code = os.environ.get("HPCQ_CODE") or os.path.abspath("../..")
d = pd.read_csv(f"{code}/hpc_next/results_hpc/design_manifest_dev.csv", dtype=str)
assert set(d.split) == {"dev"}, "dev manifest holds non-dev rows"
V2, VB = f"{W}/design_versions_v2", f"{W}/design_versions"
d["vdir"] = [VB if ds == "voxblink2" else V2 for ds in d.dataset]; d["flat"] = "0"
d["speaker"] = d.dataset + ":" + d.speaker_id
ok = [os.path.exists(f"{v}/{u}/r100.mp4") and os.path.exists(f"{v}/{u}/r100.wav") for u, v in zip(d.uid, d.vdir)]
print("dev clips", len(d), "with r100 crops", sum(ok)); d = d[ok]
if mode == "smoke":
    d = d.groupby(["dataset", "lang"]).head(4)
d[["uid", "lang", "speaker", "dataset", "vdir", "flat"]].to_csv(f"{MOD}/dev.csv", index=False)
m = pd.read_csv(f"{W}/course/mt/mt_en.csv", dtype=str)
m = m[~m.speaker.isin(set(d[d.dataset == "multitalk"].speaker_id))]
m = m[[os.path.exists(f"{W}/course/mt/crops/{u}.mp4") for u in m.uid]]
print("MultiTalk English tracks with crops", len(m), "speakers", m.speaker.nunique())
KS = int(os.environ.get("MAX_PER_SPK", "10"))   # LEDGER 29 Nov: 1 per speaker gave only ~150 tracks
m = m.sample(frac=1.0, random_state=0).groupby("speaker").head(1 if mode == "smoke" else KS).head(60 if mode == "smoke" else NT)
m["vdir"], m["flat"], m["lang"] = f"{W}/course/mt/crops", "1", "en"
m[["uid", "speaker", "lang", "vdir", "flat"]].to_csv(f"{MOD}/train.csv", index=False)
print("dev", len(d), d.groupby(["dataset", "lang"]).size().to_dict()); print("train tracks", len(m), "speakers", m.speaker.nunique())
PY
  cp "$MOD/dev.csv" "$MOD/train.csv" "$RESULTS/"
}
feat() {
  local set=${SET:-dev} grp=${GROUP:-core} d bb
  d=$([ "$set" = train ] && echo clean || echo "$DOSES")
  bb=$([ "$grp" = pe ] && echo peav || echo sn,mvsr,mms)
  python feats.py --sample "$MOD/$set.csv" --out "$MOD/feats_$grp" --backbones "$bb" --doses "$d" \
    --syncnet_dir "$SN" --code_root "$CODE" --mvsr_repo "$SW/multivsr" --mvsr_ckpt "$SW/multivsr/checkpoints/model.pth" \
    --vtp_ckpt "$SW/multivsr/checkpoints/feature_extractor.pth" --peav "$SW/pe-av-small" --fate_repo "$SW/FATE" \
    --shard "$SI" --nshards "$SK" $(lim 6) 2>&1 | grep -v -i "warn" | tail -n 25
  local r=${PIPESTATUS[0]}
  cp "$MOD/feats_$grp"/feats_log_*.jsonl "$RESULTS/" 2>/dev/null
  return $r
}
train() {
  local steps=${STEPS:-4000} mins=""; [ "$MODE" = smoke ] && { steps=200; mins="--min_train 4 --min_val 0"; }
  for arm in $ARMS; do
    IFS=: read -r vf seed <<< "$arm"; local out=$RUNS/${vf}_s$seed
    [ -s "$out/summary.json" ] && { echo "$vf s$seed: done"; continue; }
    python head.py --feat_dir "$FEATS" --train "$MOD/train.csv" --vfeat "$vf" --seed "$seed" --steps "$steps" --out "$out" $mins \
      2>&1 | grep -E "train clips|'step': (1000|2000|3000|4000|200)\b|done|diverged|Error|error" | cut -c1-300
    cp "$out/train_log.csv" "$RESULTS/train_log_${vf}_s$seed.csv" 2>/dev/null
    cp "$out/summary.json" "$RESULTS/summary_${vf}_s$seed.json" 2>/dev/null || rc=1
  done
}
score() {
  local runs; runs=$(for arm in $ARMS; do IFS=: read -r vf seed <<< "$arm"; d=$RUNS/${vf}_s$seed; [ -s "$d/model.pt" ] && echo "$d"; done | paste -sd,)
  echo "runs: $runs"
  python score.py --feat_dir "$FEATS" --sample "$MOD/dev.csv" --doses "$DOSES" --runs "$runs" --judges sn,pe0 \
    --out "$MOD/scores_dev.csv" 2>&1 | tail -n 4 || rc=1
  python - "$MOD/scores_dev.csv" <<'PY'
import sys, pandas as pd
S = pd.read_csv(sys.argv[1]); print(S.groupby(["judge", "dose"]).size().unstack().iloc[:, :3].to_string())
print("NaN scores by judge:", S.groupby("judge").score.apply(lambda x: round(x.isna().mean(), 4)).to_dict())
PY
}
zipa() {
  python zipa_ev.py --sample "$MOD/dev.csv" --model "$SW/zipa/model.onnx" --tokens "$SW/zipa/tokens.txt" --mp_model "$MP" \
    --code_root "$CODE" --threads "${SLURM_CPUS_PER_TASK:-4}" --out "$MOD/zipa_dev.csv" $(lim 12) 2>&1 | grep -v -i warn | tail -n 5
  local r=${PIPESTATUS[0]}; cp "$MOD/zipa_dev.csv" "$RESULTS/" 2>/dev/null; return $r
}
analyse() {
  python analyse.py "$MOD/scores_dev.csv" "$RESULTS/analysis" --zipa "$MOD/zipa_dev.csv" --B "${BOOT:-500}" --min_en_swaps "${MIN_SW:-50}" 2>&1 | tail -n 30
}
case "$MODE" in
  prep) prep || rc=1 ;;
  feat) feat || rc=1 ;;
  train) train ;;
  score) score ;;
  zipa) zipa || rc=1 ;;
  analyse) analyse || rc=1 ;;
  smoke) prep || rc=1
         for g in core pe; do GROUP=$g SET=train feat || rc=1; GROUP=$g SET=dev feat || rc=1; done
         ARMS="mvsr:0 sn_v:0 pe_v:0"; train; score; zipa || rc=1; BOOT=20 MIN_SW=5 analyse || rc=1 ;;
  *) echo "unknown MODE $MODE"; exit 2 ;;
esac
echo "exit $rc"; exit $rc
