#!/bin/bash
# Course fix on one Kaggle session (2 T4): crops of English training clips, 6 fine-tunes
# (norm run / clip_conv x seeds 0,1,2), then scoring on the 577-clip study set.
R=/kaggle/tmp/repo; PY=/kaggle/tmp/venv/bin/python; VD=$(cat /kaggle/tmp/vdir); O=/kaggle/working/out
SN=/kaggle/tmp/sw/syncnet_python; C=/kaggle/tmp/crops; E=/kaggle/tmp/ext
STEPS=${STEPS:-3000}; NTRAIN=${NTRAIN:-0}; LIMIT=${LIMIT:-0}
cd $R
$PY course/diag.py --versions $VD --sample hpc_next/results_hpc/judge_sample.csv --sw /kaggle/tmp/sw \
  --w /kaggle/tmp/w --out $O/sample --judges none > $O/sample.log 2>&1
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g $PY fix/extract.py --manifest fix/manifest_train2.csv --out $E --syncnet_dir $SN \
    --shard $g --nshards 2 --limit $NTRAIN --save_crops $C > $O/extract_$g.log 2>&1 &
done
wait
echo "crops: $(ls $C/*.mp4 | wc -l)"; grep -c True $E/extract_log_*.csv
train() {  # gpu norm seed
  CUDA_VISIBLE_DEVICES=$1 $PY course/train_fix.py --crops $C --log $E/extract_log_0.csv,$E/extract_log_1.csv \
    --manifest fix/manifest_train2.csv --exclude_speakers hpc_next/results_hpc/judge_sample.csv \
    --syncnet_dir $SN --arm softmax --norm $2 --seed $3 --L 24 --steps $STEPS --workers 2 \
    --out /kaggle/tmp/runs/$2_s$3 > $O/train_$2_s$3.log 2>&1
  mkdir -p $O/runs/$2_s$3; cp /kaggle/tmp/runs/$2_s$3/*.csv $O/runs/$2_s$3/ 2>/dev/null
}
(train 0 run 0; train 0 clip_conv 1; train 0 run 2) &
(train 1 clip_conv 0; train 1 run 1; train 1 clip_conv 2) &
wait
RUNS=$(ls -d /kaggle/tmp/runs/*/ | sed 's:/$::' | tr '\n' ',')
CUDA_VISIBLE_DEVICES=0 $PY course/eval_fix.py --versions $VD --sample $O/sample/sample_used.csv --syncnet_dir $SN \
  --runs pretrained:run,pretrained:clip_conv,$(echo $RUNS | cut -d, -f1-3) --out $O/eval --limit $LIMIT > $O/eval_0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY course/eval_fix.py --versions $VD --sample $O/sample/sample_used.csv --syncnet_dir $SN \
  --runs $(echo $RUNS | cut -d, -f4-6) --out $O/eval --limit $LIMIT > $O/eval_1.log 2>&1 &
wait
tail -3 $O/train_*.log $O/eval_*.log
