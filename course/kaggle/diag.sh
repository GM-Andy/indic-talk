#!/bin/bash
# Course diagnosis on one Kaggle session: SyncNet+StableSyncNet on GPU 0, Synchformer on GPU 1.
R=/kaggle/tmp/repo; PY=/kaggle/tmp/venv/bin/python; VD=$(cat /kaggle/tmp/vdir); O=/kaggle/working/out
LIMIT=${LIMIT:-0}
cd $R
CUDA_VISIBLE_DEVICES=0 $PY course/diag.py --versions $VD --sample hpc_next/results_hpc/judge_sample.csv \
  --sw /kaggle/tmp/sw --w /kaggle/tmp/w --out $O/diag_a --judges syncnet,stable --limit $LIMIT > $O/diag_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY course/diag.py --versions $VD --sample hpc_next/results_hpc/judge_sample.csv \
  --sw /kaggle/tmp/sw --w /kaggle/tmp/w --out $O/diag_b --judges synch --limit $LIMIT > $O/diag_b.log 2>&1 &
wait
tail -5 $O/diag_a.log $O/diag_b.log
