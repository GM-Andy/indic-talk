#!/bin/bash
B=/scratch/tanmay.mohan.ug24/hpcq/backlog
ls -la --time-style=full-iso $B/done/bk-int-synch.json $B/done/bk-int-synch*.json
ls $B/code/21d1501b9897/hpc_next/31c_synch_reanalyse.sbatch 2>&1
python3 - <<'P'
import json
p="/scratch/tanmay.mohan.ug24/hpcq/backlog/todo/bk-int-synch-excl.json"
t=json.load(open(p)); print("after",t.get("after"),"needs",t.get("needs"),"keys",sorted(t))
P
tail -3 $B/../runs/tapas-cpu-3/code/hpcq/jobs/slurm-18240.out | cut -c1-200
