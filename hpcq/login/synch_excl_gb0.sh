#!/bin/bash
# CPU tasks need gpu_gb 0, else the worker books 8 GB against cap 0 and skips them.
python3 - <<'P'
import json
p="/scratch/tanmay.mohan.ug24/hpcq/backlog/todo/bk-int-synch-excl.json"
t=json.load(open(p)); t["gpu_gb"]=0; json.dump(t,open(p+".tmp","w"),indent=1)
import os; os.replace(p+".tmp",p); print("gpu_gb set", t["gpu_gb"])
P
