#!/bin/bash
# Read-only: task spec JSON, first 60 log lines (MediaPipe warnings filtered), and other tasks/snapshots named bk-design-mfa.
B=/scratch/tanmay.mohan.ug24/hpcq/backlog
for s in failed done running todo; do [ -f $B/$s/bk-design-mfa.json ] && { echo "######## spec ($s)"; cat $B/$s/bk-design-mfa.json | cut -c1-600; }; done
echo "######## out dir"; ls -la $B/out | grep -E "bk-design-mfa|viseme|lipspeed"; ls -la $B/out/bk-design-mfa* | head -30
echo "######## log head"; grep -v inference_feedback_manager $B/out/bk-design-mfa/task.log | head -60 | cut -c1-300
echo "######## other tasks defining the id or writing lipspeed"
grep -l '"bk-design-mfa' $B/*/*.json 2>/dev/null | head; grep -rl "lipspeed" $B/code/*/hpc_next/*.sbatch $B/code/*/hpc_next/*.py $B/code/*/hpcq/login/*.sh 2>/dev/null | head
echo "######## snapshots"; ls -lt $B/code | head -8
