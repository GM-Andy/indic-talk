#!/bin/bash
B=/scratch/tanmay.mohan.ug24/hpcq
f=$B/runs/tapas-cpu-3/code/hpcq/jobs/slurm-18240.out
tail -12 $f | cut -c1-250
echo ---; ls $B/backlog/running $B/backlog/failed | grep -E "attr|synch-excl"
ls -la --time-style=full-iso $B/backlog/running | head
