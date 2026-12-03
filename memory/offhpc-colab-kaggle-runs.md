---
name: offhpc-colab-kaggle-runs
description: How to run backlog and VB2 judge scoring on Colab L4 and Kaggle, gotchas, and where VB2 split A/B scores live (27 Nov 2026)
metadata:
  type: project
  modified: 2026-11-27T13:33:27.012Z
---

27 Nov 2026. Scripts in GM-Andy/indic-talk colab/ (offhpc_setup.sh, offhpc_run.sh, vb2_prep.py, vb2_versions.py, vb2_extra_run.sh); Kaggle private datasets iztanmaymohan/indicsync-{versions,langclips,judgesw,offhpc-code,voxblink2-clips}.

- Colab: `colab --auth adc new -s NAME --gpu L4` (retry on Service Unavailable), runtimes get culled when the kernel is idle: run a keepalive `exec --timeout 300` loop and pull CSVs every 5 min. Only one exec runs at a time (the keepalive blocks others; use `restart-kernel` or stop it first). Background shell jobs in a cloud tool call die at call end: use run_in_background with a long timeout, never `&`. Always set MPLBACKEND=Agg in the Colab venv (mediapipe import fails otherwise). About 165 compute units left on 27 Nov.
- Kaggle: max 2 GPU sessions; token needs kaggle>=1.8 on python>=3.11 (uvx --python 3.12 --with six kaggle); a new dataset version 404s until built, wait for status ready before pushing kernels.
- Extra judges (20_more_judges.py, commit baf1327 of claude/project-thread-t11g1y) run ~5.5 s per clip-pair per process, 3 processes per 24 GB GPU.
- VB2 split A (1,509 clips) core judges: HPC shards 0-2 (claude/project-thread-jl5vpc results/hpcq_collect6) + Colab 3-5; analysis research/backlog/results/vb2_splitA_all. Extra judges split A shards 3-5 only. Split B (1,431 clips, hpc_next/results_hpc/vb2_splitB_sample.csv): core on Kaggle kernels indicsync-vb2b-score-b1/b2, extras on Colab (scores in research/backlog/results/vb2_splitB_scores); analyse once, same scripts, after split A analysis (done).

**Why:** saves re-deriving the infrastructure fixes.
**How to apply:** reuse the runners; set VB2_SPLIT=B for split B. Related: [[kaggle-access]], [[voxblink2-sample]], [[indic-talk-project-state]]
