---
name: hpc-tapas-faculty-account
description: Slurm account tapas.pandit (QOS faculty) lets the hpc account queue 20 jobs and hold up to 8 GPUs on rtx slices; use for extra hpcq workers
metadata:
  type: reference
  modified: 2026-11-27T19:34:11.765Z
---

Tanmay (27 Nov 2026): through the faculty association `-A tapas.pandit` we can queue up to 20 jobs at once, and a labmate (Udaiveer) held 6 GPUs this way. Any node cn01-cn04 is fine.

Checked in sacctmgr: account tapas.pandit has QOS `faculty` = 5 day max wall, MaxTRESPU gres/gpu=8, MaxJobsPU 20. The account `general` (qos general) is separate: 1 GPU, 12 h.

hpcq worker scripts for it: hpcq/jobs/worker_tapas.sbatch (GPU, choose slice with --gres gpu:2g.48gb:1 or gpu:1g.24gb:1, partition rtx) and worker_tapas_cpu.sbatch (CPU worker, --gres ""), on branch claude/project-thread-jl5vpc of indic-talk. First batch 27 Nov: 4x 2g.48gb, 4x 1g.24gb, 2x CPU (ids tapas-w48-*, tapas-w24-*, tapas-cpu-*).

**Why:** the general account capped us at one rtx GPU plus the two H200s, so throughput was low.
**How to apply:** when the backlog is deep, keep 8 faculty GPU workers and 1-2 CPU workers alive; each worker books at most 24 h so replace them before expiry. See [[indic-talk-project-state]].
