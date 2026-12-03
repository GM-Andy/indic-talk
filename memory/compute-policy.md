---
name: compute-policy
description: Tanmay's standing compute policy - H200 allowed, max utilisation; supersedes repo "never the H200" rule
metadata:
  type: feedback
  modified: 2026-11-26T15:47:38.683Z
---

On 26 Nov 2026 Tanmay asked to use the general_h200, h200 and rtx partitions at max utilisation for informative experiments, and said his `hpc` account (tanmay.mohan.ug24) has far more compute than `hpc5` (Rohan's, max 20 jobs at once). Prefer the `hpc` account for jobs once its hpcq poller is live; hpc5's dataset is to be shared to it via ACL (hpcq/jobs/share_read.sbatch).

**Why:** he wants throughput; the old indic-talk CLAUDE.md "Never the H200" line predates this.
**How to apply:** default to rtx slices, send to H200 when a job needs > 48 GB or the speed-up is worth it; no per-job approval needed once hpcq config approval_partitions is []. Related: [[hpc-job-queue]], [[hpc-accounts]]

26 Nov 22:15 IST: Tanmay asked to prioritise this project's jobs over his other projects (gga, vsl) and pack jobs for max GPU use where it doesn't affect results. hpc5 (Rohan) has hit AssocGrpGRESMinutes, so it is CPU-only; GPU work goes to `hpc`. Cluster GPUs: cn03 4x 1g.24gb, cn02+cn04 2x 2g.48gb each, cn01 2x H200; usually all busy.
Slurm on `hpc` (26 Nov): H200 jobs need `--account=h200_general --qos=h200_general_qos` (no limits); default qos `course` (1 GPU/user, 2 jobs, 36 h) and `general` (1 GPU/user, 4 jobs, 12 h). hpcq h200_pack*.sbatch files set these via #SBATCH lines.
