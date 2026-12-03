---
name: hpc-accounts
description: Which Plaksha HPC SSH aliases on Tanmay's laptop to use, and the standing consent for the hpc5 account
metadata:
  type: project
---

On Tanmay's laptop (Tanmays-Acer), the SSH alias `hpc` is Tanmay's own account (tanmay.mohan.ug24). The alias `hpc5` is team member Rohan Gupta's account. On 26 Nov 2026, Tanmay said that Rohan and the HPC admins consented to its use indefinitely, and he gave every thread the go ahead to use it. hpc5 is expected to hold the 577-clip judge run data on its scratch or home.

**Why:** the laptop's permission check blocks ssh into another person's account unless Tanmay's consent is on record.
**How to apply:** use hpc5 for project work without asking again; if the laptop prompts, Tanmay approves it there. Related: [[indic-talk-project-state]]

H200 quota check 3 Dec 2026 (hpcq/login/h200_quota.sh): no GrpTRESMins / MaxWall / expiry on account h200_general,
QOS h200_general_qos, or Tanmay's tapas.pandit (faculty QOS: 8 GPUs, 20 jobs, 5-day wall) association. Only limit:
2 physical H200s on cn01; usage only lowers fair-share. (The "150 GPU-h/month" in autoresearch-lab is lab policy, not Slurm.)
