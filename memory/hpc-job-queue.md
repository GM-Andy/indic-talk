---
name: hpc-job-queue
description: How cloud sessions run HPC jobs (hpcq git queue + long-lived backlog workers), live status and gotchas
metadata:
  type: project
  modified: 2026-11-26T18:42:43.887Z
---

Cloud sessions cannot reach the Plaksha HPC (campus/VPN only); laptop sessions burn Tanmay's 5h limit, so HPC work is driven from cloud via `hpcq` (GM-Andy/indic-talk `hpcq/`, docs hpcq/README.md + SETUP.md). Cloud pushes code to `code/<id>` and spec to `jobs/<id>.json` on branch `queue` of private repo tanmayBeginsJourney/hpc-queue; pollers on login node master1 (cron, 5 min) for `hpc` (tanmay, max_active 20, H200 allowed without approval, HPCQ_HOME=/scratch/tanmay.mohan.ug24/.hpcq) and `hpc5` (rohan, CPU only now). Live since 26 Nov.

Gotchas: CPU-only jobs must pass `--gres ""` (else the poller adds default gpu:1g.24gb:1); max cpus per spec 32; H200 gres `gpu:nvidia_h200_nvl:1` + #SBATCH --account=h200_general --qos=h200_general_qos in the script. Login-kind scripts must match hpcq/login/*.sh. courses account has a 1,800 GPU-minute cap for Tanmay (use account/qos general for rtx, 12 h). Login-node pip and HF python downloads fail with Errno 14: use uv and curl. Harvest: text formats only, 5 MB/file, 25 MB/job. Tanmay's /home is over quota: every cache (XDG, MPL, HF, MFA_ROOT_DIR, micromamba HOME) must point at scratch.

Backlog workers (built 26 Nov 18:50 UTC, Tanmay wants GPU slots held once obtained): `hpcq/jobs/worker.sbatch` (H200, 24 h) and `worker_rtx.sbatch` (rtx, 36 h, course qos) run hpcq/worker.py, which runs tasks from /scratch/tanmay.mohan.ug24/hpcq/backlog/todo side by side by gpu_gb/cpus/hours. Add tasks: JSON list in hpcq/backlog/*.json, commit, queue login job hpcq/login/backlog_publish.sh. Ship outputs: queue login job hpcq/login/backlog_collect.sh (results/<collect-id>/<task>/, backlog_state.json).

Data on hpc: WORK=/scratch/tanmay.mohan.ug24/indicsync_v2 (venv envs/indicsync2 py3.10, software/, mfa_env, mfa_models, symlinks clips/versions/preprocessed to rohan's read-only /scratch/rohan.gupta.ug24/indicsync_v2). yt-dlp + ffmpeg downloads work from the login node (yield_download.sh).

**Why:** later threads need to know how to run HPC jobs and keep GPUs busy.
**How to apply:** check `pollers/<name>.json` heartbeat; prefer adding backlog tasks over new sbatch jobs when a worker is running. Related: [[compute-policy]], [[indic-talk-project-state]]
