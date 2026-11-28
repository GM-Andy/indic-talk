# hpcq: run HPC jobs from cloud sessions

Cloud sessions cannot reach the Plaksha HPC (campus network or VPN only). hpcq lets them run
Slurm jobs anyway, through GitHub:

1. A cloud session pushes the code to branch `code/<id>` of the queue repo
   (`tanmayBeginsJourney/hpc-queue`) and a job spec to `jobs/<id>.json` on its `queue` branch.
2. A poller on the HPC (cron or scrontab, every 5 minutes) pulls the branch, checks the spec
   against a policy file that lives only on the HPC, and runs `sbatch`.
3. The poller pushes `status/<id>.json` and small result files to `results/<id>/`.

One-time setup on the HPC: [SETUP.md](SETUP.md). Test: `python3 hpcq/test_hpcq.py`
(fake Slurm, local git, no network).

## Queue a job (cloud session)

```bash
git clone -q --branch queue https://github.com/tanmayBeginsJourney/hpc-queue ../hpc-queue
git commit ...   # only committed code reaches the HPC
python3 hpcq/hpcq.py submit hpc_next/17_viseme_windows.sbatch --queue ../hpc-queue \
    --target hpc5 --time 01:00:00 --env N_CLIPS=3 \
    --out 'hpc_next/results/viseme_*.csv' --note "viseme smoke, PREREG_VISEME.md" -- --flag value
python3 hpcq/hpcq.py status --queue ../hpc-queue          # all jobs and poller heartbeats
python3 hpcq/hpcq.py status ID --queue ../hpc-queue       # one job, with log tail
python3 hpcq/hpcq.py cancel ID --queue ../hpc-queue
```

Results land in `../hpc-queue/results/<id>/` after a `git pull`. Expect 5 to 10 minutes between
a push and the job starting. Do not poll in a loop: check back after the job's expected runtime
(use a scheduled reminder).

## What a job may do

- `script` must be a tracked file matching `allowed_scripts` (default `hpc_next/*.sbatch`,
  `hpcq/jobs/*.sbatch`). To run something new, commit a new `.sbatch` file there.
- The job runs from the script's directory in a fresh checkout of the pinned commit, under
  `/scratch/$USER/hpcq/runs/<id>/`. The poller exports `REPO_DIR` and `HPCQ_SCRIPT_DIR` (script
  dir), `HPCQ_CODE` (repo root), `HPCQ_OUT` (a scratch dir that is always harvested),
  `HPCQ_ID`, plus `WORK=/scratch/$USER/indicsync_v2` from the HPC config. Env values may use
  `{code}`, `{out}`, `{run}`, `{user}`.
- Arguments and env values: letters, digits and `_./=:,+@%{}-` only. No shell, no spaces.
- Partition `rtx` by default. `h200` is for jobs over 44 GB or many packed small jobs (see CLAUDE.md);
  `h200` jobs wait as `held` until the owner runs `hpcq.py approve ID` on the HPC. Other partitions are rejected. `time` up to 2 days, 6 active jobs per account.
- Results: only `.csv .tsv .json .jsonl .md .txt .log .out .yaml .yml .png .svg .pdf`, at most
  5 MB per file and 25 MB per job. Everything else stays on scratch (path in `status.run_dir`).
  Log tails are pushed with tokens scrubbed. Never write videos, audio, crops or weights to
  `$HPCQ_OUT`.
- `--kind login` runs a script on the login node (for downloads, since compute nodes may lack
  internet). It is off unless the owner lists the script in `allowed_login_scripts`.

## Job states

`received` → `rejected` (see `errors`) | `held` (needs approval) | `waiting` (at max_active) →
`submitted` → `running` → `done` (`slurm_state` is COMPLETED, FAILED, TIMEOUT, OUT_OF_MEMORY,
CANCELLED or LOST) or `cancelled` (before submit). Re-running a job means a new id.

## Accounts

| target | account | notes |
|---|---|---|
| `hpc5` | Rohan Gupta's | approved for indefinite use; holds the dataset; default target |
| `hpc` | tanmay.mohan.ug24 | `/home` over quota, so `HPCQ_HOME` is on `/scratch` |

`pollers/<name>.json` on the queue branch shows when each poller last ran. A heartbeat older
than about 70 minutes means the poller is down; ask the owner to check `poll.log`.

## Workers and the backlog (holding GPUs)

The cluster is usually full, so a GPU we get is worth keeping. `hpcq/jobs/worker.sbatch` (H200,
24 h) and `hpcq/jobs/worker_rtx.sbatch` (rtx, 36 h) start `hpcq/worker.py`, which keeps the
allocation and runs tasks from `/scratch/$USER/hpcq/backlog/todo/` side by side, as long as
each task's `gpu_gb`, `cpus` and `hours` fit what is free. It exits after 90 idle minutes.

1. Add tasks to a JSON list in `hpcq/backlog/` (see `round1.json`; fields in `hpcq/worker.py`)
   and commit.
2. Queue `hpcq/login/backlog_publish.sh` as a `--kind login` job. It snapshots the commit and
   adds tasks it has not seen (`--env REQUEUE=id1,id2` reruns finished ones).
3. Queue `hpcq/login/backlog_collect.sh` (login) to ship finished task outputs; they land in
   `results/<collect-id>/<task>/` with `backlog_state.json`.
Stop a worker from taking new tasks: publish with `--env STOP=<slurm id>` (or `all`).
Free a worker's GPU now: publish with `--env DRAIN=<slurm id>[,<id>] --env PUBLISH=0`. Its running
lanes get SIGTERM and go back to todo with their own code (scripts resume), then the worker exits.

Memory bookings: on a MIG slice (`1g.24gb`, `2g.48gb`) the worker's capacity is the slice size
(22 or 44 GB usable), read from `nvidia-smi -L`. Workers started before 27 Nov 23:30 UTC read the
whole card (88 GB) and overbooked slices. A task that fails with CUDA out of memory goes back to
todo with 1.5x its `gpu_gb`, at most twice, so book what a task needs alone and let packing follow.
