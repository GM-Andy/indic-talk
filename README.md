# Handoff branch

This branch holds only documents. It lets Tanmay start a new project with a new orchestrator at any time.

| File | Read it for |
|---|---|
| STATE.md | Goal, framing, key results, open work with ETAs, decisions already made, key documents |
| CONDITIONS.md | Secrets and env vars (names and locations only), HPC accounts and queue, Kaggle, Colab, repos and branches, public-repo commit rules, writing and research standards |
| PROJECT_INSTRUCTIONS.md | Text to paste into a new project's instructions |
| SETUP_CHECKLIST.md | Steps to start the new project |
| memory/ | Snapshot of the project memory (one file per subject, MEMORY.md is the index) |

A copy of these files also lives in the project files folder under `handoff/`.

## How it stays current
A scheduled task in the project thread "Maintain a project handoff branch" runs daily at 23:47 IST (18:17 UTC).
Each run re-reads project memory, the recent threads and the repos, rewrites STATE.md and CONDITIONS.md in place
(current state only, no history), refreshes `memory/`, commits to this branch and mirrors to project files.
Any thread may also edit these files when something important changes.

Prompt for a new project's refresh task:
> Refresh the handoff branch of GM-Andy/indic-talk: read project memory and its linked files, list the threads and read
> the latest messages of any active in the last 2 days, check repo branches and the hpc-queue poller heartbeat. Rewrite
> STATE.md and CONDITIONS.md in place, copy memory into memory/, commit as "handoff: refresh <date>", push, and mirror to
> project files handoff/. Never write secret values.

## Rules for this branch
- No secret values. Names and where they live only.
- Current state, not history; git keeps the history.
- Keep each file under ~150 lines.
