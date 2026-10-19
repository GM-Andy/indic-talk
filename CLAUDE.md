# Project rules

Is the lip-sync judge (SyncNet) fair to Hindi, plus an open Hindi and Hinglish lip-sync benchmark. Also the owner's Deep Learning course project. See HANDOFF.md for status, PLAN.md (v4, approved 19 Oct 2026) for the plan, RESEARCH.md for evidence, LITERATURE.md for papers.

- Read HANDOFF.md first; update it at the end of every working session.
- PLAN.md v4 is approved. Changes of direction (new phases, new data sources, H200 use) need the owner's approval first.
- HPC facts and rules live in `~/.claude/context/hpc.md` (copy of the admin note of 19 Oct 2026). Summary: Plaksha HPC, SLURM, 2 × RTX 6000 48 GB, 2 × H200 141 GB. RTX 6000 for tests and inference; H200 only for real training runs. Checkpoint every 30 minutes.
- HPC jobs go only through the runner: add `jobs/queue/<new-id>.sbatch` (ids run once; never reuse one), push, then read `status/` and `results/` on the `hpc-results` branch. See `hpc/README.md`. Never edit the installed runner's policy from the repo side.
- Budget is zero: public, licensed data only; no paid participants or raters (volunteer raters only, with consent).
- Never ask for, store, print or commit credentials, tokens, HPC passwords or keys, cookies, downloaded videos or transcripts. Release only code, clip IDs and derived statistics.
- Mark any number that is not from a primary source or our own measurement as [estimate].
- Tests: `python tests/test_offsets.py` and `bash tests/runner_sim.sh` must pass before pushing changes to `lipaudit/` or `hpc/`.
- Writing style for docs: plain, no em dashes.
