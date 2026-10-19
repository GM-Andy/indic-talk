# Project rules

Hindi and Hinglish lip-sync evaluation, run as a 6-week Deep Learning course project (see HANDOFF.md for status, PLAN.md for the plan, RESEARCH.md for evidence). The longer Interspeech audit plan is paused in `archive/PLAN_interspeech_v2.md`.

- Read HANDOFF.md first; update it at the end of every working session.
- Do not write code or submit HPC jobs until the owner has approved PLAN.md (checklist in PLAN.md Section 9).
- HPC facts and rules live in `~/.claude/context/hpc.md` (copy of the admin note of 19 Oct 2026). Summary: Plaksha HPC, SLURM, 2 × RTX 6000 48 GB, 2 × H200 141 GB. RTX 6000 for tests and inference; H200 only for real training runs. Checkpoint every 30 minutes. Code lives on GitHub, the cluster pulls from GitHub, results and logs are committed back.
- Budget is zero: public, licensed data only; no paid participants or raters (volunteer raters only, with consent).
- Never ask for, store, print or commit credentials, tokens, HPC passwords or keys, or downloaded videos. Release only code, clip IDs and derived statistics.
- Mark any number that is not from a primary source as [estimate].
- Writing style for docs: plain, no em dashes.
