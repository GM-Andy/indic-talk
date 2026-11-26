# Project rules (updated 26 Nov 2026)

Read `START_HERE.md` first. It is the single source of truth for status, results, next steps and HPC facts. Files in `archive/` are outdated: never take numbers or plans from them.

- Plans are approved; running HPC jobs is expected. Follow START_HERE section 5 in order.
- Compute: Plaksha HPC only (rtx partition, gpu:1g.24gb:1 slices). Never the H200.
- Cloud sessions cannot reach the HPC directly: queue jobs with `hpcq` (see `hpcq/README.md`).
- Never commit credentials, tokens, HPC passwords, videos, audio, crops or weights.
- Never invent or round results toward the hypothesis. 95% CIs, speaker-clustered bootstrap.
- Commit and push to `causal-study` at the end of every step; update START_HERE section 3 and `results/RESULTS_LATEST.md` when results land.
- Writing style: plain English, short sentences, no em dashes.
