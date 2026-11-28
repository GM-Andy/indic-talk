# Project rules (updated 28 Nov 2026)

Read `START_HERE.md` first (status), then `research/lit/NARRATIVE.md` (argument) and `research/LEDGER.md` (withdrawn claims, closed directions, parameter changes). Files in `archive/` are outdated: never take numbers or plans from them.

- Follow START_HERE section 4 in order. New GPU work needs a prereg the owner approved.
- Compute: Plaksha HPC. Default to the smallest RTX MIG slice that fits (1g.24gb, then 2g.48gb). Use the H200 where it removes a bottleneck: jobs over 44 GB, or many small jobs packed on one GPU (multi-seed fine-tunes, dose-ladder scoring, AV-HuBERT sweeps). Every H200 job still waits for the owner's `hpcq.py approve`.
- Cloud sessions cannot reach the HPC directly: queue jobs with `hpcq` (see `hpcq/README.md`).
- Never commit credentials, tokens, HPC passwords, videos, audio, crops or weights.
- Never invent or round results toward the hypothesis. 95% CIs, speaker-clustered bootstrap.
- Work on a thread branch; changes reach `causal-study` only through a PR the owner approves. Update START_HERE when results land.
- Log every change to a preregistered metric, threshold, seed, hyperparameter, split, this file or a memory rule, and every withdrawn claim, in `research/LEDGER.md`. Never change them silently.
- Do not read VoxBlink2 split B or VividHead without the owner's explicit go.
- Writing style: plain English, short sentences, no em dashes.
