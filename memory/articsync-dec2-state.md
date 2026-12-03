---
name: articsync-dec2-state
description: State of the Dec 2 course submission (ArticSync = dot-product BiEncoder-1D), where results live, defensible claims and known wording traps (1 Dec 2026)
metadata:
  type: project
  modified: 2026-12-01T11:52:00.061Z
---

Antigravity (Gemini) ran the project 28 Nov to 1 Dec 2026 on Tanmay's laptop (direct ssh); Claude threads use hpcq. Submission lives on GM-Andy/indic-talk branch `submission/dec2`; code on claude/project-thread-bqjhb9 (articsync/, scripts/, hpc_next/9x).

Model: Tanmay chose (1 Dec) the dot-product arm BiEncoder-1D, named "ArticSync" (856,579 params). The cost-volume head (ArticSync-ACV-Lite, the preregistered flagship) is an ablation; the switch is stated openly as post hoc. Held out (Split-B1 clean / 6 unseen langs / mouth covered / 5-frame shifts accepted): 11.3 / 1.6 / 43.8 / 29.2. Paired vs Synchformer -17.9 [-25.4,-13.0]. Degraded video tied with Synchformer.

Wording traps (verified in code 1 Dec):
- "VTP" features = MultiVSR's own visual front end (feature_extractor.pth, 512-d); "MultiVSR" = 13-language transformer on top (768-d). One pipeline read at two depths, not two lip readers.
- Training uses low_evidence_pixel_aug on ~50% of samples (blur, 2-3 frame hold, 25% chance of 45-80% mouth patch), so degraded conditions are not unseen; only H.264 never applied.
- Bias claim: "no evidence of a language effect left on clean video", never "eliminated" (ArticSync spread 6.0 p=0.19; SyncNet 24.2 p<0.001; mouth covered ArticSync gap returns p=0.003).

Narrative: SyncNet establish -> crossover (+4.2 [+0.7,+7.6]) -> two cheap SyncNet fixes -> frozen multilingual encoders (CCA) -> ArticSync -> add-ons don't help. Encoder swap: lip encoder language irrelevant on clean video (11.3/11.7/11.4), matters mouth-covered on unseen langs (VTP-only 20.5 vs 10.8). English speech-encoder swap untested.

1 Dec 12:00 UTC: loss-term and normalisation ablations queued (hpcq backlog articsync_ablations.json, out results_encoder_swap/{losses,BiEncoder-1D-NoNorm,-L2Norm}_<ds>). Deck plan Claude Doc https://claude.ai/artifact/M93tuxjMqS3c8jskFYH3CA rewritten to course timing (15 slides). Paper figure crops + citations: /mnt/project-files/dec2-charts/paper-figures/. Study guide is a separate thread and reads REPORT on submission/dec2.

**Why:** later threads need the current model, where results live, and which claims are defensible.
**How to apply:** start from submission/dec2; check HPC via hpcq login jobs. Related: [[hpc-job-queue]], [[course-presentation]]
