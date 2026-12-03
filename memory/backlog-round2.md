---
name: backlog-round2
description: Round 2 independent experiment backlog (streams, embed, langs, objective FT, cross-dub) branch, task file, status (26 Nov 2026)
metadata:
  type: project
  modified: 2026-11-26T19:03:33.094Z
---

26 Nov 2026: round 2 backlog on GM-Andy/indic-talk branch `claude/project-thread-cuq8v7` (commit 65ff0a4, based on queue snapshot e5cf7eb). Preregs in `research/backlog/PREREG_*.md`; task list `hpcq/backlog/round2.json` (24 hpcq worker tasks, smoke tasks gate full runs via `after`).

Arms: 24_streams (27 one-stream edits + swap negative), 25_embed (+25b decomposition, 25c CPU rule grid with speaker-half hold-out), new TalkVid languages es/pt/ru/fr/ar (sample `hpc_next/results_hpc/lang_sample.csv`, login `hpcq/login/lang_download.sh`), 27_ft_objective (bce/nce/nce_x x seeds 42-44), 28_crossdub (LatentSync 1.6 2x2 face x audio language; setup `hpcq/login/crossdub_setup.sh`). pyworld via `hpcq/login/streams_setup.sh`.

Exploratory results already in (research/backlog/results/calpower): Synchformer ~0.1 SD gap is undetectable between speakers even at 400 speakers/lang; StableSyncNet ja excess needs ~200 speakers/lang; paired designs detect ~0.13 SD at 73 speakers.

Possible pipeline bug: 08_judges and rep_judges feed cv2 BGR frames to StableSyncNet (LatentSync trains on RGB); streams condition v_rgb tests it.

Schedule compressed 26 Nov (PLAN.md section 4, Doc artifact VZeSQmeoLdyPnSVhcd3XJX): P1 tables 29 Nov, Phase 2 written 6 Dec, own-judge test numbers 14 Dec, draft 21 Dec. Gates apply to claims, not compute; architecture track A1 (whitened CCA/NCC score), A2 (trained invariant judge), A3 (amplitude-normalised front end) prototyped on dev split now, validation-only selection. Smokes bk-embed/streams/obj/extra-mt failed 26 Nov; logs via backlog-collect-1.

**Why:** later threads need to find outputs and not re-plan these arms.
**How to apply:** analyse outputs with 24b/25b/26b/28b scripts on the same branch once collected. Related: [[indic-talk-project-state]], [[hpc-job-queue]]
