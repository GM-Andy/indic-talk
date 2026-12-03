---
name: course-presentation
description: DL course final presentation (2 Dec 2026) mini-cycle: branch, scripts, HPC tasks, what Tanmay wants shown (27 Nov 2026)
metadata:
  type: project
  modified: 2026-11-27T03:30:01.315Z
---

DL course final presentation is on 2 Dec 2026. It's separate from the Interspeech paper, which can relax to end of January. Tanmay wants novel, creative DL work as the centrepiece (his example: a decision model as the judge). Plain ablations are only the rigour section: "simple ablations show rigor but are textbook".

Work lives on GM-Andy/indic-talk branch `claude/project-thread-rk04d3`, which merges xksqrg (internals), cuq8v7 (round 2) and yvia3q (fix pilots). Prereg: `research/course/PREREG_COURSE.md`. Code in `course/`:
- diag.py: rigour section. BatchNorm/GroupNorm/LayerNorm swaps, layer patching, attention and head ablation in SyncNet, StableSyncNet and Synchformer.
- train_fix.py + eval_fix.py: per-clip-normalised SyncNet fine-tune, 3 seeds vs a plain fine-tune. eval_fix also dumps per-window embeddings.
- decide.py: centrepiece 1, the sequential decision judge (SPRT + PonderNet halting).
- erase.py: centrepiece 2, motion-direction erasure (LEACE).
- analyse.py: speaker-bootstrap tables.

HPC tasks are in `hpcq/backlog/course.json` (18 tasks, commit 4a73ee9+), sent to the coordinator to publish. sbatch files: hpc_next/40_course_diag, 41_course_fix, 42_course_cpu. Kaggle export option WHAT=courseemb publishes the embeddings as iztanmaymohan/indicsync-course-emb. CPU smoke of all scripts passed 27 Nov.

Gotchas:
- fix/e2e_syncnet.py Clips can index past the MFCC end (fixed in the course copy).
- Synchformer needs at least 5 s of audio.
- The local Kaggle venv needs setuptools<70 for librosa.

**Why:** later threads need to find the course outputs and not redo them.
**How to apply:** collect bk-course-* results, run course/analyse.py, then build the deck. Related: [[indic-talk-project-state]], [[hpc-job-queue]]
