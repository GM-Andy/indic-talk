---
name: multitalk-replication
description: MultiTalk replication of the sync-judge language bias (prereg, Kaggle datasets, results, PR #11), 27 Nov 2026
metadata:
  type: project
  modified: 2026-11-27T08:14:29.488Z
---

Preregistered replication on MultiTalk (20 languages, 1,756 clips) of the TalkVid language bias. Prereg `PREREG_REPLICATION.md`, code `replication/`, results `results/RESULTS_LATEST.md` and `results/replication/` on branch `claude/project-thread-g445eh` (PR #11 into `causal-study`, not merged).

Results: SyncNet Japanese penalty replicates (ja 57% FRR vs zh 35%, hi 35%; ja ranks 1 of 20 but uk 50%, fr 42% overlap). StableSyncNet (gap -0.06 SD) and Synchformer (-0.44) penalties did NOT replicate. R3 failed: SyncNet offset accuracy ja 26% vs en 44% (equal on TalkVid). SyncNet z rises with lip speed (0.95 SD per log unit).

Kaggle (iztanmaymohan): datasets syncjudge-weights, syncjudge-code, multitalk-rep-clips (clips from a cloud download with YouTube cookies), mt-rep-prev (batch 1 scores for `--skip`); kernel mt-rep-judges-full. About 13 s per clip per T4. Gotcha: Kaggle dataset copies turn the sfd_face.pth symlink into an empty file, fixed in rep_judges.py. YouTube rate-limits after ~1,150 downloads.

**Why:** the next steps (HPC cross-check arm `hpc_next/20_rep_judges.sbatch`, red-team) depend on this. **How to apply:** do not claim the StableSyncNet or Synchformer bias is language-general; treat it as TalkVid-specific until the cross-check is in. See [[indic-talk-project-state]], [[kaggle-access]].
