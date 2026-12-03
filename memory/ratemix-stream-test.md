---
name: ratemix-stream-test
description: Lips-only vs audio-only rate test (which stream carries the slow-speech penalty): prereg, code, jobs (3 Dec 2026)
metadata:
  type: project
  modified: 2026-12-03T12:11:33.486Z
---

3 Dec 2026, thread "Separate video and audio speed effects". Tanmay approved the open "video vs audio" speed test.

Premise correction: the old claim "1.32x speed-up raises every judge's score" was retracted by the red team on 28 Nov (processing-matched ladder, research/swarm/redteam_verdict.md on hpc-queue branch code/worker-rtx48-mod2). Speeding up does nothing; slowing is penalised by 11/11 judges, language-selective at threshold (SyncNet r050 FR en +5.7, ja +24.8 pts). judges.csv r1null is double-interpolated and scores far below r100, so never use r1null as the speed null.

Design (PREREG_RATEMIX.md): every judge unit rebuilt on grid g=r with lips at rate rv and audio at ra, centres in sync; RIFE lattice 1/8 frame; rates 0.62 (primary), 0.76, 1.32; judges SyncNet v2, StableSyncNet, Synchformer LRS3+AudioSet. ArticSync is a later stream-level arm.

Code: hpc-queue branch claude/project-thread-z0mt9a (based on code/261203-113609-backlog-publish): hpc_next/50_ratemix.{py,sbatch}, 50b_ratemix_analyse.py, research/backlog/PREREG_RATEMIX.md. Smoke job ratemix-smoke-1 (rtx slice, target hpc). Outputs on scratch $WORK/backlog_results/ratemix for full runs.

Results (3 Dec, 575 clips, research/backlog/RATEMIX_RESULTS.md, /mnt/project-files/ratemix/): SyncNet v2 and StableSyncNet slow penalty splits ~50/50 lips vs audio, and a lips/audio rate mismatch costs about as much as slowing both (interaction > 0). Not a lip-motion prior. In SD units slowing narrows the ja gap (SyncNet -0.27 SD); ja FR jump on slowing is a threshold effect (ja already 64% rejected). Synchformer LRS3 barely moves; Synchformer AudioSet: slower lips -0.13 SD, slower audio +0.15 (opposing). ArticSync arm not run. Faculty account (tapas.pandit) used with Tanmay's OK; ~1.5 h per shard on 4 slices.

**Why:** later threads must not re-run the retracted speed-up story or redo the design.
**How to apply:** read results with 50b; cite the ladder, not H1, for speed claims. Related: [[indic-talk-project-state]], [[hpc-job-queue]]
