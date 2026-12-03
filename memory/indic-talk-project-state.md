---
name: indic-talk-project-state
description: Where the lip-sync judge audit work lives in GM-Andy/indic-talk and what it has found (as of 26 Nov 2026)
metadata:
  type: project
  modified: 2026-11-26T14:28:32.540Z
---

The live work is on branch `causal-study` of GM-Andy/indic-talk; `START_HERE.md` there is the source of truth. The default branch and `claude/beautiful-hopper-3h0pfy` hold only stale October plans. `claude/exciting-goldberg-2yq8sn` holds a 195-clip TalkVid-Bench SyncNet pilot.

Findings: the Hindi bias turned out to be a content artefact (voice-over clips). The real disparity is Japanese: SyncNet rejects 66% of Japanese vs 19% for StableSyncNet at the 10%-English cutoff. The gap shrinks as the judge window gets longer (Synchformer 0.19 SD), so "SOTA judges flawed" is not yet supported.

The 577-clip HPC run (16 to 21 Nov) was recovered on 26 Nov 2026 from hpc5 (`/scratch/rohan.gupta.ug24/indic-talk`) into PR #5 on GM-Andy/indic-talk (head `claude/project-thread-jl5vpc`, base `causal-study`). `hpc_next/results_hpc/judges.csv` has 59,805 rows, of which 43,197 have no error (604 clips, 3 judges). START_HERE quotes 20,766 judge rows, so the headline numbers came from a filtered subset that needs rederiving.

The full map and ranked next experiments are in /mnt/project-files/audit/experiment-map.md.

**Why:** later threads otherwise re-explore three branches to find this.
**How to apply:** start from `causal-study`, and check first whether the HPC results have been committed. Related: [[interspeech-2027-goal]]

Update 26 Nov 2026: the 577-clip run is recovered in PR #5 (results_hpc/). PR #6 re-derived the headlines from it on CPU and they hold (SyncNet ja 66.1%, StableSyncNet 18.6%, AF 0.450, gaps 1.44/0.68/0.19 SD). No HPC rescoring is needed. 11 clips have failed YouTube downloads. The Synchformer gap is 0.11 SD at shift 0. Viseme test status: see [[kaggle-access]].
