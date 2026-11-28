# Queue triage, 28 Nov 2026

Approved by the owner 28 Nov 14:45 UTC; cancels applied by backlog-publish-cmee2. Cancel with `python3 hpcq/hpcq.py cancel ID` or by republishing
the backlog without the task, after the owner's OK.

State source: `results/backlog-collect-kc2/out/backlog_state.json` in hpc-queue (collected about
08:50 UTC 28 Nov) plus tasks added later by backlog-publish-pj7, pj8, swint12, swint13, swint14. Updated 13:50 UTC from the internals thread (stitch-k already ran; dose smokes passed). No collect has
landed since, so tasks marked "running" may have finished.

Rule used: keep a task only if it feeds one of the five spine deliverables in `research/lit/NARRATIVE.md`
s4, or it is already running and cheap to finish. Everything exploratory and not on the spine is cancelled.

## Keep

| Task | State | GPU | Deliverable | Note |
|---|---|---|---|---|
| bk-pj-score | running | 16 GB | 5 (PJ kill gate input) | finish |
| bk-pj-lang-train | queued | 6 GB | 2 and 5 | size-matched en, ja, en+ja arms, 2,200 clips each, 3 seeds |
| bk-pj-lang-score | queued | 12 GB | 2 and 5 | scores the arms above |
| bk-pj-score-search | queued | 16 GB | 5 (kill gate) | offset search, --search_tol 15, TalkVid r100 and VB2 dev |
| sw-int-dose-{synch,syncnet,stable} + smokes | synch, syncnet running; stable smoke requeued (swint14) | 10 GB each | 1 | only internals test aimed at decision-level harm on degraded clips. synch and syncnet smokes passed on rerun; stable full run waits for its smoke |
| sw-int-stable | running | - | appendix | let it finish |
| bk-int-syncnet | running | 6 GB | appendix | let it finish |
| bk-obj-{bce,nce,ncex}-s42..44 (9) | running | 16 GB each | 5 (fix candidate: offset-contrastive StableSyncNet) | already running; cancelling wastes the compute spent. Score on dose ladders afterwards |
| worker-h200-7, worker-h200-8 | pending | H200 | 2 and 5 | needed for packed fine-tunes if the H200 rule change is approved |

## Cancel (not yet started)

| Task | GPU | Why |
|---|---|---|
| bk-pj-smooth | CPU | exploratory, not on the spine |
| sw-int-sgraft-smoke, -s42, -s43 | 10 GB each | localises the training-language effect to a tower; appendix value only. Requeue later if deliverable 2 needs it |
| bk-int-gain | 10 GB | PREREG_INTERNALS I4 motion-gain transfer; motion-gain line is closed (erasure, warps) |
| bk-int-synch-excl | CPU | Synchformer I6 to I8 re-analysis on the old 577 set; superseded by v2 design build |
| bk-crossdub-smoke, bk-crossdub | 24 GB | generator confound (see LEDGER B); side quest |
| judges6-c | 40 GB H200 pack | old round1 six-judge run; the benchmark already has 11 judges |

## Failed: do not requeue

| Tasks | Why |
|---|---|
| bk-e2e-* (10) | OOM victims of the slice-capacity bug; the end-to-end fix is superseded by the new fix prereg |
| rt-{ladder,dose,ladder2,vb2}-extra-* (16) | extra judges on ladders; the 8-judge VB2 replication already exists. Requeue only if PREREG_SELECTIVE needs a judge they cover |
| bk-design-score-*, bk-design2-score-* (12) | CSV complete; only a post-step failed |
| bk-extra-swap, bk-extra-a1, synchwin-a, viseme-b, bk-pj-smoke | superseded |

## Deferred, needs a decision

| Task | Proposal |
|---|---|
| bm-attr-{tv,d2,vb2}-{0,1} (CPU) | Failed because insightface buffalo_l is not cached on the HPC. Not needed for deliverable 3 on dev (that is per language and articulation band). Needed as covariates (face size, pose, lighting, SNR) for the confirmatory 600-speaker set. Cache the model once, run on CPU workers when the new set lands |

## Freed capacity

Cancelling the queued GPU tasks above frees about 90 GB of slice bookings plus one 40 GB H200 pack (sum of gpu_gb). Proposed use,
after approval of PREREG_SELECTIVE.md: the 12 fine-tunes of the evidence-dose factorial (8 GB each), packed on one
H200 worker, and CPU feature extraction for the selective judge.
