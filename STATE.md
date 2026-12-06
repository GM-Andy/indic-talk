# Project state

Last refreshed: 7 Dec 2026, 04:35 IST (6 Dec 23:05 UTC). Refreshed daily by a scheduled task; see README.md.

## Goal
An Interspeech 2027 paper on lip-sync judges (the models used to filter talking-head data and score
lip-sync generators: SyncNet, StableSyncNet, Synchformer and others). Tanmay wants the strongest
possible first paper; anything that raises acceptance odds goes in, nothing is held back for a second paper.
He presents in person in Sao Paulo if accepted.

## Framing (3 Dec 2026)
The paper is problem-first, not model-first:
1. Audit: judge confidence mixes "is this in sync" with (a) how much visible articulation the clip has and
   (b) how familiar the speech is relative to the judge's training language. Fixed thresholds (e.g. the
   LSE-C >= 3 / SyncNet < 3.0 filters used to clean data) therefore drop in-sync non-English speakers.
2. Why: diagnose where it comes from (window length, encoders, objective, stream matching).
3. A reusable evaluation protocol / benchmark and a release.
4. A fair win over SOTA (Synchformer) as supporting evidence, not the headline, unless the new
   architecture turns out to be a real breakthrough.

Hard rules from Tanmay (2 Dec):
- Any "our architecture is better" claim must be matched on total data, counting the pretraining data of
  every component (VTP, MultiVSR, MMS, ...). Give baselines the same encoders, or use no more pretraining
  than theirs. Primary row: heads on Synchformer's own encoders.
- Success bar: beat Synchformer fairly on (1) pooled-language FRR on a fair benchmark and (2) language-bias
  removal; tie or beat it elsewhere, ideally on its own published benchmarks (LRS3, VoxCeleb2, ...).
- If encoders explain most of the gain, refocus on head, objective and training. Never a "pretraining helps" paper.

## Dates
- Interspeech 2027 (verified on interspeech2027.org): portal 19 Jan, paper deadline 9 Feb, update 16 Feb,
  rebuttal 13-20 Apr, notification 2 Jun. Long track 8+2 pages, appendices inside the 8.
- Internal: preregistration by 15 Dec, go/no-go on dev 20 Dec (SOTA paper vs analysis paper), results frozen 12 Jan.
- Faculty co-author / mentor: the DL professor referred Tanmay to a mentor with Interspeech papers.
  Co-author by 15 Dec is on the critical path. Mentor email draft: project files `mentor-email/abstract.md`.
- Done: viva (30 Nov), DL course talk (2 Dec, went decently).

## Key results so far (exploratory unless marked)
- SyncNet establishes the bias: Japanese 66% false rejects vs StableSyncNet 19% at the 10%-English cutoff
  (577-clip TalkVid run). Replicates for SyncNet on MultiTalk (20 languages); StableSyncNet and Synchformer
  penalties do NOT replicate there. Synchformer's TalkVid gap is ~0.1 SD.
- AV-HuBERT training-language trio: Japanese-trained minus English-trained = +1.04 SD on Japanese clips.
- ArticSync (frozen MultiVSR lip + MMS speech encoders, dot-product head, 857k trainable params), held out
  Split-B1 clean FRR 11.3% vs Synchformer, paired -17.9 pts [-25.4, -13.0]; no evidence of a language effect
  left on clean video (never say "eliminated"); loses on catching 200 ms shifts.
- Encoder-matched ladder (same multilingual encoders under every head, doc for the prof:
  https://claude.ai/artifact/8k8Q8bVW7vhSvjyE3XTbo7): ArticSync beats the Synchformer head + our objective by
  4.8 (B1) / 5.6 (six-language) FRR pts; bias gap 7.7 pts smaller on six-language. The objective is the main
  design effect. Synchformer's own recipe rejects 95-100% of true clips (cannot tell a wrong speaker from the
  right one). Our scoring rule is null (claim dropped). Encoders still matter.
- Dev observation: language gap ~+3 pts with multilingual encoders, ~0 with English-only encoders, every head.
- PhaseSync (new phase-correlation head): full PHAT fails; Hannan-Thomson version recovers but does not beat
  the dot product. Negative result recorded.
- LRS3 on Synchformer's own protocol (3,821 of 5,966 test clips, 21 offsets, nothing tuned on LRS3): released
  Synchformer AudioSet ckpt 95.1 exact / 99.95 within one step; LRS3 ckpt 58.9 / 99.7 (does not reproduce the
  published 86.6: a constant one-step late shift on these mirror copies); our dot-product heads ~99.8 exact with
  either encoder set. Protocol is near ceiling and cannot separate heads; our heads pick the best of 21 pairs while
  Synchformer classifies one. Results in `results/lrs3_synchformer_protocol/` on branch claude/project-thread-edne3d.
- Speed test (3 Dec, 575 clips, project files `ratemix/`): the slow-speech penalty of SyncNet/StableSyncNet
  splits ~50/50 between lips and audio; it is a stream-matching effect, not a lip-motion prior, and does not
  explain the Japanese gap. The older "1.32x speed-up raises every judge's score" claim is retracted.

## Open work and ETAs
| Thread | Status | Next / ETA |
|---|---|---|
| Test whether encoders or design remove bias | blocked on Tanmay (decision card, 6 Dec) | Data-matched test: features and training on Synchformer's own encoders finished 3 Dec; scoring (encs-* tasks) now queued but no GPU worker is running. Needs Tanmay's OK on the card to start an H200 worker; results ~90 min after it starts. Then update the prof doc, seed 2, degraded video, external benchmarks |
| Design a new bias-free sync judge architecture (PhaseSync) | review ready (no update since 4 Dec 02:00 IST) | LRS3 protocol done (above). Waiting on the Synchformer-encoder extraction for its SFEnc arms on dev and LRS3, then one joint held-out eval with the 2x2 thread |
| Separate video and audio speed effects | done, waiting on Tanmay | Offers an ArticSync stream-level arm |
| Ideas ledger | standing ask | Keep >= 10 lit-checked ideas in project files `ideas/LEDGER.md` |

## Decisions already made (do not re-ask)
- Framing: problem-first (3 Dec). Japanese/Korean are case studies, not the claim (27 Nov).
- Flagship model name "ArticSync" = plain dot-product model (1 Dec); cost-volume head is an ablation.
- 1 Dec approvals: 9 Feb target with 20 Dec go/no-go; VoxBlink2 Split-B2 1/3 now, 2/3 sealed; unofficial
  LRS3 HF mirror; Tanmay files the FakeAVCeleb form; ~300 H200-h budget.
- Encoder-controlled 2x2 experiment approved (2 Dec). Human rating study optional, the paper must not depend on it.
- Compute: use both H200s and faculty slices freely; this project has priority over Tanmay's other HPC work.

## Key documents
- Paper blueprint: https://claude.ai/artifact/6ZVcMS1C2diedtEefFydb1 (project files `paper-blueprint/BLUEPRINT.md`)
- SOTA judge plan: https://claude.ai/artifact/HpL8Fcu2ZePfjB5RwK9zWD
- Encoders-or-design doc for the prof: https://claude.ai/artifact/8k8Q8bVW7vhSvjyE3XTbo7
- Dec 2 deck: https://claude.ai/artifact/FjaUvNSZKHYsuCTL3sJbzG; study guide https://claude.ai/artifact/2kkR6axuU4i1Hz8hUycPkr
- REPORT.md and PREREGISTRATION.md on indic-talk `main` / ArticSync `main`.
Artifacts are private to Tanmay's claude.ai account; a project on the same account can open them.
