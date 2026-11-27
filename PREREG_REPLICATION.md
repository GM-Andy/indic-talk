# Pre-registration: does the Japanese sync-judge penalty replicate on MultiTalk?

Date: 2026-11-26 (committed before any MultiTalk clip is scored)
Branch: `claude/project-thread-g445eh` (PR into `causal-study`)
Compute: Kaggle GPU (2 x T4), at the owner's request on 26 Nov. HPC is not used by this study.
Code: `replication/`.

## 1. Why
All headline numbers so far come from one dataset (TalkVid, 577 clips). A language effect
that exists in only one YouTube crawl could be a channel or curation artefact. MultiTalk
(Sung-Bin et al., Interspeech 2024) is an independent crawl: different queries, different
channels, its own curation (TalkNet active-speaker check, MediaPipe frontal-face check,
no SyncNet filter according to the paper, Sec. 2.1), 20 languages, 25 fps.

## 2. Effects being replicated (TalkVid, START_HERE section 2)
- SyncNet v2 rejects 66% of Japanese at the cutoff that rejects 10% of English; Hindi,
  Korean, Chinese 15 to 20%.
- StableSyncNet at the same kind of cutoff: Japanese 19%.
- English minus Japanese gap (pooled z per judge): SyncNet 1.47 SD, StableSyncNet 0.70,
  Synchformer 0.19.
- Offset recovery is the same in Japanese and English (59% vs 57%).

## 3. Sample (fixed before download)
- `replication/mt_sample.py`, seed string `multitalk-<language>-0`. Clips at least 5.4 s
  long; each scored on its first 5.2 s.
- Source videos shuffled, then round robin (one clip per video first). Candidates are
  ordered; the analysis uses the first N valid clips per language in that order.
- Tier 1 (en, ja, zh, hi): N = 150. Tier 2 (the other 16 MultiTalk languages): N = 50.
- Processing follows MultiTalk's own script: annotated box expanded by 0.02, squared,
  cropped, 512 x 512, 25 fps; audio 16 kHz mono.
- Clustering unit for every CI: the YouTube video id (a proxy for speaker).

## 4. Exclusions (all counts reported)
Failed download; S3FD face track on fewer than 60% of frames or fewer than 100 frames.
No ASD step: MultiTalk already applied TalkNet.

## 5. Judges and scores (same code as the TalkVid run)
All judges see the same S3FD 224 x 224 face-crop video (`syncnet_kaggle_bridge.py`).
- SyncNet v2 (official `joonson/syncnet_python`): LSE-C, offset in frames (vshift 15).
- StableSyncNet (LatentSync 1.5 checkpoint): median minus min cosine distance, vshift 15.
- Synchformer (LRS3 checkpoint `23-12-23T18-33-57`): probability of the zero-offset
  class. Secondary: the max of the 0 and +0.2 s classes (the +0.2 s zero-point issue), and
  the max class probability (offset-free, like LSE-C), stored in the `dist` column.
- Swapped-audio negative: each clip's video with the audio of the next clip of the same
  language from a different video (fixed derangement by rank).
- MediaPipe lip speed and voice coupling (common.py definitions), computed on CPU.

## 6. Hypotheses and decision rules
Threshold tau_j = 10th percentile of English true-pair scores for judge j (on MultiTalk).
FRR = share of a language's true pairs below tau_j. CIs: 2,000 bootstrap resamples of
video ids within language; tau is re-estimated inside every resample.

- **R1 (primary).** SyncNet FRR(ja) - max(FRR(zh), FRR(hi)) > 0, one-sided, 95% CI
  lower bound > 0. Supported if so. A Japanese FRR of 66% is not required.
- **R2.** en minus ja gap in pooled z: SyncNet > StableSyncNet > Synchformer. Supported if
  both bootstrap differences have one-sided CI lower bound > 0.
- **R3.** Timing is fine: SyncNet share of true pairs with |offset| <= 1 frame, ja minus
  en, lies within +/-10 points (TOST, 90% CI).
- **R4 (secondary).** Calibration vs discrimination: per-language AUC of true vs swapped
  pairs, per judge. Reported for all languages; prediction: ja AUC within 0.05 of en for
  StableSyncNet and Synchformer.
- **R5 (secondary).** Japanese ranks among the top 3 of 20 languages on SyncNet FRR.
- **R6 (secondary).** Within language, SyncNet z rises with log MediaPipe lip speed
  (mixed model, video random intercept, slope > 0).
- Holm correction across R1 to R3.

## 7. What each outcome means
- R1 supported: the Japanese penalty is not a TalkVid artefact. Keep the language framing.
- R1 fails (Japanese not above zh and hi): the language story is dead on independent data.
  The paper becomes "judge confidence tracks motion in every language"; R6 and the
  20-language spread become the main result.
- R2 fails with a large Synchformer gap: newer judges are also flawed, which strengthens
  the "SOTA judges" claim.

## 8. Budget and priority
Kaggle T4: at most 20 GPU-hours. A smoke test (3 clips) measures seconds per clip. If the
full set does not fit, cut in this order: swapped pairs for Tier 2; then Tier 2 N to 30;
never Tier 1 and never a judge.

## 9. Deviations
Any change after scoring starts is written here with the date and the reason.

- 26 Nov, before scoring: CPU smoke test on the syncnet_python example clip (true offset
  +3 frames) gave offset +3 for SyncNet and StableSyncNet and +0.2 s (+5 frames, the
  nearest class) for Synchformer, on both crop and full-frame inputs. Pipeline accepted.
- 26 Nov, before scoring: added a cross-check arm. The HPC already holds an older MultiTalk
  sample from `11_multitalk.sh` (en, ja, zh, hi, 127 clips each, 8 s full-frame segments;
  ja from 85 videos). It is scored with the same `rep_judges.py` (first 5.2 s) via
  `hpc_next/20_rep_judges.sbatch` and analysed with the same `rep_analyse.py`. It is
  reported separately as a cross-check and never pooled with the preregistered sample.
- 26 Nov, at scoring: clips arrive in two batches (YouTube rate-limited the download). Batch 1
  (917 clips) is scored first; batch 2 is scored later with `--skip` on batch 1's uids. The
  swap partner is the next clip by rank among the clips present when its batch is scored, so a
  few batch-1 partners differ from what the final set would give. Any different-video partner
  is a valid negative, so this does not change the test. A 21-clip smoke test (3 per language)
  ran on Kaggle at about 13 s per clip per T4 after a 3 minute load.
- 27 Nov, after scoring: added Holm-adjusted bootstrap p values for R1 to R3 to the analysis
  script (the prereg named Holm but not the p value definition). R2 uses the larger of the two
  one-sided bootstrap p values; R3 uses the TOST p value (larger of the two one-sided). Their
  floor is 1/B. The 4 Synchformer-style pseudo-judges (p01, pmax, full_pmax) are exploratory.
