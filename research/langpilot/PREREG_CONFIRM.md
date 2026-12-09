# Preregistration: confirming that a sync judge's language penalty follows its training language

Written 8 Dec 2026, after the pilot was read (PREREG.md, REPORT in the paper repo) and before any
confirmation clip is downloaded or any confirmation judge is trained. Code: `langpilot/select_confirm.py`,
`build_arms_confirm.py`, `tfjudge.py`, `analyze_confirm.py`. Status: confirmatory. Amendments made before
any wave 2 clip is scored are dated and marked; nothing is changed after.

## What the pilot showed and left open
Pilot (one architecture, 3 seeds, dev speakers): D = gap_ja(JA) - gap_ja(EN) = 0.79 SD [0.67, 0.93].
Open: (1) does it hold on new speakers and (2) a second architecture; (3) is it "the judge favours its
own training language" or only "English confidence falls when English is absent"? In the pilot, the
Korean and Chinese gaps moved almost as much as the Japanese one (D_ko 0.63, D_zh 0.65).

## Hypotheses
- H1 (primary, per architecture): D = gap_ja(JA) - gap_ja(EN) > 0.
- H3 (own language): with a Chinese-only arm ZH, S_ja = gap_ja(JA) - gap_ja(ZH) > 0 and
  S_zh = gap_zh(ZH) - gap_zh(JA) > 0. If D > 0 but S_ja and S_zh are near 0, the effect is
  "English versus the rest", not "own language".
- Descriptive: the dose ordering EN < MIX < JA on gap_ja; offset accuracy per arm (the pilot found the
  effect in confidence only).

## Data
- Training arms: the pilot's 80 matched pairs (Japanese speaker i, English partner i) plus, for each
  pair, a Chinese partner chosen by the pilot's rule (sha1 even, not held out, >= 90% Chinese, in a
  seeded order, >= 1.3 H_i of speech). Korean was the first choice but only 64 of 80 pairs found a free
  Korean speaker (7.0 h listed), too few. Per pair, H_i = min(usable ja, en, zh hours); every arm takes
  H_i from pair i; pairs under 60 s are dropped. Arms: EN, JA, ZH, MIXa, MIXb (pilot definitions).
  All five arms are rebuilt with this three-way match, so the pilot's judges are not reused.
- Evaluation: wave 2 (vb2_wave2_sample.csv), never used by any training or tuning so far: every wave 2
  speaker of en, ja, ko, zh, both listed clips, minus clips with a shared start time. Same download,
  face check and crop pipeline as the pilot. No arm trains on Korean, so Korean is the validity language.
- Tuning and validation use the pilot's dev clips (Korean only, from here on). Wave 2 is scored once,
  with all judges, at the end.

## Judges
- sn: the pilot's SyncNet (adapted from Wav2Lip's colour SyncNet, 5 frames; see PREREG.md, correction), multi-way matching head, batch 128,
  30,000 steps, lr 1e-4 (pilot amendment 2).
- tf: a transformer judge with a 16-frame (0.64 s) window (`tfjudge.py`): per-frame CNN and 1-D mel CNN,
  4 transformer layers per stream, width 256, 7.1M parameters, the same multi-way matching loss and
  readout. Its learning rate (1e-4 or 3e-4) and step budget are chosen on a smoke run on the pilot's
  MIXa arm, seed 99, with dev validation only, and written here as amendment 1 before confirmation
  training.
- Seeds 0 to 4 in every arm and architecture: 2 x 5 x 5 = 50 runs. The last checkpoint is scored.

## Amendment 1 (8 Dec, before any confirmation judge is trained or any wave 2 clip is scored)
- Transformer judge settings, chosen on the pilot's MIXa arm (seed 99) with dev Korean plus Chinese
  validation only. lr 3e-4 without warm-up stayed at chance for 30,000 steps (loss 1.609, offset
  accuracy 0.05). lr 1e-4 with a 1,000-step linear warm-up learned: offset accuracy 0.53 at 4k steps,
  0.54 to 0.56 from 12k on. A variant that keeps the whole 3x6 frame map (`tf2`) was no better (0.52
  to 0.55), so the preregistered `tf` stays. Confirmation settings: `--arch tf --lr 1e-4 --warmup 1000`,
  30,000 steps, batch 128, multi-way head. The SyncNet judge keeps its pilot settings.
- Chinese partners. The first download round got only about 40% of the clips (most failures were
  "requested format is not available"), which would leave the Chinese arm with about 3 to 4 usable
  hours against 9. Partners are re-picked by the same rule with a larger buffer (>= 3.5 H_i of listed
  speech, utterances until 3.5 H_i; fall-back >= 0.8 H_i): 59 of the 80 partners are unchanged and 21
  are new. Still one Chinese speaker per pair. If usable Chinese hours still fall short, H_i shrinks for
  all five arms, as the three-way matching rule says. The evaluation selection is unchanged.
- As built (9 Dec, before training): 62 of 80 pairs keep H_i >= 60 s under three-way matching; every
  arm holds 5.2 h (EN 2,125 clips, JA 2,580, ZH 2,159, MIXa 2,418, MIXb 2,287). That is less than the
  pilot's 9.1 h, because usable Chinese speech per partner was the binding limit. Wave 2 clips
  downloaded: 774 en, 772 ja, 482 ko, 696 zh (before the face check).

## Amendment 2 (9 Dec, before any wave 2 clip is scored): released judges and towers
Added as further controls. Scored on wave 2 with the same
pipeline, after the main read, and analysed with the same bootstrap; reported as their own family
(Holm within it), not folded into H1 or H3.
- R1, released judges fine-tuned (does the cause reach the judges we audit?). Start from Wav2Lip's
  released SyncNet expert (`lipsync_expert.pth`; loaded into the exact network, `--arch w2l`, which has one
  more residual block than our sn judge) and fine-tune it with
  its own loss (BCE on the cosine) on the EN arm or the JA arm: 10,000 steps, lr 1e-5, batch 128, seeds 0
  to 2. Contrast D_R1 = gap_ja(JA-tuned) - gap_ja(EN-tuned); the untuned expert is also scored. The same
  design for LatentSync's StableSyncNet (released checkpoint, its own training code, 3,000 steps, batch 64)
  once its crops are rebuilt from the raw clips in its own format; it is reported as soon as it runs.
- R2, which tower carries the familiarity. Start from sn_EN_s0..2 and fine-tune on the JA arm (a) both
  towers, (b) the audio tower only, (c) the video tower only, and (d) on the EN arm, both towers (control
  for extra training): 10,000 steps, lr 3e-5, batch 128, multi-way loss. Contrasts against (d):
  gap_ja(a) - gap_ja(d), gap_ja(b) - gap_ja(d), gap_ja(c) - gap_ja(d), paired by seed.
- Reported in any case: EN, MIXb, MIXa, JA as a dose-response on gap_ja (share of Japanese hours 0, 0.5,
  0.5, 1), per architecture.

## Amendment 3 (9 Dec, after the amendment 2 controls were scored): stronger R1
The preregistered R1 fine-tune (lr 1e-5) left Wav2Lip's expert unchanged: the EN-tuned and untuned
experts have the same Japanese gap. R1 is rerun at lr 1e-4 (Wav2Lip's own training rate), all else
equal, as runs r1c_{EN,JA}_s0..2. This rerun was chosen after seeing R1, so it is exploratory.

## Validity (checked before reading any contrast)
A run is valid if its offset accuracy within 1 frame on wave 2 Korean clips is >= 0.40. If an arm of
an architecture has fewer than 4 valid seeds, that architecture is not read and is reported as failed.

## Analysis (`analyze_confirm.py`, run once on permuted labels first)
Per run: gap_L, pr_L (mean percentile rank of L clips among all the run's clips, no reference
language), FRR_L at the 10% English threshold, offset accuracy. Arm values are seed means. 95% CIs and
two-sided p-values by cluster bootstrap over wave 2 speakers (4,000 draws, the same draws for every run).
Holm correction within each family: H1 = {D_sn, D_tf}; H3 = {S_ja, S_zh} x {sn, tf}.

## Secondary analysis: visible articulation (added 8 Dec, before any wave 2 clip is scored)
Per clip, a lip-evidence score from full frames: SD of the MediaPipe inner-lip gap over eye-corner
distance (lip_sd) and mean lip velocity (lip_vel), as in the paper repo's `scout/lip_evidence.py`. A
correction (judge confidence regressed on log lip_sd and log lip_vel) is fit on English dev clips only,
per run, and applied to wave 2. Reported: D, S_ja and S_zh before and after correction, per architecture,
with the same bootstrap. Question: does the correction remove the part of the gap that all arms share
(less visible articulation) while leaving D (training language) in place? Descriptive; no decision
depends on it.

## Secondary analysis: recording quality (added 9 Dec, before any wave 2 clip is scored)
Language is entangled with channel properties. Per run, confidence is regressed on log bitrate (kbps),
log median face width (from the VoxBlink2 track) and source height, fit on English wave 2 clips only;
gaps, D, S_ja and S_zh are recomputed on the residuals, with the same bootstrap. Descriptive.

## Decision rules
- H1 holds for an architecture if D >= 0.3 SD, Holm p < 0.05, at least 4 of 5 seed pairs give D > 0,
  and |D| > 2 |D_null|. The paper's causal claim needs H1 in both architectures; with one, the claim
  is limited to that architecture.
- H3 holds for an architecture if S_ja and S_zh both have Holm p < 0.05 and are positive. Then the
  claim is "a judge favours its own training language". If not, the claim is "judges trained without
  English lose confidence on English", and the paper says that the Japanese penalty of English-trained
  judges is an English-familiarity effect.
- Any outcome is reported, with every per-run number.

## Budget
GPU: sn about 70 min per run on a 24 GB slice; tf measured in the smoke run. About 50 runs packed 4 to 6
per H200, under 100 H200-hours in all. Login node: about 5,600 evaluation and 4,500 Chinese training
utterances. Calendar: selection 8 Dec, downloads and crops 9 to 11 Dec, training 11 to 14 Dec, read by
16 Dec. Over 2x the GPU budget means stop and reassess.

## Known limits
Two small architectures trained from scratch on about 9 hours per arm; 360p sources; Whisper language
labels from VoxBlink2. Wave 2 speakers come from the same platform and pipeline as the training data.
