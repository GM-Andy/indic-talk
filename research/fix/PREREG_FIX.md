# Preregistration: salience-invariant sync confidence (fix pilot)

Committed 26 Nov 2026, before any embeddings were scored. Stage: exploratory pilot on Kaggle.
Confirmatory test of the same analysis: the 577-clip HPC set and MultiTalk (HPC thread), with a
new prereg `PREREG_FIX_B.md` if anything below changes.

## Hypotheses
- **F1 (mechanism).** On in-sync clips, SyncNet LSE-C rises with lip motion. Cohort Z-normalised
  confidence (`cohort_z`, `fix/scores.py`) has a lip-motion slope at most half that of LSE-C.
- **F2 (fix).** At a threshold that rejects 10% of English in-sync clips, cohort Z-norm rejects
  fewer Japanese in-sync clips than LSE-C, by at least 10 points.
- **F3 (no free lunch).** Swap AUC (in-sync vs swapped audio) of cohort Z-norm is not lower than
  LSE-C's by more than 0.02.
- **F4 (objective vs window, G5 in `gaps.md`).** Heads trained on frozen SyncNet embeddings with a
  softmax over offsets have a smaller lip-motion slope than heads trained with the contrastive
  distance loss at the same window; window length changes the slope less than the objective does.

## Data
`fix/manifest.csv`: 653 TalkVid clips (195 TalkVid-Bench language clips, 458 cut from 6 s
intervals of TornadoLabs-hosted TalkVid source videos), 15 languages, en 218 clips / 82 speakers,
ja 57 / 14, zh 117 / 45, es 71 / 21, ko 38 / 11, hi 37 / 17. Clips with face in < 90% of frames
are excluded and counted. Training set for F4: `fix/manifest_train.csv`, 2,766 English ID-LoRA
TalkVid clips, 575 speakers, no speaker overlap with evaluation checked by Person ID.

## Scores compared
1. LSE-C (official definition, 31 offsets). 2. `curve_z` = (median - min) / MAD of the curve.
3. `cohort_z` with K = 20 English impostor audios from other speakers, fixed seed 0, disjoint from
evaluation negatives. 4. Motion-residualised LSE-C (linear fit on English, ROI motion).
5. Per-language 10%-English thresholds (oracle baseline, uses labels).

## Measures
- Lip motion: `roi_motion` (mouth-ROI frame difference / contrast); MediaPipe aperture speed as a
  second measure where available.
- Slope: OLS of score (in SD of English in-sync scores) on log lip motion with language fixed
  effects; 95% CI by speaker-clustered bootstrap (2,000 resamples).
- Rejection at the 10%-English bar per language, CI by speaker-clustered bootstrap.
- Swap AUC: each video paired with 5 audios of the same language, different speaker.
- Offset accuracy (|pred| <= 1 frame) is reported but cannot change for scores 2 and 3.

## Decision rules
- F1 and F3 hold: cohort Z-norm is the training-free fix; send to HPC thread for confirmation.
- F1 holds, F3 fails: salience carries real evidence; move to F4 and end-to-end training.
- F1 fails: the absolute-margin mechanism is wrong; report as a negative result and move to F4.
- Holm correction over F1 to F4. Japanese n is small (14 speakers): F2 is exploratory here.

## Seeds and budget
F1 to F3 are deterministic given embeddings (cohort seed 0; seeds 1 and 2 reported as a
sensitivity check). F4: seeds 0, 1, 2 in every arm. Budget: 6 Kaggle T4-hours, 2 calendar days.
