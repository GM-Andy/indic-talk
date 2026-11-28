# Calibrated-judge re-analysis: results (28 Nov 2026, exploratory)

Prediction written first: `PREDICTION.md`. Scripts: `calib_analyse.py` (Brier, Decision Score, symmetry),
`matched_check.py` (control). Tables: `calib_brier.csv`, `calib_symmetry.csv`, `calib_matched.csv`.
Data: dose-ladder per-clip scores (hpc-queue `rt-dose-core-*`, TalkVid original build; `rt-vb2-dose-*`,
VoxBlink2 split A). Core judges only (the extra judges' dose files have no v_null rows).
Platt scaling fit on half the English speakers at v_null (in-sync vs swapped), frozen; everything below is
on held-out speakers (TalkVid en 65, ja 72, ko 44; VB2 en 33, ja/ko/zh 75). Speaker bootstrap 95% CIs.

## 1. Clean clips: Japanese in-sync clips are miscalibrated (P1 holds for ja, mostly not for ko)
In-sync Brier, language minus held-out English, v_null:
| Judge | TalkVid ja | TalkVid ko | VB2 ja | VB2 ko |
|---|---|---|---|---|
| SyncNet | +0.107 (0.031 to 0.174) | +0.006 n.s. | +0.070 (0.000 to 0.139) | +0.066 (0.003 to 0.124) |
| Synchformer | +0.070 (0.002 to 0.139) | +0.030 n.s. | +0.084 (0.038 to 0.129) | +0.040 n.s. |
| StableSyncNet | +0.044 n.s. | -0.003 n.s. | +0.068 n.s. | +0.030 n.s. |
Decision Score on in-sync clips (100 = certain and right): SyncNet TalkVid en 95.7, ja 83.7. Hindi and Chinese
show no gap on TalkVid. Swap AUC per language stays 0.96 to 0.99, so this is calibration, not ranking.
P3 (StableSyncNet no ja gap): consistent, but only "not significant", point estimates +0.04 to +0.07.

## 2. Nuisance symmetry: decisions on non-English in-sync clips are much less stable (P2 holds)
Symmetry Score (1 = decision and probability unchanged by the edit), language minus English:
| Judge, edit | TalkVid ja | TalkVid ko | VB2 ja | VB2 ko |
|---|---|---|---|---|
| SyncNet fps 8 | -0.37 (-0.46 to -0.28) | -0.12 (-0.21 to -0.04) | -0.22 (-0.30 to -0.14) | -0.29 (-0.36 to -0.21) |
| SyncNet crf 34 | -0.32 (-0.41 to -0.23) | -0.09 (-0.17 to -0.01) | -0.23 | -0.31 |
| Synchformer crf 40 | -0.27 (-0.39 to -0.15) | -0.20 (-0.33 to -0.06) | -0.30 (-0.38 to -0.21) | -0.40 (-0.50 to -0.31) |
| Forehead occlusion control | -0.04 to -0.09 Synchformer, about 0 others | | -0.03 to -0.06 | |
The forehead control is not exactly 0 for Synchformer: re-encoding alone moves near-threshold ja clips.
Read any gap against that baseline.

## 3. Control: is it only that non-English clips start nearer the threshold?
Partly. Reweighting English clips to the same clean-probability distribution (`matched_check.py`, clips
accepted when clean), extra flip rate for the language over matched English:
- SyncNet, mouth occlusion 75%: TalkVid ja +0.36 (0.20 to 0.59), ko +0.16; VB2 ja +0.17, ko +0.20. Survives.
- SyncNet crf 40: TalkVid ja +0.18, ko +0.15; VB2 ja +0.41, ko +0.47. Survives.
- SyncNet fps 8: TalkVid ja raw +0.25 falls to +0.12 (0.01 to 0.34); VB2 ja +0.12, ko +0.08. Shrinks, survives.
- SyncNet crf 34 TalkVid ja: gone after matching (-0.05, wide CI). Starting point explains it.
- Synchformer crf 40: TalkVid ja +0.17; VB2 ja +0.23, ko +0.31. Mouth occlusion TalkVid ja +0.22. Survives.
- StableSyncNet: no consistent matched gap (VB2 occlusion even reverses). It is fragile for everyone.
Matching is coarse (8 bins; few English clips near threshold get large weights), hence wide CIs.

## 4. The fixes, clean clips (`fix_compare.py`, tables `calib_fix_pj.csv`, `calib_fix_ft.csv`)
Clean clips only: the PJ and fine-tune runs have no dose variants, so symmetry cannot be scored yet.
Held-out in-sync Brier gap ja minus en, and the change against the reference on the same resampled speakers.

PJ set (TalkVid 604 clips, md5 speaker half; PJ negatives are one cohort clip, official judges one swap):
| Judge | en Brier | ja gap | vs LSE-C | ja AUC |
|---|---|---|---|---|
| SyncNet LSE-C (reference) | 0.024 | +0.096 (0.030 to 0.161) | | 0.973 |
| SyncNet embeddings, at-zero vs cohort z | 0.071 | +0.002 (-0.067 to 0.062) | -0.094 (-0.169 to -0.023) | 0.983 |
| PJ Granger head, 3 seeds | 0.012 | +0.022 (-0.009 to 0.061) | -0.073 (-0.125 to -0.023) | 0.984 |
| PJ trained en+ja | 0.003 | +0.034 (0.001 to 0.078) | -0.062 (-0.119 to -0.007) | 0.981 |
| StableSyncNet | 0.032 | +0.043 n.s. | -0.053 (-0.110 to 0.000) | 0.965 |
Korean: no gap for any judge here (LSE-C +0.010).
Reading: the Japanese miscalibration disappears as soon as the score is computed against the clip's own
cohort; the same SyncNet embeddings already do it. What PJ adds is much better calibration for everyone
(en Brier 0.012 vs 0.071 for the embedding score) at the same small gap. PJ en+ja does not shrink the
calibration gap further (its clean-score gap result in pj_results is a location shift, not calibration).

Fine-tune set (SyncNet encoder on MultiTalk, TalkVid held-out half, 3 seeds averaged per speaker):
| Model | en Brier | ja gap | vs en-only fine-tune |
|---|---|---|---|
| Pretrained SyncNet | 0.048 | +0.127 (0.014 to 0.248) | -0.026 n.s. |
| Fine-tune, English only | 0.052 | +0.153 (0.043 to 0.268) | reference |
| Fine-tune, English + Japanese | 0.057 | +0.079 (-0.014 to 0.175) | -0.074 (-0.124 to -0.032) |
Adding Japanese to the same fine-tune halves the calibration gap (matched control, same steps); English-only
fine-tuning does not. Bootstrap is over speakers, not seeds.

## Reading
1. The decision-model frame adds one thing D2 does not: it separates miscalibration (Brier up, AUC flat)
   from lost discrimination, and the symmetry score gives one number per judge, language and edit.
2. At equal clean confidence, SyncNet and Synchformer still flip non-English decisions more often under
   mouth-evidence loss. That is fragility beyond the threshold distance, consistent with the red-team
   "two mechanisms" note, and now quantified for SyncNet too.
3. Both fixes cut the clean ja calibration gap by about 0.07 Brier; for PJ most of that comes from cohort
   scoring, which the plain SyncNet embeddings already get. Next: score PJ and the fine-tune on the dose
   ladders, which needs new scoring jobs.
4. Novelty: group-wise calibration (Brier/ECE per group) and prediction consistency under perturbation are
   textbook (calibration within groups; robustness consistency; FairCal and quality-measure calibration in
   speaker verification, see lit sweep). No AV-sync judge paper reports calibration (lit sweep: PVSync has
   none). Claim only the measurement on AV-sync judges, not the metric.
Caveats: exploratory, dev data, core judges only, Platt fit on 32 to 33 English speakers per dataset,
one swap per clip.
