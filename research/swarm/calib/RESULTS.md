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

## Reading
1. The decision-model frame adds one thing D2 does not: it separates miscalibration (Brier up, AUC flat)
   from lost discrimination, and the symmetry score gives one number per judge, language and edit.
2. At equal clean confidence, SyncNet and Synchformer still flip non-English decisions more often under
   mouth-evidence loss. That is fragility beyond the threshold distance, consistent with the red-team
   "two mechanisms" note, and now quantified for SyncNet too.
3. Novelty: group-wise calibration (Brier/ECE per group) and prediction consistency under perturbation are
   textbook (calibration within groups; robustness consistency; FairCal and quality-measure calibration in
   speaker verification, see lit sweep). No AV-sync judge paper reports calibration (lit sweep: PVSync has
   none). Claim only the measurement on AV-sync judges, not the metric.
Caveats: exploratory, dev data, core judges only, Platt fit on 32 to 33 English speakers per dataset,
one swap per clip.
