# Calibrated-judge re-analysis: predictions (written 28 Nov 2026, before running)

Status: exploratory. Dev data only, no test split. Reuses dose-ladder scores already collected.

Question: if each judge is turned into a calibrated probability of "in sync" using English speakers only,
is it worse calibrated (higher Brier) on non-training languages, and are its decisions less stable under
nuisance edits for those languages?

Method
- Judges: SyncNet v2, StableSyncNet, Synchformer (score max(p0, p+5)). Data: TalkVid dose build (604 clips)
  and VoxBlink2 split A dose build (578 clips).
- English speakers split 50/50 by speaker id hash into calibration and held-out. Platt scaling (logistic on
  the raw score) fit on calibration English at v_null: in-sync (1) vs swapped audio (0). Frozen.
- On held-out speakers, per language and condition: accuracy at p = 0.5, Brier, Decision Score
  50 x (1 + acc - Brier), on in-sync and swapped clips separately and pooled.
- Nuisance Symmetry Score per in-sync clip, clean (v_null) vs edit: 0 if the decision flips, else
  1 - |q_edit - q_clean| / 0.5 with q the probability of the chosen answer (AA-Symmetry formula, K = 2).
- Speaker is the unit; speaker-clustered bootstrap, B = 1000, for language minus held-out English.

Predictions
P1 At v_null, in-sync Brier for ja and ko exceeds held-out en by at least 0.05 for SyncNet and Synchformer.
P2 Symmetry gap (en minus ja/ko) at least 0.10 at fps 8 and crf 34 (TalkVid) for SyncNet; at crf 40 for
   Synchformer; replicated on VB2 in direction.
P3 StableSyncNet shows no ja Brier gap at v_null (matches D2).
Kill rule: if every core judge has |Brier gap| < 0.02 at v_null and symmetry gaps < 0.05 under all edits
with intact AUC, drop the frame; it adds nothing over D2 and the dose tables.
