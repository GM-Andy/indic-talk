# Fix pilot F1 to F4: results (26 Nov 2026, exploratory)

Prereg: `research/fix/PREREG_FIX.md` (commit b2469d5, before scoring). Data: 652 of 653 TalkVid
clips from Hugging Face (one clip had a face in only 55% of frames). SyncNet v2 embeddings on a
Kaggle T4 (1.8 h, 2 GPUs). Scoring on CPU: `fix/analyse.py`, then `fix/report_extra.py`. Speaker
counts: en 98, zh 52, es 29, hi 17, ja 15, ko 11. TalkVid-Bench clips with no Person ID count as
one speaker each. CIs are 95% speaker-clustered bootstrap.

## Bottom line
- The preregistered operating point reproduces the audit. With the cutoff set so 10% of English
  in-sync clips are rejected, LSE-C rejects **82.5%** of Japanese (CI 70.7 to 95.8) and 60.5% of
  Korean. The en minus ja gap is 1.72 SD.
- Cohort Z-norm (G1) passes F2 and F3: Japanese rejection falls to **54.4%** (36.6 to 80.7) and
  swap AUC rises from 0.963 to 0.974. It does **not** pass the mechanism test. With MediaPipe
  aperture speed, its lip-motion slope is 0.93 SD (0.67 to 1.17) against 1.23 (1.00 to 1.47) for
  LSE-C, so it keeps 76% of the slope. The kill criterion in `gaps.md` (slope kept >= 50%) is met:
  cohort Z-norm is a partial fix, not the fix.
- Curve normalisation (G2) halves the slope (0.55) and drops Japanese rejection to 29.8%. But it
  does this by accepting swapped audio: 0.7 to 2.7% of swapped pairs pass, against 0% for LSE-C.
- The operating point matters more than the score. At a threshold fixed by false accepts (1% of
  swapped audio passes), LSE-C rejects 3.2% of English and 15.8% of Japanese (CI 3.1 to 39.5).
  Cohort Z-norm gives 12.3% (0 to 37.5). Curve normalisation is worse there (31.6%). With
  LatentSync's own rule (LSE-C >= 3), Japanese rejection is 19.3% vs English 4.6%.
- Japanese is genuinely harder to tell apart from swapped audio: swap AUC is 0.931 vs 0.973 for
  English with LSE-C, and 0.947 vs 0.977 with cohort Z-norm. No rescaling of a fixed score can add
  evidence that the features lack, so the fix half needs better features. Trained heads on the frozen features (F4, below) raise
  Japanese swap AUC to 0.970 but leave the motion slope unchanged, so the next step is end-to-end.

## Table (threshold = 10th percentile of English in-sync clips)

| Score | ja reject | ko reject | motion slope, ROI (SD/log) | motion slope, MediaPipe | en-ja gap (SD) | swap AUC all / ja |
|---|---|---|---|---|---|---|
| LSE-C | 0.825 (0.71-0.96) | 0.605 | 0.32 (-0.11-0.71) | 1.23 (1.00-1.47) | 1.72 (1.39-2.26) | 0.963 / 0.931 |
| curve_z | 0.298 (0.17-0.55) | 0.184 | -0.10 (-0.43-0.21) | 0.55 (0.33-0.71) | 0.58 (0.27-1.08) | 0.966 / 0.923 |
| cohort_z (G1) | 0.544 (0.37-0.81) | 0.342 | 0.13 (-0.26-0.51) | 0.93 (0.67-1.17) | 1.18 (0.85-1.79) | 0.974 / 0.947 |
| cohort_curve_z | 0.316 (0.17-0.58) | 0.211 | -0.03 (-0.35-0.27) | 0.60 (0.43-0.76) | 0.50 (0.18-1.02) | 0.963 / 0.921 |
| motion-residualised | 0.754 (0.64-0.95) | 0.474 | -0.25 (-0.67-0.16) | 1.09 (0.84-1.34) | 1.62 (1.28-2.13) | 0.962 / 0.950 |

Rejection at matched false accepts (1% of swapped pairs pass), en / ja: LSE-C 0.032 / 0.158,
curve_z 0.120 / 0.316, cohort_z 0.032 / 0.123, cohort_curve_z 0.152 / 0.351, residualised
0.041 / 0.140 (`results/summary_extra.json`).

## Hypotheses
- **F1** (cohort Z-norm keeps at most half the motion slope): inconclusive on the preregistered
  ROI measure, because the LSE-C slope itself is not different from 0 (0.32, CI -0.11 to 0.71).
  It fails on MediaPipe aperture speed (76% kept). The ROI pixel-difference measure tracks lip
  motion poorly. The MediaPipe analysis was added after the first pass, so it is exploratory.
- **F2** (at least 10 points fewer Japanese rejections): holds for cohort Z-norm (-28 points).
- **F3** (swap AUC not lower by more than 0.02): holds (+0.011).
- **F4** (softmax heads have a smaller motion slope than contrastive; window matters less):
  fails. Softmax keeps the LSE-C slope at every window. Details in the F4 section below.

## Things to check before anyone cites this
- Spanish has 23.9% of clips below LSE-C 3 and only 33.8% offset accuracy. Some Spanish
  TornadoLabs clips are probably dubbed or out of sync. They are not evidence of judge bias.
- Offset accuracy (|offset| <= 1 frame) is 56% for English, 70% for Japanese. TalkVid-Bench clips
  often sit 2 to 4 frames off. Check the bench audio mux before using offsets.
- Japanese comes from 15 speakers, 6 of them from 6 TornadoLabs videos. The 577-clip HPC set
  (145 Japanese clips) is the confirmatory test. `fix/run_fix_hpc.sbatch` runs this exact analysis there.

## F4: trained heads on frozen SyncNet embeddings (G5)
Setup: `fix/train_heads.py`, then `fix/analyse_heads.py`. One temporal conv per stream
(1024 to 256, kernel = window 1, 5 or 9 embedding frames), trained 4 epochs on **575 English
ID-LoRA TalkVid clips** (575 speakers, half of `manifest_train2.csv`; the other half was still
extracting on a Kaggle CPU kernel, and the prereg named 2,766 clips). Seeds 0, 1, 2 in every arm.
CPU, about 35 min for all 18 runs. Eval is the same 652 clips; 5 same-language swaps per clip,
drawn per seed. Numbers are mean (sd) over 3 seeds; reference is frozen LSE-C from the table above.

| Arm | ja reject @10% en | slope, MediaPipe | en-ja gap (SD) | swap AUC all / ja | ja reject @1% FAR |
|---|---|---|---|---|---|
| LSE-C (frozen) | 0.825 | 1.23 (1.00-1.47) | 1.72 | 0.963 / 0.931 | 0.158 |
| contrastive, w1 | 0.737 (0.046) | 1.23 (0.01) | 1.58 | 0.963 / 0.922 | 0.152 |
| contrastive, w5 | 0.690 (0.142) | 1.08 (0.08) | 1.53 | 0.962 / 0.923 | 0.222 |
| contrastive, w9 | 0.661 (0.177) | 0.87 (0.17) | 1.55 | 0.939 / 0.872 | 0.643 |
| softmax, w1 | 0.591 (0.066) | 1.22 (0.03) | 1.42 | 0.974 / 0.970 | 0.129 |
| softmax, w5 | 0.614 (0.070) | 1.24 (0.05) | 1.37 | 0.973 / 0.970 | 0.146 |
| softmax, w9 | 0.567 (0.071) | 1.23 (0.06) | 1.31 | 0.974 / 0.971 | 0.158 |

English rejection at 1% FAR is 0.034 for every softmax arm (0.032 for LSE-C).
Paired seed-level contrasts (`results/summary_heads.json`): softmax minus contrastive changes the
MediaPipe slope by +0.17 (sd 0.20, 9 pairs); window 9 minus 1 changes it by -0.18 (sd 0.23, 6 pairs).

**F4 fails.** Softmax heads do not have a smaller lip-motion slope: it stays at 1.22 to 1.24, the
same as LSE-C, at every window. Window does not change the softmax slope either. Only the
contrastive window-9 head has a lower slope (0.87), and it gets there by losing discrimination
(swap AUC 0.939, Japanese 0.872, 64% Japanese rejection at 1% FAR). That is the same trade as
curve normalisation.

What softmax does do (exploratory, not preregistered): it raises swap AUC, most for Japanese
(0.931 to 0.970 mean over seeds; seed 0 speaker-bootstrap CI 0.907 to 0.998 for w5, against
0.792 to 0.999 for LSE-C, so the CIs overlap). The en minus ja gap shrinks from 1.72 to 1.31 to
1.42 SD, and Japanese rejection at the 10% bar falls to 57 to 61%. At matched 1% false accepts,
Japanese rejection stays at 13 to 16% against 3.4% for English. So a better objective on the same
features separates synced from swapped Japanese audio better, but its confidence still tracks lip
motion as much as LSE-C does. Low-motion speakers still score lower when in sync.

Reading: the motion dependence is not caused by the contrastive margin or the 5-frame window.
It sits in the frozen embeddings or in the task itself (less visible articulation is less
evidence). Per-clip confidence that does not track motion needs either motion-aware calibration
of the operating point or end-to-end training of the visual encoder (G6). Caveats: 575 training
clips, 4 epochs, one model family; heads see only SyncNet features; negatives are re-drawn per
seed, so arm AUCs are not paired with the reference AUC.
