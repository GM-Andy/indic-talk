# Latest results

Summary of everything that landed 21 to 27 Nov: `results/UPDATE_27NOV.md`.

## MultiTalk replication (27 Nov 2026, full preregistered sample)

Preregistered in `PREREG_REPLICATION.md`. Code in `replication/`. Tables in
`results/replication/` (`summary.md`, `frr_by_language.csv`, `auc_by_language.csv`).
Clips came from YouTube and were scored on Kaggle T4 GPUs.

Sample. 1,756 clips scored in two batches with identical code. Valid clips: en, ja, zh, hi 150
each; 15 other languages 50 each; pt 42 (the download found only 42 usable clips). No clip
failed face tracking. All CIs are 95% bootstrap over YouTube video ids, with the English cutoff
re-estimated in each resample. Holm correction covers R1 to R3.

### R1 (primary): supported, smaller than on TalkVid
SyncNet FRR at the cutoff that rejects 10% of English:

| en | ja | zh | hi |
|---|---|---|---|
| 10% | 57% (36 to 66) | 35% (20 to 51) | 35% (19 to 54) |

FRR(ja) minus max(FRR(zh), FRR(hi)) = +22 points, one-sided lower bound +5.7 points, Holm
adjusted p = 0.020. On TalkVid zh and hi were 15 to 20%. So the Japanese penalty is real on a
second dataset, but Chinese and Hindi also fail often here.

### R5: Japanese is first of 20, but not alone
Japanese has the highest SyncNet FRR of all 20 languages. The next ones are Ukrainian 50%
(32 to 76), French 42% (24 to 60), Russian 36%, Hindi 35% and Chinese 35%. Their CIs overlap
with Japanese. Ukrainian has the lowest median lip speed (0.56). Many languages are at or
below 15%: en, ar, ca, cs, nl, pt, th, tr.

### R2: the SyncNet gap replicates; the other judges do not
en minus ja gap in pooled z (SD):

| judge | MultiTalk | TalkVid |
|---|---|---|
| SyncNet v2 | 1.11 (0.88 to 1.34) | 1.47 |
| StableSyncNet | -0.06 (-0.28 to 0.15) | 0.70 |
| Synchformer (p0) | -0.44 (-0.65 to -0.22) | 0.19 |

The Synchformer p0 gap is a zero-point artefact (see the red-team file); use the offset-free
scores instead. The preregistered ordering holds numerically and passes both one-sided bounds (Holm adjusted
p = 0.024). But the StableSyncNet gap is zero here and the Synchformer p0 gap has the opposite
sign. StableSyncNet rejects 6% of Japanese. Synchformer variants that use the classes near zero
(p01, pmax) show a small positive gap, 0.40 to 0.44 SD [exploratory]. So the TalkVid
StableSyncNet penalty did not replicate, and the Synchformer sign depends on the score used.

### R3: failed as preregistered, but not interpretable
SyncNet share of true pairs with |offset| <= 1 frame: ja 26.0%, en 44.0%. Difference -18.0
points, 90% CI -26.8 to -9.1. Equivalence within 10 points is rejected (TOST p = 0.93). The
red-team review (`results/replication/RED_TEAM.md`) shows offsets are centred at -2 frames
in en and ja (zh 0, hi -1), so the |offset| <= 1 cut depends on the zero point. Within 1 frame
of -2, ja is 91% and en 81%. A re-cut of 160 clips with an exact cut gave the same offsets, so
the cut is not the cause. This result does not show that Japanese timing is worse.

### R4: discrimination is intact
True vs swapped audio AUC. SyncNet is 0.98 to 1.00 in every language except hi (0.94). In
ja versus en: SyncNet 1.00 vs 1.00, StableSyncNet 0.85 vs 0.80, Synchformer 0.99 vs 0.91. The
prediction (ja within 0.05 of en for StableSyncNet and Synchformer) is not met in the strict
sense for Synchformer because ja is higher by 0.08. Ja is never lower than en by more than 0.05
for these two judges. The offset-free Synchformer pmax scores give ja 0.85 vs en 0.87.

### R6: supported
Within language, SyncNet z rises with log lip speed: slope 0.95 SD per log unit (SE 0.06,
p = 5e-53, n = 1,391). Median lip speed is lower in ja (0.70), zh (0.69), uk (0.56), pl (0.65)
and hr (0.66) than en (0.90). Hindi has en-like speed (0.89) and a 35% FRR, and Spanish has
the highest speed (0.99) and 22% FRR, so lip speed alone does not explain the language spread.

### What this means
- The Japanese SyncNet penalty is not a TalkVid artefact.
- It is not unique to Japanese. Ukrainian, French, Russian, Hindi and Chinese are also high.
- The StableSyncNet and Synchformer language effects did not replicate on this dataset.
- R3 failed as preregistered, but the zero point is off by about 2 frames, so it says nothing about timing.
- Japanese stands out in the tail (FRR), not in the mean: ja, hi and zh have similar mean z penalties.
- Lip speed is a strong within-language predictor of SyncNet confidence.

### Not yet done
HPC cross-check arm (`hpc_next/20_rep_judges.sbatch`, older 127-clip sample, reported
separately). StableSyncNet window test (queued by the plan thread on the HPC). Causal tests (matched lip speed, ablations) are not part of this
study.
