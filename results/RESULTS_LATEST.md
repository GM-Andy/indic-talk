# Latest results

## MultiTalk replication, batch 1 (27 Nov 2026)

Preregistered in `PREREG_REPLICATION.md`. Code in `replication/`. Full tables in
`results/replication_b1/`. Clips were downloaded from YouTube and scored on Kaggle T4 GPUs.

Scope. Batch 1 holds 917 clips. Tier 1 (en, ja, zh, hi) is complete at N = 150 each, so R1 to R3
are final for the preregistered sample. Tier 2 is incomplete (ar 50, ca 50, hr 43; the other 13
languages are missing because YouTube rate-limited the download). R4 to R6 and R5's "top 3 of
20" claim wait for batch 2. R5 below ranks among 7 languages only.

All CIs are 95% bootstrap over YouTube video ids, with the English cutoff re-estimated in each
resample.

### R1 (primary): supported, but the effect is smaller than on TalkVid
SyncNet FRR at the cutoff that rejects 10% of English:

| en | ja | zh | hi |
|---|---|---|---|
| 10% | 57% (37 to 67) | 35% (20 to 52) | 35% (19 to 55) |

FRR(ja) minus max(FRR(zh), FRR(hi)) = +22 points, one-sided lower bound +6 points.
Japanese has the highest SyncNet FRR of the 7 languages present. Japanese is 57% here against
66% on TalkVid. But zh and hi are 35% here against 15 to 20% on TalkVid, so the gap to the
other languages is much narrower. Hindi and Chinese also fail often.

### R2: SyncNet gap replicates; the other two judges do not behave as on TalkVid
en minus ja gap in pooled z (SD):

| judge | MultiTalk | TalkVid |
|---|---|---|
| SyncNet v2 | 1.07 (0.84 to 1.28) | 1.47 |
| StableSyncNet | -0.07 (-0.27 to 0.15) | 0.70 |
| Synchformer (p0) | -0.42 (-0.63 to -0.22) | 0.19 |

The prespecified ordering (SyncNet > StableSyncNet > Synchformer) holds numerically, and both
one-sided bounds are above 0. But the StableSyncNet gap is about zero here and the Synchformer
gap has the opposite sign for p0 (Japanese scores higher than English). So the TalkVid
StableSyncNet penalty (0.70 SD, 19% FRR for ja) did not replicate: ja FRR is 6% here.
Synchformer variants that use the class near zero (p01, pmax) show a small positive gap
(0.37 to 0.40 SD), so the Synchformer sign depends on how the score is defined [exploratory].

### R3: failed. Offset accuracy is not equal in Japanese and English
SyncNet share of true pairs with |offset| <= 1 frame: ja 26.0%, en 44.0%. Difference -18.0
points (90% CI -26.7 to -8.8). Equivalence within 10 points is rejected. On TalkVid the two
were equal (59% vs 57%). So on MultiTalk, Japanese confidence is lower AND offsets are less
often right. The "timing is fine, only confidence is off" reading does not hold here.

### R4 (batch 1 only): discrimination is intact
True vs swapped-audio AUC for ja is at least as high as for en for every judge except
synchformer_pmax and synchformer_full_pmax (en 0.87 and 0.89, ja 0.85 and 0.84). SyncNet AUC is
1.00 in en and ja. The predicted ja within 0.05 of en for StableSyncNet (0.85 vs 0.80) and
Synchformer (0.99 vs 0.91) holds.

### R6 (batch 1): supported
Within language, SyncNet z rises with log lip speed: slope 0.86 SD per log unit (SE 0.08,
p = 2.8e-26, n = 743 clips). Median lip speed is lower in ja (0.70), zh (0.69) and hr (0.68)
than en (0.90) and hi (0.89). Hindi has en-like lip speed (0.89) but a 35% SyncNet FRR, so lip speed alone does not explain it.

### What this means
- The Japanese SyncNet penalty is not a TalkVid artefact. It replicates in rank and size.
- The "ja is far worse than every other language" story is weaker: hi and zh are also bad.
- The StableSyncNet language penalty did not replicate. Treat it as TalkVid-specific until
  the cross-check arm and batch 2 are in.
- Offset accuracy differs between ja and en on this dataset. R3 failed as preregistered.
- Holm correction across R1 to R3 is not computed yet: the analysis script reports bootstrap bounds, not p values, for R2 and R3. R1 has P(diff <= 0) = 0.007. R3 failed regardless.

### Not yet done
Batch 2 (remaining tier 2 languages), the HPC cross-check arm (`hpc_next/20_rep_judges.sbatch`,
older 127-clip sample, reported separately), and the red-team review.
