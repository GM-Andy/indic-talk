# Internals sweep: results so far (exploratory, 28 Nov 2026, 20:45 UTC)

Prereg: `PREREG_SWEEP.md` (S1 to S7). Gap = (English mean minus Japanese mean) / English SD, 577-clip TalkVid set, speaker-clustered bootstrap, 95% CIs. "Share" = fraction of the raw gap an edit removes. Everything here is exploratory.

## Headline so far
- AV-HuBERT: the English model's ja penalty is already in its visual front-end output, about 80% of the final gap at the encoder input.
  - Swapping in the Japanese visual front end does not show that front end is "less biased". A self stitch degraded to the same fidelity removes more of the gap (S5b, below).
  - A low-rank bottleneck only removes the gap in proportion to the sync information it destroys (S5c). Closed as a fix.
  - At a 5%-false-accept threshold the English model barely rejects clean clips in either language, so the clean-clip gap is a score shift more than a decision harm.
- Synchformer (AudioSet checkpoint): erasing one ja-minus-en direction on the visual input tokens removes 60% [22, 237] of a small clean-clip gap on held-out speakers (own units), beating controls.
  - All of it sits in the clip-static part of that direction, and the effect transfers to Korean (70%) and Chinese (33%) but not Hindi (6%). That pattern points to face appearance or recording domain, not lip motion or language.
  - The LRS3 checkpoint, which the red team finds harmful under degraded video, has no linear handle on clean clips. S8 tests erases on degraded clips (queued).
- SyncNet v2: Japanese sits along the judge's own "low articulation" axis (looks like English at 0.74x speed or 0.56x mouth motion), but no single erasable direction carries the score gap (best 14% in own units).
- Common thread so far: every clean-clip gap we can move is a score shift, not a decision harm at a 5%-false-accept threshold. Decision harm shows up under degraded video, which is what S8 targets.

## AV-HuBERT, English vs Japanese checkpoint, layer by layer (sw-int-avhprobe)
| layer | ja gap, English model | ja gap, Japanese model | CKA between models (video) |
|---|---|---|---|
| 0 (encoder input) | 1.51 | 0.73 | 0.67 |
| 4 | 1.56 | 0.44 | 0.62 |
| 8 | 1.83 | -0.12 | 0.56 |
| 12 (last, the judge) | 1.92 | -1.04 | 0.36 |
- Language is linearly decodable at every layer in both models (AUC 0.86 to 1.00). Lip speed is decodable from the video stream (R^2 0.79 at the input, 0.41 at the last layer).
- The checkpoints share no initialisation (median layer weight cosine 0.001), so the swap compares two independent trainings: training distribution (language plus domain), not language alone.

## AV-HuBERT front-end stitching (S5, sw-int-stitch, clips outside the fit set)
| condition | gap | share removed | swap AUC en / ja |
|---|---|---|---|
| English model, raw | 1.91 | | 0.998 / 0.982 |
| self stitch (control) | same as raw | 0% | same |
| Japanese visual front end into English model | 1.13 | 41% [36, 46] | 0.998 / 0.982 |
| Japanese audio front end | unchanged | about 0% | unchanged |
| random front end (floor) | | | 0.5 |
| Japanese model, raw | -1.07 | | |
| English visual front end into Japanese model | -0.50 | 53% [29, 86] | |
- The English model's rejection rate on Japanese falls from 95% to 83% with the Japanese visual front end.
- The audio front end is linear, so even a random one is stitched almost perfectly (R^2 0.9995). Audio front ends cannot carry the gap.
- Prereg reading: mixed. The visual front end carries about 41%, under the 50% threshold but above the 25% "transformer only" threshold.
### S5b matched-fidelity control (sw-int-stitch-s5b)
"Own units" means the gap divided by the edited judge's own English in-sync SD. A squeeze shrinks the spread, so the raw-unit share overstates the effect. "FRR at FA 5%" uses each edited judge's own threshold at 5% false accepts on English swaps.
| recipient | condition | en R^2 | share (raw units) | share (own units) | FRR at FA 5%, en / ja | swap AUC en / ja |
|---|---|---|---|---|---|---|
| English | raw | | | | 1.6% / 2.5% | 0.998 / 0.981 |
| English | Japanese visual front end | 0.34 | 41% [36, 46] | 13% [2, 23] | 1.6% / 2.5% | 0.998 / 0.982 |
| English | own front end, rank-8 PCA | 0.28 | 64% [59, 69] | 33% [21, 44] | 1.6% / 2.5% | 0.993 / 0.977 |
| Japanese | raw | | | | 1.6% / 4.2% | 0.984 / 0.973 |
| Japanese | English visual front end | 0.38 | 53% [29, 86] | 51% [22, 86] | 1.6% / 4.2% | 0.984 / 0.976 |
| Japanese | own front end, rank-16 PCA | 0.45 | 30% [2, 56] | 26% [-4, 55] | 3.1% / 3.4% | 0.978 / 0.975 |
Half B (held-out speakers) gives the same picture (English model, own units: donor 14%, rank-8 34%).
- English model: S5b fails. The Japanese front end removes little once the squeeze is accounted for (13%). Plain information loss removes more (33%).
- Japanese model: the donor beats the low-fidelity self stitch (51% vs 26% in own units), but fidelity is not matched (0.38 vs 0.45) and the CIs overlap. Not decisive.
- Important caveat for the whole AV-HuBERT story: at a threshold set to 5% false accepts on English swaps, the English model rejects almost no clean in-sync clips in either language (en 1.6%, ja 2.5%, excess 1.0 point [-3.2, 5.9]). The 1.9 SD gap is a score shift. It turns into Japanese false rejects only at stricter thresholds (95% of ja below the English 10th percentile). Whether that harms anyone depends on the operating point, and degraded video is where the red team sees decision-level harm.
- Exploratory lead, now weaker: a rank-8 bottleneck removes about a third of the gap in own units, with AUC drops of 0.005 (en) and 0.004 (ja). S5c (rank sweep, random-subspace and drop-top-k controls) decides whether this is anything more than compression.

### S5c rank sweep (sw-int-stitch-k): the low-rank lead is compression, closed
English AV-HuBERT, self stitch of the visual front end, own-unit share of the ja gap, FRR at FA 5% (en / ja), swap AUC (en / ja). Raw: FRR 1.6% / 2.5%, AUC 0.998 / 0.981.
| k | top-k PCs kept | random rank-k | top-k PCs removed |
|---|---|---|---|
| 4 | 51% [37, 64]; FRR 1.6 / 9.3; AUC 0.987 / 0.962 | 84%; FRR 42 / 63; AUC 0.85 / 0.78 | 10% [3, 18]; AUC 0.986 / 0.971 |
| 8 | 33% [21, 44]; FRR 1.6 / 2.5; AUC 0.993 / 0.977 | 61%; FRR 6 / 24; AUC 0.98 / 0.92 | 27%; FRR 3 / 10; AUC 0.983 / 0.938 |
| 16 | 15% [7, 24] | 36%; ja FRR 13 | 50%, sync destroyed (AUC 0.89 / 0.69) |
| 32 | 2% | 20% | sync destroyed (AUC about 0.5) |
| 64 | 1% | 7% | sync destroyed |
- The gap cut falls steadily as the bottleneck keeps more information, in every arm, and every arm that cuts the gap more also loses sync evidence and raises Japanese false rejects. Random subspaces cut more of the gap only by destroying the judge.
- Removing the top 4 PCs keeps both sync and the gap. Removing more destroys sync before it removes the gap. So the gap is not in a separable low-variance tail, and it is not in the top components either. It is spread through the same visual code that carries sync evidence.
- The Japanese checkpoint shows the same pattern.
- Verdict: closed. A low-rank visual bottleneck is not a fix. This matches SyncNet and StableSyncNet, where no single erasable direction carries the gap.

## Synchformer, validated score pmax = logit max(p0, p+0.2 s) (sw-int-synch-pmax)
The earlier mzp run is superseded (the +0.2 s zero point was an old-pipeline artefact; D2 thread).
- The gap exists on pmax:
  - LRS3 checkpoint: 0.49 SD [0.21, 0.85], Japanese rejection 24%.
  - AudioSet checkpoint: 0.37 SD [0.11, 0.68].
  - Swap AUC 0.97 to 0.99 in both.
- AudioSet checkpoint, interventions:
  - All clips: erasing the ja-minus-en mean direction at the visual input (L0) removes 92% of the gap. Margin over the best rank-matched control is 0.76 [0.36, 2.8], so it passes the S1 rule.
  - Held-out speaker half B only (gap 0.55): the same erase removes 60% [25, 228].
    - Rank-matched controls at visual L0 remove: random 0%, top English PC 2%, rate direction 17%.
    - The same direction at the audio input (L0, L1) removes 47 to 48%.
    - Japanese swap AUC stays 0.983 throughout, so the erase is not removing sync information.
  - Steering Japanese clips along the lang direction at visual L0 removes 85%. Random steering at the same norm removes -18% to 9%.
- LRS3 checkpoint: no edit removes the gap specifically.
- Caveat: "lang" is a group-mean direction (mean ja minus mean en). On visual tokens it may encode face appearance, framing or recording domain rather than lip motion. S7 splits each erase into its clip-static and within-clip dynamic part, and tests transfer to ko, zh and hi (`sw-int-synch-pmax2`).

## S7 Synchformer follow-up (sw-int-synch-pmax2, summaries recomputed locally with own-unit metrics)
AudioSet checkpoint (raw gap 0.37 [0.12, 0.67]; half B 0.55 [0.16, 1.04]):
| edit | share, own units, all clips | share, own units, half B | margin vs controls, half B | ko | zh | hi |
|---|---|---|---|---|---|---|
| erase lang, visual L0 | 92% [48, 306] | 60% [22, 237] | 0.58 [0.20, 2.17] | 70% | 33% | 6% |
| static part only | 101% [53, 329] | 63% [27, 234] | | 67% | 31% | 3% |
| dynamic part only | -12% | about 0 | | | | |
| erase lang, audio L0 | 65% [34, 215] | 47% [22, 190] | 0.45 [0.19, 1.82] | 34% | 17% | 13% |
| static part only (audio L0) | 64% | 46% | | | | |
- The visual-L0 lang erase passes S1 on held-out speakers in own units too. The swap AUC for ja is unchanged (0.982 to 0.985).
- S7(b): the whole effect is in the clip-static part. Removing only the within-clip deviations along the direction does nothing. So the direction is a per-clip constant offset in token space. That fits face appearance, framing or recording domain. It does not fit lip motion.
- S7(c): the ja-minus-en direction transfers to Korean (70%) and partly to Chinese (33%), but not to Hindi (6%). A per-clip static visual offset shared by Japanese, Korean and Chinese clips but not Hindi ones is what face appearance would produce. That is a serious confound for any "language" reading. Do not call it a language or articulation feature.
- Decision level: at 5% false accepts on English swaps, the raw judge's ja excess false rejects are 1.7 points [-1.6, 4.9], which is not significant. So this is a score shift on clean clips.
- LRS3 checkpoint: no erase removes more than 12% (own units). The judge that the red team finds harmful under degradation shows no linear handle on clean clips.

## SyncNet v2 full sweep (sw-int-syncnet)
- Raw gap 1.69 SD [1.31, 2.19]. At 5% false accepts on English swaps, false rejects are en 0.8% vs ja 4.2% (excess 3.4 points [-0.8, 8.8]).
- Geometry at the visual embedding head (fclip.2, fclip.3):
  - Along the judge's own axes, Japanese looks like English slowed to 0.74x speed, or with mouth motion scaled to 0.56x.
  - The ja-minus-en direction is almost the negative of the mouth-amplitude direction (cos -0.89 to -0.92) and almost the top PC (cos 0.90 to 0.94).
  - The random-init SyncNet decodes lip speed at no layer (R^2 at most 0.10), so the trained judge learned the speed code.
- Interventions fail S1.
  - Best edit: rank-2 articulation (rate plus amplitude) erase at fclip.3. It removes 42% in raw units but only 14% [8, 20] in own units, with margin 0.12 over controls. Half B gives the same.
  - lang, rate and amp erases each remove 8 to 10% in own units and do not beat the PC1 control.
  - Conv-layer edits do nothing.
- Reading: in SyncNet's embedding, "Japanese" and "low articulation" point the same way. But the score gap is not carried by any single linear direction we can remove. It is distributed.

## StableSyncNet full sweep (sw-int-stable)
- Raw gap 0.68 SD [0.44, 1.00]. FRR at FA 5%: en 2.5% vs ja 5.9%, excess 3.4 points [-2.8, 9.9], which is not significant. AUC 0.986 / 0.964.
- No erase beats its controls. The best real edit is lang at the first visual block, 15% [3, 30] in own units, but the PC1 control removes more (21%) and the margin is negative (-0.05 [-0.09, -0.02]). Half B agrees.
- Geometry: unlike SyncNet, the ja-minus-en direction is not aligned with the judge's articulation axes at any block except the last (speed equivalent 0.89x there).
- Verdict: fails S1. StableSyncNet's clean-clip gap has no linear handle.

## S8 / S8b: erases on degraded video, SyncNet v2 (sw-int-dose-syncnet)
Raw judge, threshold at 5% false accepts on clean English swaps. "Excess" = rise in ja false rejects minus rise in en false rejects, from clean to that version, in points. Speaker-clustered bootstrap.
| version | en FRR | ja FRR | ja excess | swap AUC en / ja |
|---|---|---|---|---|
| clean | 0.8% | 4.2% | | 0.992 / 0.974 |
| r062 (slow) | 1.7% | 13.6% | +8.5 [3.9, 16.2] | 0.991 / 0.970 |
| r050 (slow) | 5.8% | 26.3% | +17.0 [7.6, 27.4] | 0.991 / 0.964 |
| crf 34 | 0.8% | 14.4% | +10.2 [4.9, 16.5] | 0.992 / 0.966 |
| crf 40 | 5.8% | 35.6% | +26.4 [17.1, 39.0] | 0.977 / 0.913 |
| fps 8 | 1.7% | 12.7% | +7.6 [2.4, 12.8] | 0.991 / 0.970 |
| occlusion 75% | 5.0% | 35.6% | +27.2 [17.1, 38.5] | 0.984 / 0.907 |
- This replicates the red team's dose result with our own pipeline: every degradation raises Japanese false rejects far more than English ones, while swap AUC holds for slow speech, crf 34 and fps 8. The 1.4x to 4x ratio is the decision-level harm the clean-clip gap does not show.
- Interventions: no erase passes S8 at any version. The best cuts are 44% at fps 8 (amp, fclip.2, CI [-66, 100]) and 41% at crf 34 (rate, fclip.2, CI [-38, 88]). Every CI includes 0, and every margin over random and PC controls includes 0.
- S8b: no articulation erase passes on r050 (best 10% [-18, 28]). So the slow-speech penalty is not routed through a single linear articulation direction at the tapped layers.
- The primary threshold view (each judge reset to its clean-English 10th percentile) is ill-posed for SyncNet. Clean ja FRR is already 66% at that point, so most ja clips are rejected before any degradation and the excess saturates. The 5%-false-accept view is the meaningful one here; the prereg named it as the secondary view.
- Verdict: S8 fails for SyncNet. The degradation harm is real and large, but it has no linear handle inside the judge. This is consistent with the clean-clip results: the language effect is spread through the same code that carries sync evidence.

## Wav2Lip expert (sw-int-w2l)
- Raw gap 0.23. Swap AUC is weak (0.66 en, 0.61 ja), so Wav2Lip is a poor acceptance judge on this set. No edit is specific.

## Still running or queued (28 Nov)
- (SyncNet and StableSyncNet sweeps are done; see above.)
- StableSyncNet en-FT vs ja-FT weight grafting, seeds 42 and 43 (S6, `sw-int-sgraft-*`).
- S8 erases on degraded video: Synchformer done, waiting to be shipped; StableSyncNet running.
