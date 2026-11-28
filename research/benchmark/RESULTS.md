# Judge filtering benchmark: first results (28 Nov 2026, exploratory)

Plan and definitions: PLAN.md. All numbers from cached per-clip scores, dev splits, speaker-clustered
bootstrap 95% CIs. FRR = share of in-sync clips rejected; FAR = share of wrong-audio clips accepted.

## 1. Who filters best (wrong-audio rejection, FRR at 1% FAR)
| Judge | TalkVid | MultiTalk | VoxBlink2 | Pooled, one threshold | Pooled AUC | Brier | ECE |
|---|---|---|---|---|---|---|---|
| AV-HuBERT base en | 2.2 (1-4) | 14.2 (10-19) | 5.2 (2-8) | 5.2 (4-7) | 0.969 | 0.028 | 0.018 |
| AV-HuBERT large VSR | 2.9 (2-5) | 16.0 (12-21) | 6.8 (4-11) | 6.7 (5-8) | 0.969 | 0.034 | 0.015 |
| AV-HuBERT base VoxCeleb | 3.6 (2-5) | 16.0 (12-22) | 7.0 (4-10) | 7.6 (6-9) | 0.970 | 0.034 | 0.018 |
| SyncNet | 3.4 (2-5) | 20.4 (15-27) | 7.7 (5-10) | 8.8 (7-10) | 0.964 | 0.040 | 0.026 |
| AV-HuBERT base ja | 3.2 (2-5) | 27.2 (19-33) | 7.8 (5-10) | 9.3 (7-12) | 0.962 | 0.040 | 0.025 |
| Synchformer (VGGSound) | 7.6 (5-14) | 21.0 (16-42) | 12.5 (9-21) | 12.1 (10-15) | 0.967 | 0.052 | 0.017 |
| Synchformer (AudioSet) | 7.7 (4-19) | 21.9 (15-58) | 20.2 (12-42) | 15.4 (11-24) | 0.968 | 0.055 | 0.026 |
| StableSyncNet | 8.4 (6-11) | 50.3 (42-66) | 24.8 (20-30) | 26.2 (24-29) | 0.914 | 0.093 | 0.052 |
| Wav2Lip expert | 90.5 | 92.8 | 94.7 | 93.6 | 0.608 | 0.238 | 0.019 |
| PJ (ours, 3 seeds) | 6.3 (5-11) | | | | 0.980 (TV) | | |
| SyncNet cohort z | 13.4 (10-16) | | | | 0.947 (TV) | | |

- English-trained AV-HuBERT is the best filter on every dataset and every metric here, ahead of SyncNet.
  StableSyncNet, the judge LatentSync uses, is the worst working judge (one in four good clips lost).
- AUC hides most of this: AUCs of 0.96 to 0.97 hide FRRs from 5% to 15%.
- MultiTalk is hard for every judge (FRR 14% to 50%). Dataset matters more than judge choice.
- Thresholds do not transfer: a 1% FAR threshold set on VoxBlink2 gives 0% to 3% FAR on the other sets but
  SyncNet then loses 19% of MultiTalk clips and StableSyncNet 57%.
- Wav2Lip expert is at chance. Probably our scoring pipeline (crop or window), not the model: not a finding.
- PJ beats SyncNet's cohort score (6.3 vs 13.4) but not SyncNet's LSE-C (3.4) at this operating point.

## 2. Offsets: confidence scores do not reject shifted audio
- Score-only filters (LSE-C style) accept 52% to 96% of clips (above 80% for most judges) with audio shifted by 10 frames (0.4 s).
  Confidence measures "is there a sync peak", not "is it at zero".
- Offset estimates are good: frame-level judges move with a 2-frame shift 96% to 99% of the time
  (relative to the same clip). Synchformer's 0.2 s grid cannot see 2 frames (52% to 64%).
- About one in three "in-sync" clips already sits 2 or more frames off. SyncNet and AV-HuBERT agree on the
  clip's own offset within 1 frame for 96% of TalkVid and VB2 clips, so this is in the source videos.
  Adding an offset check (|offset| <= 1 frame) raises FRR to 30% to 45%. Pipelines should shift-correct,
  not reject, small offsets.

## 3. Stability under nuisances (threshold fixed on clean clips; mean FRR change, points)
| Judge | TalkVid visual (8 edits) | TalkVid audio (7 edits) | VoxBlink2 visual (2 to 4) |
|---|---|---|---|
| AV-HuBERT base en | +1.7 | +0.6 | +9.9 |
| Synchformer (AudioSet) | +2.0 | +2.5 | -4.6 |
| SyncNet | +3.2 | +8.4 | +17.6 |
| Synchformer (VGGSound) | +5.7 | +16.6 | +12.1 |
| StableSyncNet | +7.6 | +12.7 | +21.2 |
| AV-HuBERT VoxCeleb / large VSR | +6.4 / +4.1 | +1.2 / +0.1 | +25.8 / +23.2 |
Worst single edit is CRF 40 compression or 8 fps for almost every judge. False accepts stay near 1%:
nuisances make judges reject good clips, not accept bad ones. Non-English clips lose more (earlier red-team).

## 4. Biases beyond language (FRR at 1% FAR, low minus high tercile, points; * CI excludes 0)
| Attribute | SyncNet | StableSyncNet | Synchformer | Synch. AudioSet | AV-HuBERT en |
|---|---|---|---|---|---|
| Lip speed (articulation) | +15.7* | +9.1* | +12.1* | +5.8* | +12.5* |
| Speech-rate proxy | +5.8* | +6.2* | +5.8* | +0.4 | +2.7 |
| Voiced share | +5.4* | +9.4* | +5.4* | +1.7 | +3.7 |
| F0 spread (monotone speech) | -1.9 | -9.5* | -2.2 | +1.2 | -4.1* |
| Female minus male (F0 proxy) | -3.0 | -11.6* | -4.9* | -0.4 | -1.0 |
- Low articulation is the one bias every judge shares: 6 to 16 points more false rejects in the lowest
  lip-speed tercile, and it survives adjustment for language, dataset and the voice measures (0.06 SD for Synchformer AudioSet to 0.21 SD for SyncNet).
- StableSyncNet rejects men more than women (11.6 points) and penalises lower F0 after adjustment. A
  plausible cause is facial hair over the lips; the queued attribute job and a check are needed before any claim.
- Slow, less voiced speech is penalised by SyncNet, StableSyncNet and Synchformer, not by AV-HuBERT or
  Synchformer AudioSet. Pose, face size, lighting, SNR and age: the bm-attr-* CPU tasks failed in 30 s on 28 Nov because insightface buffalo_l is not cached under LatentSync/checkpoints/auxiliary/models (it tried to download). Not rerun: the project moved to paper convergence.

## 5. Does fixing language bias improve overall performance? Only when the fix adds information
Paired, same clips, one threshold per dataset at 1% FAR (difference fix minus base, points, 95% CI):
| Fix | ja-en gap | English FRR | Overall FRR | AUC |
|---|---|---|---|---|
| SyncNet fine-tune en -> en+ja (3 seeds each, TalkVid) | -8.3 (-12 to -2) | -0.5 (-3 to +1) | -1.8 (-4.0 to +0.1) | +0.006 (0.002 to 0.010) |
| SyncNet LSE-C -> cohort z (TalkVid) | -11.8 (-23 to -3) | +8.1 (3 to 14) | +10.0 (7 to 13) | -0.038 |
| AV-HuBERT trained en -> trained ja (VB2) | -15.3 (-23 to -4) | +11.3 (4 to 17) | +2.7 (-0.3 to 6.4) | -0.011 |
| AV-HuBERT en -> ja (MultiTalk) | -22.2 | +22.2 | +12.9 (6 to 18) | -0.016 |
| PJ en -> en+ja (TalkVid) | +0.6 (n.s.; PJ has no ja gap to fix) | -1.1 n.s. | +0.1 n.s. | -0.002 |
- Adding Japanese to the same fine-tune narrows the gap and slightly improves the judge overall (AUC up,
  English unchanged). This is the one case that supports the owner's hypothesis. Caveat: fine-tuning on
  MultiTalk English first made SyncNet worse than the pretrained model (gap +15, overall FRR +4.9), and en+ja
  only recovers part of that.
- Re-scoring (cohort z) and swapping the training language move the gap but cost English and overall
  accuracy. That is re-allocating errors, not a better judge.
- Across existing judges the gap and accuracy trade off: on MultiTalk and VB2, judges with a smaller language
  gap have higher English FRR (Spearman -0.69 and -0.62 over 10 judges). A small gap often means a weak judge.
- Reading: complementarity is not automatic. It holds when the fix gives the model evidence it lacked
  (multilingual training). The paper should claim that, and show the re-scoring counterexample.

## Caveats
Dev splits, exploratory. Language is partly confounded with dataset (no Hindi in VB2, no Korean in MultiTalk).
MultiTalk v2 coverage differs by judge (176 vs 201 speakers). PJ and cohort scores use a different negative.
Gender is an F0 proxy. Speaker bootstrap only; judge seeds exist only for PJ and the fine-tunes.
