# LagJudge dev results, 29 Nov 2026 (discovery, not confirmatory)

Prereg: PREREG_LAGJUDGE.md (written before any LagJudge number existed). Harness: FactorSync pairs (TalkVid 577, VoxBlink2
split A dev 574, 20 same-language swap donors, +-3/+-5 frame shifts), score conf_local, threshold = 1% of English calibration
swaps accepted, speaker bootstrap 1,000 draws, thresholds re-estimated per draw. LagJudge arms: 3 seeds, mean of seeds. All
baselines run on the same pairs. The cached-feature pipeline reproduces the eval_harness AV-HuBERT numbers exactly
(pooled 1.2% / 6.0%, avhz_en_L3 equals avh_base_en). Single dev split, no confirmatory claim. VoxBlink2 split B, wave 2 and
VividHead were not read. Train/eval overlap by speaker identity between MultiTalk and the eval sets was not checked
(source ids differ).

## What the numbers say
1. Clean clips: LagJudge full ties stock AV-HuBERT (TalkVid 1.4 vs 1.2; VB2 5.0 vs 6.0, paired diff -1.0, CI -2.8 to +1.4). TalkVid
   clean FRR is near 1% for most judges, so there is little room.
2. Degraded clips: LagJudge full beats stock AV-HuBERT with paired CIs below 0: TalkVid crf40 pooled FRR 3.8 vs 11.0 (-7.2, CI -10.3 to -3.2);
   VB2 crf34 6.1 vs 14.7 (-8.6, CI -12.9 to -4.6); VB2 fps8 -7.4; VB2 occ75 -4.6. Non-English gap under TalkVid crf40: -1.3 vs +8.9
   points; low-articulation gap under TalkVid crf40: 8.4 vs 19.5 points.
3. The lag CNN did not help. The arm without it has the lowest pooled FRR of the LagJudge arms in both datasets (TalkVid clean 0.5, VB2 clean 2.8,
   paired vs stock AV-HuBERT -0.6 and -3.1, CIs excluding 0). It was chosen after seeing results (post hoc) and needs fresh data.
4. Synchformer AudioSet still has the lowest FRR on VB2 (0.8 clean, 1.0 at crf34). On TalkVid LagJudge without the lag CNN is level with it
   (0.5 vs 0.6 clean, 0.6 vs 2.7 at crf40). LagJudge has better shift discrimination (AUC at 5 frames 0.91 vs 0.86 on TalkVid) and swap AUC (0.999 vs 0.995).
5. False accepts: English FAR on held-out English swaps is 0.0 to 0.5% on TalkVid and 1.2 to 2.7% on VB2 across LagJudge arms (full: 0.4% and 1.2%) (stock AV-HuBERT 0.8%),
   so part of the VB2 FRR gain is bought with a slightly looser operating point.
6. Components (ablation, mixed): the Japanese encoder alone (enc_en) changes nothing detectable; adding Japanese training clips lowers degraded-Japanese FRR
   (TalkVid crf40 Japanese: 4.2 en+ja vs 8.2 en-only at matched 2,000 clips); layer routing matters on TalkVid under crf40 (3.8 vs 10.1 without) and not on VB2;
   evidence normalisation has no consistent effect. The plain fine-tuned head on the last layer (English data) does not improve TalkVid and is unstable across seeds.
7. Training overfits: validation loss is lowest near step 750 of 4,000, the best-validation checkpoint is used.

**talkvid, Pooled FRR %** (95% speaker-bootstrap CI)

| judge | v_null | v_crf40 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 1.2 (0.2 to 2.4) | 11.0 (7.0 to 14.3) | 1.5 (0.4 to 2.9) | 3.5 (1.4 to 4.9) |
| AV-HuBERT en, layer 9 | 1.0 (0.2 to 2.1) | 6.8 (4.3 to 10.7) | 1.2 (0.2 to 2.4) | 2.1 (0.8 to 3.9) |
| SyncNet | 1.7 (0.6 to 3.1) | 15.9 (12.2 to 19.6) | 11.6 (8.2 to 14.8) | 5.4 (2.8 to 7.5) |
| Synchformer AudioSet | 0.6 (0.0 to 1.4) | 2.7 (1.5 to 4.7) | 1.0 (0.2 to 2.1) | 1.0 (0.2 to 2.1) |
| LagJudge full | 1.4 (0.5 to 2.4) | 3.8 (1.9 to 6.2) | 1.3 (0.5 to 2.1) | 2.8 (1.5 to 4.3) |
| LagJudge without lag CNN | 0.5 (0.0 to 1.1) | 0.6 (0.0 to 1.4) | 0.4 (0.0 to 1.0) | 0.4 (0.0 to 1.1) |

**talkvid, Japanese FRR %** (95% speaker-bootstrap CI)

| judge | v_null | v_crf40 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 2.5 (0.0 to 7.3) | 28.0 (15.5 to 37.4) | 5.1 (0.8 to 10.4) | 5.9 (1.6 to 10.7) |
| AV-HuBERT en, layer 9 | 2.5 (0.0 to 7.1) | 17.8 (8.9 to 29.0) | 2.5 (0.0 to 7.1) | 5.9 (1.6 to 11.3) |
| SyncNet | 4.2 (0.8 to 9.1) | 35.6 (25.4 to 46.1) | 35.6 (25.0 to 45.2) | 11.9 (5.1 to 18.1) |
| Synchformer AudioSet | 2.5 (0.0 to 6.3) | 8.5 (4.1 to 15.2) | 4.2 (0.8 to 9.2) | 4.2 (0.8 to 9.2) |
| LagJudge full | 2.8 (0.3 to 5.9) | 5.6 (1.9 to 10.8) | 2.5 (0.0 to 5.0) | 4.0 (1.2 to 7.2) |
| LagJudge without lag CNN | 2.0 (0.0 to 4.5) | 1.4 (0.0 to 3.9) | 1.4 (0.0 to 4.1) | 1.4 (0.0 to 4.3) |

**talkvid, Non-English minus English FRR, points (mean of ja, ko, zh)** (95% speaker-bootstrap CI)

| judge | v_null | v_crf40 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 1.7 (0.3 to 3.6) | 8.9 (0.7 to 15.7) | 2.3 (0.6 to 4.3) | 2.7 (-1.2 to 6.1) |
| AV-HuBERT en, layer 9 | 1.5 (0.3 to 3.2) | 3.3 (-3.4 to 10.6) | -0.2 (-4.4 to 2.7) | 1.2 (-3.3 to 4.6) |
| SyncNet | 2.0 (-0.3 to 3.9) | 14.3 (5.3 to 21.8) | 10.5 (2.2 to 16.8) | 3.0 (-2.5 to 7.7) |
| Synchformer AudioSet | 0.8 (0.0 to 2.1) | 2.1 (-1.9 to 6.0) | 1.4 (0.3 to 3.1) | 1.4 (0.3 to 3.1) |
| LagJudge full | 0.4 (-3.5 to 2.2) | -1.3 (-6.8 to 4.0) | -0.4 (-3.4 to 1.7) | -1.6 (-6.9 to 2.6) |
| LagJudge without lag CNN | 0.8 (0.0 to 1.7) | -0.5 (-4.1 to 1.0) | 0.6 (0.0 to 1.5) | 0.6 (0.0 to 1.6) |

**talkvid, Low minus high lip-speed tercile FRR, points** (95% speaker-bootstrap CI)

| judge | v_null | v_crf40 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 2.3 (-0.6 to 5.7) | 19.5 (10.7 to 27.0) | 3.4 (0.6 to 7.2) | 0.5 (-3.9 to 4.8) |
| AV-HuBERT en, layer 9 | 2.9 (0.5 to 6.4) | 14.3 (8.2 to 21.5) | 3.4 (0.6 to 7.1) | 3.4 (-0.7 to 7.2) |
| SyncNet | 4.6 (1.3 to 8.5) | 21.8 (13.7 to 29.9) | 10.8 (4.5 to 19.1) | 2.8 (-2.9 to 7.9) |
| Synchformer AudioSet | 0.6 (-1.2 to 3.2) | 5.7 (2.2 to 10.7) | 1.7 (-0.7 to 4.9) | 1.7 (-0.6 to 5.0) |
| LagJudge full | 1.9 (-0.3 to 4.9) | 8.4 (3.9 to 12.9) | 2.1 (-0.1 to 4.4) | 0.5 (-2.7 to 3.5) |
| LagJudge without lag CNN | 1.1 (-0.2 to 3.0) | 1.3 (-0.3 to 3.3) | 0.4 (-0.9 to 2.2) | 0.4 (-1.2 to 2.0) |

**vb2_dev, Pooled FRR %** (95% speaker-bootstrap CI)

| judge | v_null | v_crf34 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 6.0 (3.2 to 8.3) | 14.7 (10.3 to 19.0) | 10.1 (6.9 to 13.2) | 11.9 (8.3 to 15.4) |
| AV-HuBERT en, layer 9 | 5.2 (2.8 to 7.4) | 11.3 (8.1 to 14.4) | 7.8 (5.6 to 10.9) | 8.9 (6.5 to 12.5) |
| SyncNet | 10.7 (7.4 to 14.5) | 22.3 (16.8 to 26.4) | 25.0 (19.3 to 30.2) | 20.1 (14.5 to 24.4) |
| Synchformer AudioSet | 0.8 (0.0 to 1.8) | 1.0 (0.0 to 2.0) | 0.8 (0.0 to 1.8) | 1.2 (0.4 to 3.6) |
| LagJudge full | 5.0 (3.0 to 7.4) | 6.1 (3.7 to 8.3) | 5.6 (3.4 to 8.0) | 4.6 (2.7 to 6.7) |
| LagJudge without lag CNN | 2.8 (1.5 to 4.9) | 3.5 (2.0 to 5.6) | 3.5 (1.8 to 5.4) | 3.1 (1.7 to 5.2) |

**vb2_dev, Japanese FRR %** (95% speaker-bootstrap CI)

| judge | v_null | v_crf34 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 10.4 (2.9 to 15.4) | 17.4 (10.3 to 26.1) | 15.3 (8.5 to 21.8) | 19.4 (12.1 to 27.3) |
| AV-HuBERT en, layer 9 | 7.6 (2.1 to 12.6) | 15.3 (8.8 to 22.4) | 11.1 (5.6 to 17.7) | 13.9 (8.2 to 20.7) |
| SyncNet | 13.9 (6.8 to 20.6) | 25.0 (16.6 to 34.1) | 29.9 (19.9 to 40.1) | 27.8 (18.6 to 37.5) |
| Synchformer AudioSet | 0.7 (0.0 to 2.1) | 1.4 (0.0 to 3.5) | 0.7 (0.0 to 2.1) | 0.7 (0.0 to 2.9) |
| LagJudge full | 6.2 (2.3 to 10.6) | 7.2 (3.2 to 11.3) | 5.6 (1.8 to 9.3) | 4.9 (1.6 to 9.1) |
| LagJudge without lag CNN | 2.8 (0.5 to 7.5) | 3.2 (0.7 to 7.3) | 3.2 (0.2 to 6.8) | 3.0 (0.0 to 6.6) |

**vb2_dev, Non-English minus English FRR, points (mean of ja, ko, zh)** (95% speaker-bootstrap CI)

| judge | v_null | v_crf34 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 5.3 (0.8 to 8.7) | 12.4 (6.1 to 18.1) | 8.6 (3.1 to 13.4) | 7.5 (1.3 to 13.6) |
| AV-HuBERT en, layer 9 | 2.8 (-2.3 to 6.7) | 10.0 (4.6 to 15.0) | 5.8 (1.0 to 10.9) | 5.6 (0.4 to 11.4) |
| SyncNet | 7.7 (1.2 to 13.1) | 18.0 (8.9 to 24.0) | 16.4 (6.0 to 25.7) | 15.4 (7.1 to 22.1) |
| Synchformer AudioSet | 0.9 (0.0 to 2.1) | 1.2 (0.0 to 2.3) | 0.9 (0.0 to 2.1) | 1.4 (0.5 to 4.2) |
| LagJudge full | 5.3 (2.2 to 7.9) | 5.0 (1.5 to 8.1) | 3.3 (-0.6 to 6.8) | 4.3 (1.7 to 6.9) |
| LagJudge without lag CNN | 2.2 (0.3 to 4.8) | 1.9 (-1.5 to 4.7) | 0.9 (-3.2 to 4.3) | 2.0 (-1.8 to 4.7) |

**vb2_dev, Low minus high lip-speed tercile FRR, points** (95% speaker-bootstrap CI)

| judge | v_null | v_crf34 | v_occ75 | v_fps8 |
|---|---|---|---|---|
| AV-HuBERT en (stock, last layer) | 5.4 (0.1 to 11.1) | 16.1 (8.3 to 25.1) | 12.5 (6.0 to 19.2) | 3.0 (-4.8 to 10.0) |
| AV-HuBERT en, layer 9 | 6.0 (1.0 to 11.3) | 15.5 (8.0 to 21.9) | 11.9 (6.5 to 18.2) | 8.3 (2.2 to 14.2) |
| SyncNet | 16.1 (8.6 to 24.3) | 25.6 (15.5 to 34.2) | 20.8 (10.5 to 29.8) | 14.3 (6.2 to 24.2) |
| Synchformer AudioSet | 0.0 (-1.6 to 1.7) | 0.6 (-1.2 to 2.6) | 0.0 (-1.6 to 1.7) | 0.6 (-1.2 to 5.2) |
| LagJudge full | 2.6 (-1.8 to 7.8) | 3.8 (-1.6 to 8.5) | 4.4 (-0.6 to 9.4) | 1.8 (-2.7 to 6.7) |
| LagJudge without lag CNN | 1.4 (-2.4 to 5.8) | 1.0 (-2.8 to 5.7) | 2.2 (-2.4 to 6.6) | 1.0 (-2.4 to 5.1) |
