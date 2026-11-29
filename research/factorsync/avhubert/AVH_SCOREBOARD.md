# AV-HuBERT (English) in the FactorSync harness, 29 Nov 2026

Judge: avh_base_en (LRS3 base, unimodal passes, last encoder layer, 31-lag sweep), run through factorsync/eval_harness.py
(branch claude/project-thread-cmee52, commit 048e3af). Same dose versions, 20 swap donors and +-3/+-5 shifts as stock SyncNet,
delta_cos, FactorSync, fine-tunes and Synchformer. Mouth ROIs use landmarks from each clip's clean version. TalkVid 577 clips
(6 conditions), VoxBlink2 split A dev 574 clips (5 conditions). Dev data only, single run, no seeds.
Full per-language tables: avh_scoreboard_tables.txt; CIs: avh_arm_summary_ci.csv. The harness `frr_1fa` is the false reject
rate at 1% false accept calibrated per the harness rule; the other arms come from the committed FactorSync results.

## Pooled FRR at 1% false accept (lower is better)

| dataset / condition | AV-HuBERT en | stock SyncNet | delta_cos | FactorSync en+ja | SyncNet FT en+ja | Synchformer AS |
|---|---|---|---|---|---|---|
| TalkVid clean | 0.012 | 0.017 | 0.015 | 0.021 | 0.029 | 0.006 |
| TalkVid crf40 | 0.110 | 0.159 | 0.101 | 0.094 | 0.202 | 0.027 |
| TalkVid occ75 | 0.015 | 0.116 | 0.054 | 0.070 | 0.173 | 0.010 |
| TalkVid fps8 | 0.035 | 0.054 | 0.048 | 0.030 | 0.053 | 0.010 |
| VB2 dev clean | 0.060 | 0.107 | 0.074 | 0.140 | 0.115 | 0.008 |
| VB2 dev crf34 | 0.143 | 0.223 | 0.119 | 0.202 | 0.223 | 0.010 |
| VB2 dev occ75 | 0.101 | 0.250 | 0.135 | 0.233 | 0.285 | 0.008 |

Japanese FRR, TalkVid crf40: AV-HuBERT 0.280, stock 0.356, delta_cos 0.220, FactorSync 0.203, Synchformer AS 0.085.

## Reading

1. AV-HuBERT beats stock SyncNet on pooled FRR in every row above (VB2 clean 6.0% against 10.7%), and is the best of the
   SyncNet-family arms on mouth occlusion (TalkVid occ75 1.5% against 11.6%).
2. It does not close the language gap under compression: Japanese FRR is 28% at crf40 on TalkVid against 5% English.
3. Synchformer AS has the lowest FRR in every row in this table. Its calibration and score come from a different mechanism
   (class posterior), so the comparison of rows is real but its swap AUC (0.995) is the more comparable number.
4. Small-shift discrimination is AV-HuBERT's weak side: AUC against 5-frame shifts is 0.874 on TalkVid clean against 0.920
   for stock SyncNet and 0.922 for delta_cos.
5. The share of in-sync clips whose predicted offset is within 1 frame is 45% on TalkVid, so AV-HuBERT's lag estimate is noisy; use conf_local, not offset.

Caveats: single run with no seeds, speaker-clustered CIs are in the csv (300 bootstrap draws); the pooled column is
weighted by positives per language, not per speaker. fs-avh-analyse on the HPC will add a 200-draw run of the same analysis.
