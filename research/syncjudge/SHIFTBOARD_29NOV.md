# Shift-aware leaderboard (dev, clean clips, 29 Nov 2026)

Source: existing harness score CSVs (no model runs, CPU only). Script `syncjudge/shiftboard.py`, job shiftboard-run-2. Dev data only (TalkVid 577 clips, VoxBlink2 split A dev 574 clips). No split B, no VividHead, no Antigravity branches or jobs.

## Method
- Each judge gets one score for the lag-0 match, so that a 5-frame shift lowers it. Synchformer: probability of the zero-offset class (not the best of classes -1, 0, +1). SyncNet family, delta_cos, AV-HuBERT, FactorSync, fine-tunes: minus the lag-0 distance. LagJudge: the lag-0 logit.
- Two thresholds per judge, each set so that 1% of English calibration-speaker pairs are accepted (a 5% version of each is also given): one on same-language cross-speaker swaps, one on 5-frame shifts (-5 and +5 pooled).
- FRR = share of in-sync clips (non-calibration speakers) below the threshold. 95% CI from a speaker bootstrap (1,000 draws, thresholds re-estimated per draw, same draws for every judge). Seed-trained judges are the mean over their seeds (fs and fsfz and snft: 5; lagj: 3).
- The old benchmark score (best lag within +-3 frames) accepts 5-frame shifts by design, so its FRRs (for example Synchformer 0.8%) are not comparable to the swap column here. Only the Synchformer row is checked against the earlier shift check: 5.2% on TalkVid and 13.9% on VB2 match its zero-class-probability figures.

## TalkVid, clean
| judge | FRR swaps, 1% FA | FRR swaps, 5% FA | FRR 5-frame shifts, 1% FA | FRR 5-frame shifts, 5% FA | 5-frame shifts accepted at swap threshold | AUC in sync vs 5-frame shift | AUC in sync vs swap |
|---|---|---|---|---|---|---|---|
| avhz_en_L2 | 2.3 (1.1 to 4.3) | 1.4 (0.4 to 2.7) | 93.0 (67.0 to 100.0) | 68.1 (29.3 to 91.0) | 74.3 (66.5 to 83.1) | 0.876 | 0.977 |
| avh_base_en | 3.7 (2.1 to 6.0) | 1.0 (0.2 to 2.2) | 97.5 (71.0 to 100.0) | 72.1 (41.0 to 96.1) | 71.5 (62.3 to 76.3) | 0.855 | 0.969 |
| avhz_en_L3 | 3.7 (2.1 to 6.0) | 1.0 (0.2 to 2.2) | 97.5 (71.0 to 100.0) | 72.1 (41.0 to 96.1) | 71.5 (62.3 to 76.3) | 0.855 | 0.969 |
| synchformer_as | 5.2 (2.6 to 7.3) | 2.7 (1.2 to 4.6) | 41.4 (29.5 to 56.7) | 28.2 (15.8 to 37.5) | 24.5 (22.0 to 30.3) | 0.941 | 0.989 |
| fsfz_enja_aug | 8.0 (5.5 to 10.8) | 4.6 (2.8 to 6.6) | 71.3 (39.9 to 79.5) | 36.3 (22.6 to 63.6) | 17.6 (15.0 to 20.3) | 0.944 | 0.984 |
| fsfz_enja_noaug | 9.4 (6.8 to 12.3) | 5.7 (3.7 to 7.9) | 71.2 (46.6 to 80.8) | 39.7 (23.4 to 64.6) | 18.4 (15.7 to 21.0) | 0.936 | 0.981 |
| lagj_no_lagnet | 10.8 (7.6 to 14.4) | 7.4 (5.0 to 10.3) | 89.9 (57.7 to 94.7) | 46.9 (20.3 to 84.3) | 17.8 (14.4 to 21.2) | 0.924 | 0.966 |
| fs_enja | 13.2 (10.2 to 16.4) | 9.4 (6.9 to 12.3) | 83.4 (47.9 to 89.9) | 44.5 (19.2 to 79.0) | 13.8 (11.9 to 15.9) | 0.929 | 0.966 |
| snft_enja | 16.6 (11.4 to 21.5) | 10.6 (7.3 to 14.1) | 83.6 (31.5 to 88.2) | 31.8 (20.6 to 82.6) | 18.3 (13.4 to 26.5) | 0.896 | 0.95 |
| stock_syncnet | 21.5 (17.3 to 27.5) | 15.3 (12.0 to 19.6) | 100.0 (31.9 to 100.0) | 34.4 (23.1 to 100.0) | 17.8 (11.4 to 22.2) | 0.864 | 0.904 |
| snft_ja | 22.2 (14.7 to 32.0) | 14.6 (10.2 to 18.6) | 87.3 (29.1 to 90.2) | 29.9 (15.5 to 86.3) | 12.9 (6.7 to 22.2) | 0.886 | 0.921 |
| delta_cos | 23.4 (19.5 to 27.9) | 16.8 (13.4 to 20.5) | 41.4 (32.2 to 89.8) | 34.4 (24.5 to 40.5) | 8.6 (6.7 to 10.8) | 0.895 | 0.918 |
| lagj_plain_head | 23.5 (6.0 to 35.8) | 5.8 (3.8 to 12.7) | 97.2 (88.5 to 98.8) | 82.7 (45.0 to 93.1) | 23.3 (16.3 to 38.3) | 0.851 | 0.968 |
| lagj_full | 26.4 (21.2 to 31.4) | 19.6 (15.8 to 24.0) | 80.5 (53.0 to 85.3) | 46.6 (23.1 to 68.6) | 8.4 (6.4 to 11.0) | 0.891 | 0.906 |
| snft_en | 26.6 (20.4 to 31.6) | 15.6 (11.0 to 21.2) | 84.5 (75.4 to 98.1) | 73.0 (35.6 to 82.1) | 29.1 (24.3 to 37.8) | 0.788 | 0.9 |
| synchformer_lrs3 | 28.2 (23.7 to 35.2) | 22.6 (18.2 to 27.2) | 91.1 (74.0 to 99.8) | 69.4 (34.7 to 88.5) | 14.6 (11.7 to 17.2) | 0.837 | 0.889 |
| fs_en | 36.2 (31.0 to 41.7) | 28.0 (23.8 to 32.8) | 95.6 (86.0 to 97.8) | 82.4 (59.4 to 93.6) | 18.9 (16.3 to 21.5) | 0.816 | 0.885 |

## VoxBlink2 split A dev, clean
| judge | FRR swaps, 1% FA | FRR swaps, 5% FA | FRR 5-frame shifts, 1% FA | FRR 5-frame shifts, 5% FA | 5-frame shifts accepted at swap threshold | AUC in sync vs 5-frame shift | AUC in sync vs swap |
|---|---|---|---|---|---|---|---|
| lagj_plain_head | 7.8 (5.5 to 10.5) | 5.5 (3.5 to 7.8) | 97.6 (65.1 to 99.4) | 61.7 (37.7 to 93.2) | 19.8 (16.7 to 23.5) | 0.92 | 0.97 |
| avhz_en_L2 | 13.1 (7.9 to 19.2) | 4.4 (2.6 to 6.7) | 99.2 (30.6 to 99.8) | 29.8 (22.4 to 79.0) | 35.0 (24.3 to 47.5) | 0.869 | 0.954 |
| synchformer_as | 13.9 (9.5 to 18.3) | 6.0 (3.9 to 8.7) | 97.8 (57.1 to 99.0) | 47.7 (24.5 to 87.3) | 21.6 (18.2 to 26.9) | 0.887 | 0.979 |
| lagj_no_lagnet | 15.6 (12.5 to 19.5) | 11.5 (8.6 to 14.6) | 94.9 (33.1 to 98.3) | 31.7 (15.8 to 91.6) | 13.6 (11.5 to 16.3) | 0.913 | 0.949 |
| avhz_en_L3 | 17.5 (11.7 to 23.2) | 7.2 (4.6 to 10.0) | 98.0 (55.2 to 99.0) | 52.7 (34.2 to 90.7) | 30.4 (22.2 to 40.1) | 0.855 | 0.94 |
| avh_base_en | 17.5 (11.7 to 23.2) | 7.2 (4.6 to 10.0) | 98.0 (55.2 to 99.0) | 52.7 (34.2 to 90.7) | 30.4 (22.2 to 40.1) | 0.855 | 0.94 |
| snft_en | 24.3 (18.9 to 30.3) | 16.1 (11.9 to 20.9) | 86.6 (31.5 to 91.6) | 30.4 (21.7 to 69.9) | 15.8 (11.7 to 21.5) | 0.874 | 0.929 |
| fs_en | 24.5 (19.4 to 30.1) | 16.7 (12.9 to 20.9) | 97.6 (30.2 to 99.8) | 33.0 (12.2 to 89.0) | 4.4 (3.4 to 6.5) | 0.925 | 0.928 |
| fsfz_enja_noaug | 27.5 (22.6 to 32.6) | 18.3 (14.6 to 22.4) | 97.6 (68.6 to 100.0) | 58.9 (42.3 to 89.5) | 17.8 (14.6 to 20.4) | 0.857 | 0.933 |
| lagj_full | 29.0 (24.6 to 34.3) | 21.4 (17.7 to 25.4) | 87.8 (33.5 to 98.2) | 35.0 (15.7 to 80.9) | 6.4 (4.5 to 8.1) | 0.904 | 0.902 |
| fs_enja | 29.2 (24.5 to 35.0) | 18.0 (14.3 to 22.2) | 93.8 (52.4 to 99.9) | 50.9 (25.6 to 82.9) | 9.8 (8.0 to 12.0) | 0.893 | 0.931 |
| fsfz_enja_aug | 30.1 (24.8 to 35.0) | 19.7 (15.6 to 23.6) | 97.6 (74.0 to 100.0) | 64.2 (47.1 to 92.7) | 18.7 (16.4 to 21.6) | 0.842 | 0.931 |
| snft_enja | 39.4 (32.0 to 48.6) | 25.9 (19.5 to 33.0) | 94.7 (44.9 to 97.8) | 44.2 (35.6 to 92.3) | 15.3 (10.1 to 21.2) | 0.809 | 0.901 |
| snft_ja | 47.2 (36.9 to 57.2) | 33.9 (26.1 to 41.8) | 98.8 (49.1 to 99.6) | 46.4 (37.3 to 90.9) | 13.6 (8.8 to 22.4) | 0.759 | 0.84 |
| delta_cos | 47.3 (42.6 to 52.8) | 39.0 (34.3 to 44.8) | 99.4 (56.4 to 100.0) | 54.5 (43.1 to 94.3) | 8.7 (6.9 to 10.8) | 0.794 | 0.827 |
| stock_syncnet | 53.9 (41.2 to 61.1) | 38.6 (31.8 to 45.1) | 99.6 (68.0 to 100.0) | 53.1 (40.0 to 90.4) | 9.3 (5.2 to 15.9) | 0.748 | 0.815 |
| synchformer_lrs3 | 57.1 (50.7 to 67.5) | 42.1 (36.5 to 48.1) | 99.4 (96.4 to 100.0) | 96.2 (90.6 to 98.4) | 26.0 (21.1 to 29.9) | 0.648 | 0.799 |

## Reading
1. At the swap operating point with a zero-lag score, the lowest FRRs on TalkVid are the AV-HuBERT variants (tuned layer 9: 2.3%, stock: 3.7%), then Synchformer AS (5.2%). On VB2 dev the lowest is LagJudge plain head (7.8%, a trained head on stock English AV-HuBERT, 3 seeds), then tuned layer-9 AV-HuBERT (13.1%), then Synchformer AS (13.9%).
2. Every judge loses more than the old tables showed once the score must reject shifts: stock AV-HuBERT goes from 1.2% to 3.7% on TalkVid and from 6.0% to 17.5% on VB2 dev, and Synchformer from 0.6% to 5.2% and from 0.8% to 13.9%. The old low FRRs partly came from scores that accept shifts.
3. At the 5-frame-shift operating point at 1% false accept, most judges reject 80 to 100% of in-sync clips, with very wide CIs (for example 31.9 to 100.0 for stock SyncNet), because the threshold is the 99th percentile of about 120 English calibration shift pairs, close to their maximum. At 5% false accept the column is more stable. The lowest FRRs there are Synchformer AS on TalkVid (28.2%, CI 15.8 to 37.5) and tuned layer-9 AV-HuBERT on VB2 dev (29.8%, CI 22.4 to 79.0); Synchformer AS on VB2 dev is 47.7%. No judge rejects fewer than about 28% of in-sync clips while accepting only 5% of 5-frame shifts. Stock and tuned AV-HuBERT on TalkVid are at 68 to 72%.
4. At the swap threshold, AV-HuBERT accepts 72 to 74% of 5-frame shifts on TalkVid and 30 to 35% on VB2 dev. Most other judges accept 4 to 30% (Synchformer 22 to 25%). Its low swap FRR on TalkVid therefore comes with weak shift rejection, which matches its 5-frame AUC (0.855 to 0.876) being lower than Synchformer's (0.941 on TalkVid).
5. The lag CNN arm (lagj_full) has the lowest shift acceptance of the learned heads (8.4% TalkVid, 6.4% VB2) but also the highest FRR among them; the plain head and the no-lag-CNN arm have the reverse pattern. The arms were not preregistered at this operating point, so none of this is a result to claim.

## Not found
ArticSync score files in the harness format were not found. `articsync_v3/` and `factorsync/articsync_p1/` hold manifests and one summary table (sota_vb2_ref.csv, arm-level numbers only), no per-pair scores. The row for ArticSync is therefore missing.

Files: shiftboard_clean.csv (this table), shiftboard_full.csv (all doses, per-language FRR, all CIs).
