# Cross-Lingual Lip-Sync Calibration and Representation Alignment

Automated audio-visual lip-sync detectors calibrate acceptance thresholds on clean English speech, which produces high false-rejection rates on unfamiliar languages and low-evidence video. Across four completed stages (SyncNet-v2 normalization with Addendum A1, the 24-bet CPU Frontier Lab, Phase 1 GPU `ArticSync-CCA`, and Phase 2 GPU `ArticSyncNet-v2`), per-clip dynamic normalization and cross-lingual representation alignment over MultiVSR, VTP, and MMS cut degraded non-English false-reject rates across TalkVid (`577` clips), VoxBlink2 Split-A Dev (`574` clips), and `modern/dev.csv` (`1,070` 5-language clips including unseen Hindi) while preserving `±5`-frame shift discrimination, whereas frozen dilated temporal heads over SyncNet fail Addendum A1 non-inferiority checks against parameter-free `delta_cos`. All reported metrics come from exploratory development splits with zero VoxBlink2 Split-B access.

---

## Problem and Scope

When a fixed 1% false-accept threshold is calibrated on clean English cross-speaker swaps, stock SyncNet-v2 (`stock_syncnet`) rejects 13.89% of clean Japanese clips on VoxBlink2 Split-A Dev (`eval_vb2_dev.csv`) and 25.00% to 35.59% of degraded Japanese clips under 8 fps subsampling, H.264 compression (`CRF-34`, `CRF-40`), and 75% mouth occlusion (`v_occ75`). Matched-area 75% or 50% forehead occlusion controls (`v_occfh50`, `occfh75`) remain within 1.4 percentage points (pp) of clean `v_null`, confirming that the rejections come from mouth-evidence loss rather than encoding artifacts.

This report consolidates verified results from all four completed evaluation stages:

| Stage | Script | Scope | Status |
| --- | --- | --- | --- |
| SyncNet Normalization and Addendum A1 | [`factorsync/analyse_a1.py`](../../factorsync/analyse_a1.py) | 5-seed `fsfz_enja_aug`, `fsfz_enja_noaug`, `fs_enja`, `delta_cos`, `stock_syncnet` on TalkVid (`577`) and VB2 Dev (`574`) | Complete |
| CPU Frontier Lab | [`factorsync/frontier_lab.py`](../../factorsync/frontier_lab.py) | 24 zero-train, CCA, and MLP bets fit on `941` EN clips, evaluated on `1,070` 5-language clips (`6` doses) | Complete |
| ArticSync-CCA Phase 1 | [`factorsync/articsync_p1.py`](../../factorsync/articsync_p1.py) | 7 GPU arms (3 seeds) + 2 CCAs vs cached SOTA baselines on VB2 Dev (`574`) and `modern/dev.csv` (`1,070`) | Complete |
| ArticSyncNet-v2 Phase 2 | [`factorsync/articsync_p2.py`](../../factorsync/articsync_p2.py) | 6 arms (3 seeds) on MultiTalk (`train_mt.csv`), evaluated on TalkVid (`577`), VB2 Dev (`574`), and `modern/dev.csv` | Complete |

---

## Experimental Setup and Safety Controls

### Pinned Manifests and Split-B Isolation

| Manifest | Scope and Language Breakdown | SHA-256 |
| --- | --- | --- |
| [`manifests/eval_talkvid.csv`](manifests/eval_talkvid.csv) | `577` clips (`en: 120`, `hi: 120`, `zh: 119`, `ja: 118`, `ko: 100`), 20 cross-speaker donors/clip, 4 hard shifts (`-5, -3, +3, +5` frames), 6 doses | `e7e99a1635bc7e3d20df7091ee91c6a3201c30d28354ac677eb8ab13445fe409` |
| [`manifests/eval_vb2_dev.csv`](manifests/eval_vb2_dev.csv) | `574` clips (`zh: 146`, `ja: 144`, `en: 143`, `ko: 141`), 20 donors/clip, 4 hard shifts, 5 doses | `f3c4b0fa6433394e44d7bc9aefbb32fce37c633b922f0bb911dbcb65e372cc61` |
| [`manifests/train_mt.csv`](manifests/train_mt.csv) | `4,400` MultiTalk clips (`en: 2200`, `ja: 2200`), speaker-disjoint from eval sets | `d1a30e76ae1e94ac823cb65e013b86ceb9f8a7733806c49cf7693c0fd8280d8f` |

Every evaluation script (`common.py`, `eval_harness.py`, `analyse_a1.py`, `frontier_lab.py`, `articsync_extract.py`, `articsync_p1.py`, `articsync_p2.py`) enforces `sha1(raw_speaker) % 2 == 0` on VoxBlink2 speakers before loading or scoring, guaranteeing zero Split-B overlap. In `frontier_lab.py` and `articsync_p1.py`, training uses `941` clean English clips (`modern/train.csv`) whose speakers are disjoint from `modern/dev.csv` (`1,070` clips: `243 en`, `112 hi`, `265 ja`, `173 ko`, `277 zh`) and `eval_vb2_dev.csv`.

### Scoring and Bootstrap Protocol

All SyncNet-family judges score clips using `conf_local` (maximum peak over median across lags `[-3, +3]` frames) for clean/swap calibration and `conf_loc2` (within `[-2, +2]` frames) for hard-shift AUCs (`auc_sh5`). The 1% false-accept threshold is fixed exclusively on held-out `calib=1` English `v_null` swaps and applied unchanged to all degraded doses and non-English languages so threshold miscalibration is measured directly. Confidence intervals use speaker-clustered stratified bootstrap (`B = 2000` in Addendum A1; `B = 1000` in Frontier Lab and ArticSync Phase 1) with shared speaker draws across compared arms. Each stage also includes a speaker-permuted language-label dry run (`a1_hypotheses_permuted.csv`, `top_permuted_check.csv`, `permuted_check.csv`) verifying that per-language FRR equalizes around the global mean when language labels are shuffled.

---

## Stage 1: Addendum A1 (SyncNet Normalization vs Frozen FactorSyncHead)

Source files: [`a1_hypotheses.csv`](results/addendum_a1/a1_hypotheses.csv), [`a1_arm_summary_ci.csv`](results/addendum_a1/a1_arm_summary_ci.csv), [`a1_norm_vs_stock.csv`](results/addendum_a1/a1_norm_vs_stock.csv), [`a1_per_seed.csv`](results/addendum_a1/a1_per_seed.csv).

Addendum A1 tested whether freezing the SyncNet v2 backbone inside `FactorSyncHead` (`fsfz_enja_aug`, 5 seeds, 0.65M head parameters) improves cross-lingual robustness over parameter-free clip-dynamic normalization (`delta_cos`). Under the preregistered decision rules, `fsfz_enja_aug` failed both primary and non-inferiority criteria and was rejected in favor of `delta_cos`:

| Estimand | Description | Point Estimate | 95% CI | Outcome |
| --- | --- | --- | --- | --- |
| `A1-H1` | `fsfz_enja_aug - delta_cos`, VB2 Dev `ja` FRR@1%FA (mean of `v_fps8`, `v_crf34`, `v_occ75`) | +11.53 pp | `[+5.88, +18.94]` | Kill (target `< 0`) |
| `A1-H2 (TV AUC)` | `fsfz_enja_aug - delta_cos`, TalkVid `v_null` `±5f` AUC | -0.0482 | `[-0.0575, -0.0372]` | Kill (target `>= -0.01`) |
| `A1-H2 (VB2 AUC)` | `fsfz_enja_aug - delta_cos`, VB2 Dev `v_null` `±5f` AUC | -0.0484 | `[-0.0640, -0.0324]` | Kill (target `>= -0.01`) |
| `A1-H2 (TV FRR)` | `fsfz_enja_aug - delta_cos`, TalkVid `v_null` pooled FRR | +1.11 pp | `[+0.07, +2.22]` | Kill (target `<= +1.0 pp`) |
| `A1-H2 (VB2 FRR)` | `fsfz_enja_aug - delta_cos`, VB2 Dev `v_null` pooled FRR | +6.37 pp | `[+3.74, +9.73]` | Kill (target `<= +1.0 pp`) |
| `A1-H3` | Max swap FA on degraded doses (`vb2_dev / v_occ75 / en`) | 1.75% | n/a | Pass (target `<= 2.0%`) |
| `A1-H4` | `fsfz_enja_aug - fsfz_enja_noaug`, VB2 Dev `ja` degraded FRR | -0.19 pp | `[-6.85, +5.74]` | Null |

The 3-layer dilated temporal convolutions (`dilations 1, 2, 4`, ~1.4 s context) in `FactorSyncHead` smooth away the 1-frame phase peak, costing approximately `0.048` in `±5`-frame hard-shift AUC whether the backbone is frozen (`0.787` on VB2 `v_null`, `0.873` on TalkVid `v_null`) or unfrozen (`0.834` on VB2 `v_null`, `0.875` on TalkVid `v_null`). On TalkVid `v_crf40`, unfrozen `fs_enja` lowers Japanese FRR (`20.34%` vs `22.03%` for `delta_cos` and `35.59%` for `stock_syncnet`), whereas frozen `fsfz_enja_aug` regresses to `34.24%`.

### Japanese FRR@1%FA and Mean `±5f` AUC (`a1_arm_summary_ci.csv`)

| Dataset | Arm | `v_null` FRR | `v_occfh50` FRR | `v_fps8` FRR | `v_crf34` FRR | `v_crf40` FRR | `v_occ75` FRR | `v_null` `±5f` AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VB2 Dev | `stock_syncnet` | 13.89% | 15.28% | 27.78% | 25.00% | n/a | 29.86% | 0.831 |
| VB2 Dev | `delta_cos` | 10.42% | 9.72% | 15.28% | 15.28% | n/a | 15.28% | 0.836 |
| VB2 Dev | `fs_enja` (unfrozen) | 13.75% | 14.86% | 22.78% | 25.56% | n/a | 26.25% | 0.834 |
| VB2 Dev | `fsfz_enja_aug` (frozen) | 13.61% | 14.72% | 24.72% | 26.94% | n/a | 28.75% | 0.787 |
| VB2 Dev | `fsfz_enja_noaug` (frozen) | 13.19% | 13.75% | 25.56% | 26.11% | n/a | 29.31% | 0.796 |
| TalkVid | `stock_syncnet` | 4.24% | 4.24% | 11.86% | 14.41% | 35.59% | 35.59% | 0.919 |
| TalkVid | `delta_cos` | 4.24% | 4.24% | 9.32% | 7.63% | 22.03% | 16.10% | 0.921 |
| TalkVid | `fs_enja` (unfrozen) | 6.10% | 6.27% | 7.46% | 9.66% | 20.34% | 20.17% | 0.875 |
| TalkVid | `fsfz_enja_aug` (frozen) | 7.29% | 6.78% | 11.69% | 12.71% | 34.24% | 31.86% | 0.873 |
| TalkVid | `fsfz_enja_noaug` (frozen) | 6.95% | 7.12% | 13.90% | 14.58% | 35.93% | 34.75% | 0.871 |

Replacing raw SyncNet L2 distance with parameter-free cosine on mean-centered, RMS-normalized clip trajectories (`delta_cos - stock_syncnet`, [`a1_norm_vs_stock.csv`](results/addendum_a1/a1_norm_vs_stock.csv)) reduces Japanese FRR on TalkVid under `v_crf34` (`-6.78 pp [-10.26, -1.57]`), `v_crf40` (`-13.56 pp [-21.24, -6.36]`), and `v_occ75` (`-19.49 pp [-25.40, -10.08]`), and on VB2 Dev across `v_null` (`-3.47 pp [-7.64, -0.69]`), `v_fps8` (`-12.50 pp [-21.43, -6.16]`), `v_crf34` (`-9.72 pp [-16.55, -4.69]`), and `v_occ75` (`-14.58 pp [-22.54, -6.90]`). It also improves `±5`-frame AUC under 75% mouth occlusion (`+0.016 [+0.006, +0.026]` on TalkVid; `+0.017 [+0.006, +0.028]` on VB2 Dev).

---

## Stage 2: CPU Frontier Lab (24 Zero-Train and Closed-Form CCA Bets)

Source files: [`leaderboard.csv`](results/frontier_lab/leaderboard.csv), [`top_paired_ci.csv`](results/frontier_lab/top_paired_ci.csv), [`top_permuted_check.csv`](results/frontier_lab/top_permuted_check.csv), [`hpc_next/85_frontier_lab.sbatch`](../../hpc_next/85_frontier_lab.sbatch).

To test whether modern frozen speech and lipreading encoders resolve cross-lingual calibration failure without GPU retraining, `frontier_lab.py` evaluated 24 bets on `modern/dev.csv` (`1,070` clips across `en`, `hi`, `ja`, `ko`, `zh`; 6 doses). Closed-form regularized CCAs fit whitened cross-covariance SVD strictly on the `941` clean English training clips in `modern/train.csv` in under 30 seconds on CPU.

![All 24 CPU bets leaderboard and Japanese dose curves](figures/fig5_frontier_bets.png)

### Results Summary

Fit strictly on `941` clean English clips, closed-form MultiVSR + MMS CCA (`cca_mvsr_mms`) reduces clean Japanese FRR@1%FA from `19.62%` (`stock_syncnet`) and `15.47%` (`delta_cos_sn`) to `8.30%` (`-7.170 [-10.902, -3.501]` pp vs `delta_cos_sn`). Mean degraded Japanese FRR across `fps8`, `crf40`, and `occ75` drops from `38.24%` (`stock_syncnet`) and `28.68%` (`delta_cos_sn`) to `11.32%` (`-17.358 [-22.223, -12.561]` pp vs `delta_cos_sn`). Under 75% mouth occlusion (`occ75`), `cca_mvsr_mms` holds `9.06%` Japanese FRR (`occ75_ce_ja = -0.38 pp`) compared to `32.08%` for `delta_cos_sn` and `41.13%` for `stock_syncnet`, while keeping `max_deg_swap_fa = 1.73%` (`<= 2.0%`) and improving `occ75` `±5f` AUC (`+0.011 [+0.001, +0.022]` vs `delta_cos_sn`).

A pure modern-backbone CCA (`cca_modern_only`: `[mvsr, pe_v, vtp]` vs `[mms, pe_a]`) uses zero SyncNet features and reaches `9.06%` clean Japanese FRR (`-6.415 [-10.488, -3.382]` pp vs `delta_cos_sn`), `14.72%` mean degraded Japanese FRR, and `1.39%` `max_deg_swap_fa`. On `calib=0` held-out speakers (`top_paired_ci.csv`), `cca_modern_only` improves `±5f` hard-shift AUC over `delta_cos_sn` under both clean (`0.829` vs `0.815`, `+0.014 [+0.004, +0.026]`) and `occ75` (`0.817` vs `0.802`, `+0.014 [+0.004, +0.025]`). Adding `VTP` alone (`cca_vtp_mms`) reaches `0.854` clean `±5f` AUC (`0.840` `occ75`), though its Japanese FRR rises to `50.57%` under 8 fps temporal subsampling.

Three alternative signal-processing and zero-shot hypotheses fail on the same benchmark. Zero-shot Meta `PE-AV` (`pe0_*`) fails frame-level sync (`97.54%` to `99.15%` clean EN/non-EN FRR, `0.470` to `0.494` `±5f` AUC). Cross-modal kinematic velocity and state-space surrogates (`kinematic_vel_mvsr_mms`, `kinematic_ssm_pe`) fail (`96.98%` to `98.11%` clean Japanese FRR, `0.566` to `0.576` `±5f` AUC). Clip-internal Z-scoring (`sn_surrogate_z`, `cca_modern_only_z`, `sn_bandpass_z`, `sharp_mlp_modern`) raises `±5f` AUC (`0.823` to `0.844`) but breaks cross-clip 1% FA calibration (`24.15%` to `67.17%` clean Japanese FRR).

### Frontier Lab Top Bets and Baselines (`leaderboard.csv`, `1,070` clips)

| Rank | Bet | Clean EN FRR | Clean JA FRR | Clean Non-EN FRR | FPS8 JA FRR | CRF40 JA FRR | Occ75 JA FRR | Mean Deg JA FRR | Clean `±5f` AUC | Occ75 `±5f` AUC | Max Deg Swap FA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `cca_mvsr_mms` | 4.10% | 8.30% | 5.17% | 11.70% | 13.21% | 9.06% | 11.32% | 0.820 | 0.810 | 1.73% |
| 2 | `cca_super_fusion` | 4.10% | 9.81% | 6.26% | 11.32% | 14.34% | 11.70% | 12.45% | 0.820 | 0.809 | 1.58% |
| 3 | `cca_modern_only` | 4.10% | 9.06% | 5.50% | 14.34% | 18.87% | 10.94% | 14.72% | 0.826 | 0.814 | 1.39% |
| 4 | `cca_modern_innov` | 4.10% | 9.06% | 5.43% | 14.34% | 20.38% | 9.43% | 14.72% | 0.812 | 0.802 | 1.72% |
| 5 | `cca_sn_sn` | 4.92% | 13.96% | 10.60% | 21.51% | 25.28% | 27.55% | 24.78% | 0.815 | 0.803 | 1.60% |
| 6 | `delta_cos_sn` (ref) | 4.92% | 15.47% | 12.16% | 27.17% | 26.79% | 32.08% | 28.68% | 0.817 | 0.803 | 1.02% |
| 7 | `cca_vtp_mms` | 4.10% | 14.34% | 8.54% | 50.57% | 34.34% | 19.62% | 34.84% | 0.854 | 0.840 | 1.27% |
| 8 | `stock_syncnet` (base) | 5.74% | 19.62% | 16.05% | 35.47% | 38.11% | 41.13% | 38.24% | 0.811 | 0.792 | 1.52% |
| 15 | `sharp_mlp_modern` | 54.92% | 65.28% | 62.79% | 78.11% | 75.47% | 67.55% | 73.71% | 0.844 | 0.834 | 1.21% |
| 19 | `kinematic_ssm_pe` | 95.90% | 96.98% | 96.25% | 97.36% | 96.60% | 96.23% | 96.73% | 0.576 | 0.572 | 2.23% (fail) |
| 21 | `pe0_raw` | 97.54% | 98.11% | 98.55% | 98.87% | 99.62% | 98.49% | 98.99% | 0.494 | 0.499 | 1.38% |

In `top_permuted_check.csv`, permuting language labels across speakers equalized per-language FRR around the empirical global rate (`cca_mvsr_mms` clean range `4.35%` to `8.53%`, `occ75` range `5.80%` to `9.30%`).

---

## Stage 3: ArticSync-CCA Phase 1 (GPU Architecture and Ablation Lab)

Source files: [`vb2_leaderboard.csv`](results/articsync_p1/vb2_leaderboard.csv), [`vb2_paired_ci.csv`](results/articsync_p1/vb2_paired_ci.csv), [`modern_dev_leaderboard.csv`](results/articsync_p1/modern_dev_leaderboard.csv), [`sota_vb2_ref.csv`](results/articsync_p1/sota_vb2_ref.csv), [`permuted_check.csv`](results/articsync_p1/permuted_check.csv), [`hpc_next/86_articsync_p1.sbatch`](../../hpc_next/86_articsync_p1.sbatch).

`articsync_p1.py` trained 7 GPU architecture and ablation arms (3 seeds each on `941` English clips) alongside `cca_mvsr_mms` and `cca_mvsr_vtp_mms`, evaluating on `eval_vb2_dev.csv` (`574` clips) and `modern/dev.csv` (`1,070` clips) against cached SOTA comparators (`synchformer_as`, `avh_base_en`, `avhz_en_L2`, `lagj_no_lagnet`, `lagj_full`, `lagj_data_en2k`, `delta_cos`, `stock_syncnet`).

### VoxBlink2 Split-A Dev (`eval_vb2_dev.csv`, 574 clips)

| Arm | Clean Pooled FRR | Clean JA FRR | Clean EN FRR | Clean `±5f` AUC | FPS8 Pooled FRR | FPS8 EN Swap FA | CRF40 Pooled FRR | Occ75 Pooled FRR | Occ75 `±5f` AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `synchformer_as` | 0.80% | 0.69% | 0.00% | 0.817 | 1.19% | 1.04% | n/a (`crf34`: 0.99%) | 0.80% | 0.799 |
| `abl_no_cca_res` | 1.92% | 1.39% | 0.00% | 0.889 | 1.66% | 2.52% | 2.72% | 2.12% | 0.875 |
| `abl_no_dualgate` | 2.05% | 1.85% | 0.00% | 0.899 | 1.59% | 5.88% | 2.32% | 2.12% | 0.882 |
| `gpu_full` | 2.12% | 2.55% | 0.00% | 0.896 | 2.05% | 4.61% | 2.98% | 2.45% | 0.881 |
| `abl_no_salience` | 2.12% | 2.08% | 0.00% | 0.887 | 1.92% | 3.29% | 2.92% | 2.58% | 0.871 |
| `cca_mvsr_vtp_mms` | 2.39% | 2.08% | 0.00% | 0.871 | 4.17% | 0.21% | 4.37% | 3.18% | 0.860 |
| `cca_mvsr_mms` | 2.58% | 2.08% | 1.39% | 0.850 | 3.18% | 1.67% | 3.98% | 2.78% | 0.842 |
| `gpu_cca_res_mvsr` | 2.58% | 2.78% | 0.00% | 0.886 | 2.78% | 0.76% | 3.98% | 2.72% | 0.873 |
| `lagj_no_lagnet` | 2.85% | 2.78% | 0.93% | 0.876 | 3.11% | 3.06% | n/a (`crf34`: 3.51%) | 3.45% | 0.869 |
| `gpu_plain_mvsr` | 2.85% | 2.55% | 0.93% | 0.863 | 3.51% | 1.23% | 6.03% | 3.45% | 0.843 |
| `avhz_en_L2` | 4.97% | 7.64% | 2.78% | 0.872 | 8.95% | 0.28% | n/a (`crf34`: 11.33%) | 7.75% | 0.855 |
| `delta_cos` | 7.36% | 10.42% | 2.78% | 0.833 | 10.93% | 0.42% | n/a (`crf34`: 11.93%) | 13.52% | 0.819 |
| `stock_syncnet` | 10.74% | 13.89% | 4.17% | 0.828 | 20.08% | 0.14% | n/a (`crf34`: 22.27%) | 25.05% | 0.808 |

In paired bootstrap comparisons (`vb2_paired_ci.csv`), `gpu_full` outperforms `delta_cos` on clean pooled FRR (`-5.24 pp [-7.28, -2.78]`), clean Japanese FRR (`-7.87 pp [-12.65, -2.64]`), clean `±5f` AUC (`+0.063 [+0.046, +0.080]`), and `occ75` Japanese FRR (`-12.73 pp [-19.86, -7.16]`), and beats `avh_base_en` on clean pooled FRR (`-3.84 pp [-5.58, -1.72]`) and `±5f` AUC (`+0.030 [+0.018, +0.040]`). Against `synchformer_as`, `gpu_full` has slightly higher clean pooled FRR (`+1.33 pp [+0.45, +2.53]`), because `synchformer_as` achieves `0.80%` pooled FRR at the cost of `99.40%` clean `±5f` shift false-accept rate (`98.81%` within `±2f`, vs `73.96%` / `56.00%` for `gpu_full`) and lower `±5f` AUC (`0.817` vs `0.896`, diff `+0.079 [+0.062, +0.094]`).

### Ablation Tradeoffs and Hindi Generalization (`modern_dev_leaderboard.csv`)

Three diagnostic tradeoffs emerged from Phase 1 ablations and the 5-language `modern/dev.csv` benchmark. First, using `VTP` inside `gpu_full` drives English swap FA under `fps8` up to `4.61%` (`5.88%` in `abl_no_dualgate`), whereas `gpu_cca_res_mvsr` (`0.76%`), `cca_mvsr_vtp_mms` (`0.21%`), and `cca_mvsr_mms` (`1.67%`) stay below `2.0%`. This motivated adding `L_sh_floor` and `L_far_guard` in Phase 2 (`articsync_p2.py`).

Second, on clean `modern/dev.csv`, `gpu_full` retains a `13.99%` Hindi FRR (`14.29%` in `cca_mvsr_mms` and `cca_mvsr_vtp_mms`), while `abl_no_cca_res` (removing the frozen CCA residual skip) drops clean Hindi FRR to `6.85%`, Japanese FRR to `1.64%`, and pooled FRR to `2.60%` (vs `4.92%` for `gpu_full`) with `1.00%` English swap FA and `0.884` `±5f` AUC.

Third, all high-recall neural heads still exhibit elevated `±5f` false-accept rates at the clean 1% swap threshold (`50.76%` to `68.92%` on `loc2`), indicating that frame-level shift calibration (`L_sh_floor`) requires explicit joint training against hard-shift negatives rather than swap-only thresholding.

---

## Stage 4 Phase 2 ArticSyncNet-v2 SOTA Benchmark

Phase 2 ([`factorsync/articsync_p2.py`](../../factorsync/articsync_p2.py)) extracted MultiVSR (`768`-d), VTP (`512`-d), and MMS (`1024`-d) features with zero failures for all `577` `eval_talkvid.csv` clips (`4,039` files), `574` `eval_vb2_dev.csv` clips (`3,444` files), and `4,096` `train_mt.csv` clips (`T >= 60`). Six `ArticSyncNetV2` arms trained across `3` seeds (`2,000` EN clips for `articsync_en2k`; `2,000` EN plus `2,000` JA clips for `articsync_enja` and ablations of `L_sh_floor`, `DualGate`, `SaliencePool`, and `SoftFloorEvNorm`) with raw-wave shifted audio evaluation. Full tables and `B=1,000` paired bootstrap intervals are saved in [`results/articsync_p2/leaderboard_official.csv`](results/articsync_p2/leaderboard_official.csv), [`results/articsync_p2/paired_ci_vs_sota.csv`](results/articsync_p2/paired_ci_vs_sota.csv), [`results/articsync_p2/leaderboard_modern_dev.csv`](results/articsync_p2/leaderboard_modern_dev.csv), and [`results/articsync_p2/permuted_check_p2.csv`](results/articsync_p2/permuted_check_p2.csv).

![ArticSyncNet-v2 Phase 2 SOTA comparison](figures/fig6_articsync_sota.png)

### TalkVid (`577` clips) and VoxBlink2 Split-A Dev (`574` clips) SOTA Comparison

| Model | TalkVid Clean FRR | TalkVid Mean Deg FRR | TalkVid `v_crf40` FRR | TalkVid Clean `±5f` AUC | VB2 Clean FRR | VB2 Mean Deg FRR | VB2 Clean `±5f` AUC | VB2 Clean `sh5_fa_loc2` | VB2 Mean Deg `far_en` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `articsync_enja` | 0.840% | 0.756% | 1.008% | 0.939 | 2.518% | 2.408% | 0.871 | 46.918% | 3.056% |
| `articsync_en2k` | 1.259% | 1.511% | 2.351% | 0.829 | 2.651% | 2.496% | 0.892 | 53.148% | 1.759% |
| `articsync_no_evnorm` | 0.420% | 0.336% | 0.504% | 0.944 | 2.982% | 2.960% | 0.878 | 42.012% | 3.117% |
| `articsync_no_salience` | 0.924% | 1.364% | 1.931% | 0.918 | 1.988% | 2.032% | 0.859 | 55.103% | 2.755% |
| `articsync_no_shfloor` | 1.259% | 1.259% | 1.763% | 0.925 | 2.121% | 2.209% | 0.857 | 54.109% | 2.461% |
| `lagj_no_lagnet` | 0.672% | 0.546% | 0.672% | 0.915 | 2.850% | 3.358% | 0.876 | 38.403% | 2.809% |
| `synchformer_as` | 0.756% | 1.826% | 3.526% | 0.864 | 0.795% | 0.994% | 0.817 | 98.807% | 1.389% |
| `lagj_data_en2k` | 2.267% | 3.547% | 5.122% | 0.827 | 4.042% | 4.639% | 0.905 | 27.698% | 3.341% |
| `avhz_en_L2` | 1.259% | 3.526% | 8.060% | 0.869 | 4.970% | 9.344% | 0.872 | 35.192% | 0.509% |
| `lagj_full` | 1.511% | 2.498% | 4.030% | 0.913 | 4.970% | 5.412% | 0.873 | 28.786% | 2.492% |
| `avh_base_en` | 1.511% | 5.227% | 12.846% | 0.856 | 5.964% | 12.127% | 0.866 | 34.289% | 0.880% |
| `delta_cos` | 1.511% | 6.486% | 11.335% | 0.922 | 7.356% | 12.127% | 0.833 | 32.212% | 0.787% |
| `stock_syncnet` | 1.763% | 11.209% | 19.144% | 0.918 | 10.736% | 22.465% | 0.828 | 29.622% | 0.347% |

On TalkVid, `articsync_enja` cuts `v_crf40` pooled FRR against `avh_base_en` by `-11.839 [-15.732, -7.301]` pp (`-26.271 [-35.876, -14.444]` pp Japanese, `±5f` AUC `+0.097 [+0.085, +0.110]`), and cuts `v_fps8` FRR by `-3.526 [-5.358, -1.158]` pp (`±5f` AUC `+0.142 [+0.131, +0.155]`). Relative to `lagj_no_lagnet` on TalkVid `v_null`, `articsync_enja` improves `±3f` AUC by `+0.028 [+0.017, +0.039]` and `±5f` AUC by `+0.024 [+0.016, +0.033]`. Although `synchformer_as` posts `0.795%` clean pooled FRR on VoxBlink2 Dev, `98.807%` (`loc2`) and `99.404%` (`shift5_fa`) of `±5`-frame (`200 ms`) temporal shifts pass as in-sync at the calibrated threshold, and its `8` fps `±5f` AUC falls to `0.705` (versus `0.896` for `articsync_enja`). On VoxBlink2 Dev, `articsync_enja` lowers FRR below `avh_base_en` across all conditions (`-3.446` pp clean, `-9.742` pp `v_fps8`, `-11.663` pp `v_crf34`, `-7.753` pp `v_occ75`) and beats `lagj_no_lagnet` on `v_fps8` (`-0.928 [-2.170, -0.066]` pp FRR, `+0.009 [+0.002, +0.017]` `±5f` AUC). Even when trained exclusively on `2,000` English clips, `articsync_en2k` outperforms data-matched `lagj_data_en2k` on all four VoxBlink2 conditions (`-1.392` to `-2.452` pp FRR).

### Cross-Lingual Unseen Hindi (`modern/dev.csv`, `1,070` clips) and Ablations

| Arm | Dose | Pooled FRR | EN FRR | HI (unseen) FRR | JA FRR | KO FRR | ZH FRR | `gap_nonen` | `far_en` | `±5f` AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `articsync_en2k` | `clean` | 5.023% | 2.459% | 14.583% | 5.409% | 2.890% | 3.249% | 1.390pp | 1.489% | 0.889 |
| `articsync_enja` | `clean` | 3.864% | 2.459% | 9.821% | 3.396% | 3.276% | 2.888% | 0.728pp | 0.970% | 0.868 |
| `articsync_enja` | `crf40` | 4.391% | 3.279% | 8.631% | 4.654% | 4.046% | 3.129% | 0.664pp | 1.311% | 0.834 |
| `articsync_enja` | `fps8` | 3.407% | 2.459% | 9.226% | 3.396% | 2.312% | 2.166% | 0.166pp | 1.653% | 0.893 |
| `articsync_enja` | `occ75` | 4.074% | 2.732% | 12.202% | 3.270% | 2.697% | 3.008% | 0.260pp | 0.997% | 0.860 |

Removing `L_sh_floor` increases VoxBlink2 `shift5_fa_loc2` (`articsync_enja` minus `articsync_no_shfloor` = `-7.190 [-9.559, -5.311]` pp clean and `-6.395 [-9.011, -4.628]` pp at `v_occ75`) and reduces `±5f` AUC (`-0.014` clean, `-0.016` at `v_occ75`). Removing `SaliencePool` lowers VoxBlink2 `±5f` AUC (`+0.012` clean, `+0.015` at `v_fps8` for `articsync_enja` over `no_salience`) and adds `+8.184` pp clean `shift5_fa_loc2`, while lowering clean FRR by `-0.530` pp (`1.988%` vs `2.518%`). Keeping `SoftFloorEvNorm` lowers VoxBlink2 FRR (`-0.464` pp clean, `-0.398` pp `v_fps8`, `-0.596` pp `v_occ75`), whereas `articsync_no_evnorm` achieves lower TalkVid pooled FRR (`0.420%` vs `0.840%` clean; `0.336%` vs `0.756%` degraded). Under shuffled language-label control (`permuted_check_p2.csv`), clean FRRs equalize around the global mean (`3.015%` to `5.409%` for `articsync_enja`).

---

## Limitations

All results are evaluated on exploratory dev splits: TalkVid (`577` clips), VoxBlink2 Split-A Dev (`574` clips), and `modern/dev.csv` (`1,070` clips). Confirmatory evaluation on held-out VoxBlink2 Split-B remains untouched pending final freeze.

On VoxBlink2 Dev degraded doses (`v_fps8`, `v_crf34`), `articsync_enja` English false accepts drift to `3.356%`/`3.449%` (`3.056%` mean), whereas `articsync_en2k` remains bounded (`1.759%` mean, `<= 2.014%`). At the single swap-calibrated `FAR@1%` threshold, clean `shift5_fa_loc2` remains `46.918%` (`eval_vb2_dev.csv`) and `51.889%` (`eval_talkvid.csv`), meaning `±5`-frame shift filtering requires a separate operating threshold despite high continuous rank separation (`±5f` AUC `0.939` TalkVid / `0.871` VB2 Dev). Finally, `SoftFloorEvNorm` improves VoxBlink2 Dev FRR yet trades off against `articsync_no_evnorm` on TalkVid FRR (`0.420%` vs `0.840%`).

---

## Reproduction

All code compiles cleanly (`python -m py_compile factorsync/*.py`) and runs via SLURM on HPC with `$WORK` pointing to the cached feature and video directory:

| Task | Command or SLURM Script |
| --- | --- |
| CPU Frontier Lab (24 bets + bootstrap + permuted check) | `sbatch hpc_next/85_frontier_lab.sbatch` |
| ArticSync Phase 1 (GPU architecture and ablations) | `sbatch hpc_next/86_articsync_p1.sbatch` |
| Addendum A1 analysis (from eval CSVs) | `python -m factorsync.analyse_a1 --work "$WORK" --out "$RESULTS" --n_boot 2000` |
| ArticSync Phase 2 feature extraction + SOTA benchmark | `sbatch hpc_next/87_articsync_extract.sbatch` then `sbatch hpc_next/88_articsync_p2.sbatch` |
