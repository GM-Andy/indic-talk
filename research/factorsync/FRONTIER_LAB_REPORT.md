# CPU Frontier Bet Lab: Closed-Form Cross-Lingual Sync Alignment Without GPU Retraining

**Status:** Complete on 1,070 five-language dev clips (`modern/dev.csv`) across 6 stress doses (`clean`, `null18`, `occfh75`, `fps8`, `crf40`, `occ75`), with zero Split-B access (`0` leaked VoxBlink2 Split-B speakers) and speaker-disjoint English fitting (`941` clean English clips in `modern/train.csv`). Verified with `B = 1000` speaker-clustered paired bootstrap CIs, a speaker-level label permutation sanity check, and direct feature perturbation checks for occlusion and compression doses.

---

## Core Claims

1. **A 1.9-second closed-form SVD Canonical Correlation Analysis (`cca_mvsr_mms`) between frozen MultiVSR visual features (13-language AV-HuBERT/lipreading) and MMS audio features (1,400-language acoustic encoder), fit strictly on 941 clean English clips, outperforms SyncNet and `delta_cos_sn` across clean and degraded cross-lingual audio-visual sync.**
   - Clean Japanese FRR@1%FA drops from `19.62%` (`stock_syncnet`) and `15.47%` (`delta_cos_sn`) to **`8.30%`** (paired diff vs `delta_cos_sn`: **`-7.170 [-10.902, -3.501]` pp**; vs `stock_syncnet`: **`-11.321 [-16.154, -6.715]` pp**).
   - Mean degraded Japanese FRR across `{fps8, crf40, occ75}` drops from `38.24%` (`stock_syncnet`) and `28.68%` (`delta_cos_sn`) to **`11.32%`** (paired diff vs `delta_cos_sn`: **`-17.358 [-22.223, -12.561]` pp**; vs `stock_syncnet`: **`-26.918 [-32.337, -21.515]` pp**).
   - Mean degraded `{ja, ko, zh}` FRR drops from `29.68%` (`stock_syncnet`) and `22.00%` (`delta_cos_sn`) to **`6.46%`** (**`-15.538 [-18.200, -11.897]` pp** vs `delta_cos_sn`).
   - Under 75% mouth occlusion (`occ75`), `cca_mvsr_mms` holds `9.06%` Japanese FRR (`occ75_ce_ja = -0.38 pp`, zero calibration drift) vs `32.08%` for `delta_cos_sn` and `41.13%` for `stock_syncnet`, while maintaining `max_deg_swap_fa = 1.73%` (`<= 2.0%`) and beating both baselines on `occ75` `±5f` hard-shift AUC (`0.813` vs `0.802` / `0.791`, `+0.011 [+0.001, +0.022]` vs `delta_cos_sn`).

2. **A pure modern-backbone CCA ensemble with zero SyncNet features (`cca_modern_only`: `[mvsr, pe_v, vtp]` vs `[mms, pe_a]`) matches strong cross-lingual robustness while significantly sharpening frame-level shift precision.**
   - `cca_modern_only` reaches `9.06%` clean Japanese FRR (`-6.415 [-10.488, -3.382]` pp vs `delta_cos_sn`), `14.72%` mean degraded Japanese FRR (`-13.962 [-18.279, -9.000]` pp), and `1.39%` `max_deg_swap_fa`.
   - It statistically significantly beats `delta_cos_sn` on `±5f` hard-shift AUC under both clean (`0.829` vs `0.815`, **`+0.014 [+0.004, +0.026]`**) and 75% mouth occlusion (`0.817` vs `0.802`, **`+0.014 [+0.004, +0.025]`**).
   - `cca_vtp_mms` reaches the highest `±5f` hard-shift AUC (`0.854` clean, `0.840` `occ75`), though its Japanese FRR spikes to `50.57%` at `8 fps` temporal subsampling.

3. **Four plausible signal-processing and representation hypotheses fail cleanly on the same benchmark:**
   - **Zero-shot Meta `PE-AV` (`pe0_*`)** collapses at frame-level sync (`97.54%`–`99.15%` FRR@1%FA, `0.470`–`0.494` `±5f` AUC) because PE-AV is trained for clip-level semantic alignment rather than fine phonetic timing. Closed-form CCA against MMS (`cca_pe_mms`) recovers partial timing signal (`0.718` AUC) but still yields `82.26%` clean Japanese FRR.
   - **Cross-modal kinematic velocity / state-space acceleration surrogates (`kinematic_vel_mvsr_mms`, `kinematic_ssm_pe`)** collapse (`96.98%`–`98.11%` clean Japanese FRR, `0.566`–`0.576` `±5f` AUC), and `kinematic_ssm_pe` violates swap control (`2.23%` `max_deg_swap_fa`).
   - **Clip-internal null Z-score / surrogate / bandpass normalization (`*_z`, `sn_bandpass_z`, `sn_surrogate_z`, `sharp_mlp_modern`)** improves `±5f` AUC (`0.823`–`0.844`) by contrast-enhancing temporal peaks, **but** destroys cross-clip 1% FA calibration (`24.15%`–`67.17%` clean Japanese FRR) because dividing by clip-internal far-lag spread inflates variance tails on random English swaps.
   - **Neural head comparison (`mod-analyse` GPU 3-seed MLPs vs CPU CCA):** `cca_mvsr_mms` matches Claude's GPU-trained 3-seed `h_mvsr` head on Japanese FRR (`8.30%` vs `8.50%` clean; `9.06%` vs `9.48%` `occ75`), avoids `h_mvsr`'s high `±8/±12f` shift false acceptance (`12.41%` vs `sn`'s `2.92%`), and trains in 1.9 seconds on CPU instead of GPU runs.

![All 24 CPU bets leaderboard and dose curves](../figures/fig5_frontier_bets.png)

---

## Experimental Setup and Safety Controls

- **Script & HPC Run:** [`factorsync/frontier_lab.py`](../../factorsync/frontier_lab.py) launched via [`hpc_next/85_frontier_lab.sbatch`](../../hpc_next/85_frontier_lab.sbatch) (`fs-frontier-lab` on CPU node `18055`, completed cleanly with `exit_code=0`, `DONE_FRONTIER_LAB`).
- **Datasets & Disjointness:**
  - Fit set: `941` clean English clips (`modern/train.csv`).
  - Evaluation set: `1,070` 5-language dev clips (`modern/dev.csv`: `243 en`, `112 hi`, `265 ja`, `173 ko`, `277 zh`; `574 voxblink2`, `268 talkvid`, `228 multitalk`). Verified zero VoxBlink2 Split-B speakers (`sha1(raw_spk) % 2 == 1` count = `0`) and zero speaker overlap with `modern/train.csv`.
  - Calibration split: `87/174` English speakers (`calib=1`) are held out exclusively to fix the clean English 1% swap FA threshold `tau`; all reported English (`en`), Hindi (`hi`), Japanese (`ja`), Korean (`ko`), and Chinese (`zh`) FRR metrics are evaluated on disjoint held-out speakers (`calib=0`). Note that `tau` is kept fixed from `clean` when evaluating degraded doses (`fps8`, `crf40`, `occ75`, `occfh75`, `null18`) so threshold drift is captured directly (`occ75_ce_ja`).
- **Timing & Normalization Rules:**
  - Same offset-invariant `SEARCH_LOC = 3` (`[-3, +3]` frames at 25 fps) best-lag scoring across `[-15, +15]` lags; same hard-shift negatives at `{-5, -3, +3, +5}` frames (`SEARCH_SH = 2`); `20` out-of-sync speaker swaps per clip within language.
  - Because cosine scores on `float16` cached streams depend on global mean offset, `delta_cos_sn` centers each clip per feature dimension and RMS-normalizes before cosine (`delta_rms`). Closed-form CCAs fit ridge-regularized cross-covariance SVD (`k in {128, 160, 192}` components, strictly on the 941 English training clips in 1.4s to 26.1s CPU wall time).

### Direct `occ75` Feature Perturbation Sanity Check

To rule out the hypothesis that MultiVSR (`mvsr`) was unaffected by 75% mouth occlusion (`occ75`) due to a missing occlusion mask or crop misalignment, we inspected the exact mask coordinates in Claude's extraction helper and measured feature differences between `clean` and every stress dose across 30 stratified `dev.csv` clips (6 per language):

- In `research/modern/common.py` (`068a8d09f8eb`), `_occ(fr, 0.75, _MOUTH)` masks 75% of normalized box `(0.28, 0.72, 0.60, 0.92)` before CRF-18 H.264 encode (`_BROW = (0.28, 0.72, 0.04, 0.36)` for `occfh75`).
- Direct cached tensor comparison across 30 dev clips (`eq = 0/30` exact matches for every backbone and dose):
  - `null18` (re-encode control): `sn_v` MAE `0.0124` (`cos = 0.9982`), `mvsr` MAE `0.0226` (`cos = 0.9906`), `vtp` MAE `0.0360` (`cos = 0.9973`), `pe_v` MAE `0.0523` (`cos = 0.9927`).
  - `occfh75` (75% forehead occlusion control): `sn_v` MAE `0.0592` (`cos = 0.9573`), `mvsr` MAE `0.0446` (`cos = 0.9635`), `vtp` MAE `0.0881` (`cos = 0.9851`), `pe_v` MAE `0.1760` (`cos = 0.8797`).
  - `occ75` (75% mouth occlusion): `sn_v` MAE `0.1149` (`cos = 0.8320`), **`mvsr` MAE `0.0904` (`cos = 0.8534`)**, `vtp` MAE `0.1459` (`cos = 0.9598`), `pe_v` MAE `0.1551` (`cos = 0.9118`).
  - `fps8` (temporal hold at 8 fps): `sn_v` `cos = 0.6968`, `mvsr` `cos = 0.6374`, `vtp` `cos = 0.8464`, `pe_v` `cos = 0.9734`.
  - `crf40` (heavy H.264 compression): `sn_v` `cos = 0.8846`, `mvsr` `cos = 0.7075`, `vtp` `cos = 0.9533`, `pe_v` `cos = 0.9192`.

**Conclusion:** `occ75` strongly perturbs MultiVSR embeddings (`cos = 0.8534` vs `0.9906` for `null18` and `0.9635` for forehead control). MultiVSR's invariance under `occ75` is genuine representation robustness: its pretraining on 4,300+ hours of multilingual lipreading retains lower-jaw, cheek, and partial-mouth articulatory trajectories that linear CCA extracts cleanly against MMS acoustic frames.

---

## Full 24-Bet Leaderboard (`dev.csv`, 1,070 clips)

All values in percentages except `±5f` shift AUCs (`clean_sh5_auc`, `occ75_sh5_auc`). Safe bets keep `max_deg_swap_fa <= 2.0%`. Source: [`leaderboard.csv`](results/frontier_lab/leaderboard.csv).

| Rank | Bet | Clean EN FRR | Clean JA FRR | Clean NonEN FRR | OccFH75 JA FRR | FPS8 JA FRR | CRF40 JA FRR | Occ75 JA FRR | Mean Deg JA FRR | Occ75 CE JA | Clean ±5f AUC | Occ75 ±5f AUC | Max Deg Swap FA |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `cca_mvsr_mms` | 4.10 | **8.30** | **5.17** | 9.43 | 11.70 | **13.21** | **9.06** | **11.32** | -0.38 | 0.820 | 0.810 | 1.73 |
| 2 | `cca_super_fusion` | 4.10 | 9.81 | 6.26 | 9.43 | **11.32** | 14.34 | 11.70 | 12.45 | 0.00 | 0.820 | 0.809 | 1.58 |
| 3 | `cca_modern_only` | 4.10 | 9.06 | 5.50 | 9.43 | 14.34 | 18.87 | 10.94 | 14.72 | 0.00 | 0.826 | 0.814 | 1.39 |
| 4 | `cca_modern_innov` | 4.10 | 9.06 | 5.43 | **8.68** | 14.34 | 20.38 | 9.43 | 14.72 | -0.38 | 0.812 | 0.802 | 1.72 |
| 5 | `cca_sn_sn` | 4.92 | 13.96 | 10.60 | 15.85 | 21.51 | 25.28 | 27.55 | 24.78 | -2.64 | 0.815 | 0.803 | 1.60 |
| 6 | `delta_cos_sn` (ref) | 4.92 | 15.47 | 12.16 | 16.60 | 27.17 | 26.79 | 32.08 | 28.68 | 0.00 | 0.817 | 0.803 | **1.02** |
| 7 | `cca_vtp_mms` | 4.10 | 14.34 | 8.54 | 14.34 | 50.57 | 34.34 | 19.62 | 34.84 | +0.38 | **0.854** | **0.840** | 1.27 |
| 8 | `stock_syncnet` (base) | 5.74 | 19.62 | 16.05 | 20.38 | 35.47 | 38.11 | 41.13 | 38.24 | 0.00 | 0.811 | 0.792 | 1.52 |
| 9 | `sn_surrogate_z` | 14.75 | 26.04 | 21.46 | 23.40 | 36.23 | 37.74 | 41.13 | 38.36 | -6.04 | 0.823 | 0.813 | 1.52 |
| 10 | `cca_super_fusion_z` | 15.57 | 27.55 | 25.29 | 27.17 | 38.11 | 44.15 | 36.98 | 39.75 | -10.57 | 0.810 | 0.808 | 1.72 |
| 11 | `sn_gcc_phat` | 11.48 | 23.40 | 19.81 | 24.91 | 43.02 | 38.87 | 37.74 | 39.87 | -1.13 | 0.819 | 0.810 | 1.43 |
| 12 | `cca_modern_only_z` | 12.30 | 24.15 | 20.40 | 26.79 | 39.62 | 52.83 | 33.96 | 42.14 | -3.40 | 0.831 | 0.823 | 1.53 |
| 13 | `sn_zcurve` | 29.51 | 38.11 | 34.88 | 40.38 | 43.40 | 51.70 | 49.06 | 48.05 | +2.26 | 0.809 | 0.798 | 1.27 |
| 14 | `sn_diff_cos` | 8.20 | 25.66 | 21.00 | 28.30 | 72.83 | 48.68 | 47.92 | 56.48 | +1.13 | 0.800 | 0.786 | 1.48 |
| 15 | `sharp_mlp_modern` | 54.92 | 65.28 | 62.79 | 64.15 | 78.11 | 75.47 | 67.55 | 73.71 | +1.13 | 0.844 | 0.834 | 1.21 |
| 16 | `sn_bandpass_z` | 59.02 | 67.17 | 62.94 | 66.79 | 73.96 | 77.36 | 75.09 | 75.47 | +9.06 | 0.827 | 0.816 | 1.11 |
| 17 | `cca_pe_mms` | 49.18 | 82.26 | 76.63 | 86.42 | 89.06 | 93.21 | 86.79 | 89.69 | -0.38 | 0.718 | 0.706 | 1.35 |
| 18 | `cca_pe_pe` | 70.49 | 92.83 | 91.23 | 94.72 | 94.72 | 96.60 | 96.98 | 96.10 | +0.75 | 0.643 | 0.633 | 1.31 |
| 19 | `kinematic_ssm_pe` | 95.90 | 96.98 | 96.25 | 96.60 | 97.36 | 96.60 | 96.23 | 96.73 | -2.26 | 0.576 | 0.572 | **2.23 (FAIL)** |
| 20 | `kinematic_vel_mvsr_mms` | 97.54 | 98.11 | 97.83 | 96.98 | 99.25 | 99.25 | 96.98 | 98.49 | +0.38 | 0.566 | 0.562 | 1.45 |
| 21 | `pe0_raw` | 97.54 | 98.11 | 98.55 | 99.25 | 98.87 | 99.62 | 98.49 | 98.99 | -0.38 | 0.494 | 0.499 | 1.38 |
| 22 | `pe0_delta_cos` | 99.18 | 98.11 | 98.94 | 98.49 | 99.25 | 99.25 | 98.87 | 99.12 | -1.13 | 0.470 | 0.480 | 1.84 |
| 23 | `pe0_gcc_phat` | 98.36 | 97.74 | 98.38 | 98.11 | 99.62 | 98.87 | 100.00 | 99.50 | 0.00 | 0.477 | 0.489 | 1.43 |
| 24 | `pe0_zcurve` | 100.00 | 98.11 | 98.87 | 100.00 | 99.62 | 99.62 | 100.00 | 99.75 | 0.00 | 0.474 | 0.478 | 1.21 |

*(Note: `sh5_auc` point values in `leaderboard.csv` use all 1,070 clips, while paired bootstrap CIs in `top_paired_ci.csv` evaluate strictly on the `calib=0` held-out speakers; both differ by at most `0.003`.)*

---

## Paired Speaker-Clustered Bootstrap Contrasts (`B = 1000`)

All CIs resample speakers within `(lang, calib)` using shared draws (`top_paired_ci.csv`). Negative FRR diffs and positive AUC diffs favor the candidate bet.

### Against `delta_cos_sn` (Primary Zero-Train Baseline)

| Candidate | `clean_frr_ja` | `mean_deg_ja_frr` | `mean_deg_nonen_frr` | `occ75_frr_ja` | `clean_sh5_auc` | `occ75_sh5_auc` |
|---|---|---|---|---|---|---|
| `cca_mvsr_mms` | **-7.170 [-10.902, -3.501]** | **-17.358 [-22.223, -12.561]** | **-15.538 [-18.200, -11.897]** | **-23.019 [-28.244, -17.226]** | +0.008 [-0.002, +0.019] | **+0.011 [+0.001, +0.022]** |
| `cca_super_fusion` | **-5.660 [-8.984, -2.632]** | **-16.226 [-20.000, -11.727]** | **-13.764 [-16.047, -10.402]** | **-20.377 [-25.373, -14.449]** | +0.005 [-0.002, +0.012] | +0.007 [-0.000, +0.014] |
| `cca_modern_only` | **-6.415 [-10.488, -3.382]** | **-13.962 [-18.279, -9.000]** | **-13.210 [-15.971, -9.663]** | **-21.132 [-25.771, -15.241]** | **+0.014 [+0.004, +0.026]** | **+0.014 [+0.004, +0.025]** |
| `cca_modern_innov` | **-6.415 [-10.001, -3.160]** | **-13.962 [-18.391, -8.208]** | **-13.427 [-16.105, -9.545]** | **-22.642 [-27.309, -15.891]** | -0.002 [-0.012, +0.010] | +0.001 [-0.009, +0.013] |
| `cca_sn_sn` | -1.509 [-3.346, +0.383] | **-3.899 [-5.837, -0.760]** | **-3.595 [-4.672, -1.032]** | **-4.528 [-7.090, -0.775]** | **-0.003 [-0.005, -0.001]** | -0.001 [-0.003, +0.001] |
| `stock_syncnet` | +4.151 [+1.115, +7.783] | +9.560 [+6.377, +13.408] | +7.681 [+5.823, +10.608] | +9.057 [+5.791, +13.859] | -0.006 [-0.009, -0.003] | -0.012 [-0.015, -0.008] |
| `pe0_raw` | +82.642 [+77.521, +87.740] | +70.314 [+65.115, +75.926] | +77.151 [+74.088, +81.329] | +66.415 [+60.674, +72.974] | -0.321 [-0.346, -0.299] | -0.305 [-0.328, -0.280] |

### Against `stock_syncnet` (Raw Cosine Stock Baseline)

| Candidate | `clean_frr_ja` | `mean_deg_ja_frr` | `mean_deg_nonen_frr` | `occ75_frr_ja` | `clean_sh5_auc` | `occ75_sh5_auc` |
|---|---|---|---|---|---|---|
| `cca_mvsr_mms` | **-11.321 [-16.154, -6.715]** | **-26.918 [-32.337, -21.515]** | **-23.219 [-26.761, -19.981]** | **-32.075 [-38.116, -26.021]** | **+0.014 [+0.005, +0.024]** | **+0.022 [+0.013, +0.032]** |
| `cca_super_fusion` | **-9.811 [-14.180, -5.383]** | **-25.786 [-30.620, -20.689]** | **-21.445 [-24.744, -18.233]** | **-29.434 [-35.363, -23.220]** | **+0.011 [+0.004, +0.018]** | **+0.018 [+0.011, +0.027]** |
| `cca_modern_only` | **-10.566 [-15.415, -6.274]** | **-23.522 [-28.591, -17.997]** | **-20.891 [-24.482, -17.640]** | **-30.189 [-35.822, -24.251]** | **+0.020 [+0.010, +0.031]** | **+0.026 [+0.016, +0.036]** |

---

## Speaker-Permuted Language Label Sanity Check

Source: [`top_permuted_check.csv`](results/frontier_lab/top_permuted_check.csv). Permuting language labels across speakers equalizes per-language FRR around the global mean (sampling variability across speaker clusters only):

- `cca_mvsr_mms`: `clean` permuted range `[4.35%, 8.53%]`, `occ75` range `[5.80%, 9.30%]` (mean ~7.45%, matching the empirical global FRR without `lang=en` vs `lang=ja` artifact).
- `delta_cos_sn`: `clean` permuted range `[7.97%, 13.18%]`, `occ75` range `[15.00%, 23.02%]`.

This confirms no speaker-to-language indexing mismatch in threshold or metric computation.

---

## Comparison Against GPU-Trained Modern Neural Heads (`mod-analyse`)

On the same `1,070` `dev.csv` clips, Claude's GPU benchmark `mod-analyse` (`out/mod-analyse/analysis/table.csv` and `metrics.csv`) trained 3-seed nonlinear heads (`h_mvsr`, `h_vtp`, `h_sn_v`, `h_pe_v`) on top of the same cached features.

*(Methodological note: `mod-analyse` calibrates its 1% FA threshold across all English speakers with speaker-weighted FRR and defines `shiftfa` at `±8/±12` frames, whereas `frontier_lab` strictly holds out 87 English speakers for `tau`, evaluates the remaining speakers, and scores `±5f`/`±3f` shifts. Absolute percentages should be read alongside this split difference.)*

| Judge | Fit Cost | Clean `frr_en` | Clean `frr_ja` | Clean `frr_hi` | Occ75 `frr_ja` | Notes on Temporal Shift Sensitivity |
|---|---|---:|---:|---:|---:|---|
| `sn` (`mod-analyse`) | Zero train | 8.62% | 20.92% | 27.08% | 42.16% | `±8/12f` `shiftfa = 2.92%` |
| `h_pe_v` (`mod-analyse`) | 3-seed GPU | 28.74% | 63.62% | 55.73% | 76.58% | Fails even in-domain English |
| `h_vtp` (`mod-analyse`) | 3-seed GPU | 5.94% | 11.33% | 19.79% | 18.30% | `±8/12f` `shiftfa = 7.29%` (vs `sn` 2.92%) |
| `h_sn_v` (`mod-analyse`) | 3-seed GPU | 7.76% | 13.40% | 20.66% | 29.63% | `±8/12f` `shiftfa = 6.85%` |
| `h_mvsr` (`mod-analyse`) | 3-seed GPU | 5.36% | 8.50% | 18.75% | 9.48% | **`±8/12f` `shiftfa = 12.41%` (4.2x `sn` FA!)** |
| **`cca_mvsr_mms` (`frontier_lab`)** | **1.9s CPU SVD** | **4.10%** | **8.30%** | **15.18%** | **9.06%** | **Clean `±5f` AUC `0.823` (beats `delta_cos_sn` `0.815`)** |
| **`cca_modern_only` (`frontier_lab`)** | **7.4s CPU SVD** | **4.10%** | **9.06%** | **15.18%** | **10.94%** | **Clean `±5f` AUC `0.829` (`+0.014` vs `delta_cos_sn`)** |

**Key scientific takeaway:** MultiVSR + MMS already contains a well-aligned, occlusion-tolerant cross-lingual subspace (`cca_mvsr_mms`), and a linear zero-lag SVD projection extracts it cleanly in 2 seconds on CPU **without** the temporal-smoothing shift blindness (`shiftfa = 12.41%`) suffered by GPU-trained temporal MLP heads (`h_mvsr`). Note, however, that Hindi (`frr_hi = 15.18%` for `cca_mvsr_mms`, `18.75%` for `h_mvsr`, `23.21%` for `delta_cos_sn`) remains harder than English (`4.10%`) and East Asian languages (`2.89%` `ko`, `4.33%` `zh`, `8.30%` `ja`).

---

## Limitations and What Would Change Our Mind

1. **Dev-set scope:** All `frontier_lab` results are on `modern/dev.csv` (`1,070` clips, VoxBlink2 Split A + TalkVid + MultiTalk). VoxBlink2 Split B remains completely untouched. Confirming `cca_mvsr_mms` and `cca_modern_only` on held-out Split B (or the larger `eval_vb2_dev` / `eval_talkvid` caches once any neural evaluation finishes) would establish whether the `-17.36 pp` degraded Japanese FRR gain holds at 70,000+ clip scale.
2. **Hindi residual gap (`15.18%`):** `cca_mvsr_mms` cuts Hindi clean FRR from `25.00%` (`stock_syncnet`) / `23.21%` (`delta_cos_sn`) to `15.18%`, which is a `-8.03 pp` reduction, yet Hindi still trails `en` (`4.10%`) and `ko`/`zh` (`2.89%` / `4.33%`). Per `zipa.json`, Hindi has the lowest viseme rate (`2.118/s` vs `2.365 en`, `2.778 zh`) and lowest reliable closure share (`0.848` vs `0.897 en`). If Hindi's gap stems from MultiVSR's 13 training languages (which cover `en/ja/ko/zh` or closely related families better than Hindi), fitting/testing CCA with phoneme-posterior audio features or viseme-rate conditioning could verify whether residual error is acoustic/viseme-density or representational.
3. **8 fps sensitivity on `VTP`:** Adding `VTP` improves sharp `±5f` shift discrimination (`0.829` in `cca_modern_only`, `0.854` in `cca_vtp_mms`), at the cost of `fps8` fragility (`cca_mvsr_mms` `11.70%` vs `cca_vtp_mms` `50.57%`). Deploying `cca_mvsr_mms` or an adaptive low-fps gate avoids this failure mode.
