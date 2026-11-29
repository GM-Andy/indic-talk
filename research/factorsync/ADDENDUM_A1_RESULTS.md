# Addendum A1 Results: Frozen-Backbone FactorSync vs Per-Clip Normalisation (`delta_cos`)

**Date:** 29 Nov 2026 | **Branch:** `antigravity/factorsync-dec2` | **Spec:** `PREREG_SELECTIVE_ADDENDUM_A1.md` (`B = 2000` stratified seeds x speakers bootstrap, dev splits only)

## 1. Verdict: Addendum A1 Kills the Learned Head; Per-Clip Normalisation (`delta_cos`) Wins

Freezing the SyncNet v2 backbone inside `FactorSyncHead` (`fsfz_enja_aug`) **fails both primary and non-inferiority criteria against zero-parameter per-clip normalisation (`delta_cos`)**:

- **A1-H1 (KILLED):** On VoxBlink2 Split-A Dev degraded doses (`v_fps8`, `v_crf34`, `v_occ75`), `fsfz_enja_aug` raises Japanese FRR at 1% English FA by **`+11.53 pp` (95% CI `[+5.88, +18.94]`)** relative to `delta_cos` (kill rule: must be below `0` with CI excluding `0`).
- **A1-H2 (KILLED):** `fsfz_enja_aug` loses **`-0.0482 [-0.0575, -0.0372]`** ±5-frame hard-shift AUC on TalkVid `v_null` (`0.873` vs `0.921`) and **`-0.0484 [-0.0640, -0.0324]`** on VB2 Dev `v_null` (`0.787` vs `0.836`), violating the `-0.01` non-inferiority bar. Pooled clean FRR is also worse than `delta_cos` (`+1.11 pp [+0.07, +2.22]` TalkVid, `+6.37 pp [+3.74, +9.73]` VB2 Dev).
- **A1-H3 (PASS):** Maximum swap false-accept rate across all degraded doses and languages is **`1.75%`** (`vb2_dev / v_occ75 / en`), below the `2.0%` safety cap.
- **A1-H4 (NULL):** Dose augmentation vs no augmentation on the frozen head shows no difference (`-0.19 pp [-6.85, +5.74]` on VB2 degraded Japanese FRR).
- **Why the learned head hurt:** The 3-layer dilated temporal convs (`dilations 1, 2, 4` across ~1.4 s) smooth away the sharp 1-frame phase peak preserved by parameter-free `delta_cos`, costing `~0.048` hard-shift AUC whether the backbone is frozen (`0.787` on VB2 `v_null`) or unfrozen (`0.834` on VB2 `v_null`). Unfreezing improved TalkVid extreme degradation (`CRF-40`: `20.34%` vs `34.24%` frozen), whereas freezing regressed to stock SyncNet FRRs (`34.24%` vs `35.59%`).

**Per Addendum A1's kill rule**, the clean 2 Dec fix is **zero-parameter clip-dynamic normalisation (`delta_cos`) paired with the XWC-M three-way selective decision**, with `FactorSync` reported honestly as a negative learned-head ablation.

---

## 2. Preregistered Hypotheses (`a1_hypotheses.csv`, `B = 2000`)

| Estimand | Description | Point Estimate | 95% CI | Outcome |
| --- | --- | --- | --- | --- |
| `A1-H1` | `fsfz_enja_aug - delta_cos`, VB2 Dev `ja` FRR@1%FA (mean of `v_fps8, v_crf34, v_occ75`) | **+11.53 pp** | `[+5.88, +18.94]` | **Kill** (target `< 0`) |
| `A1-H2 (TV AUC)` | `fsfz_enja_aug - delta_cos`, TalkVid `v_null` ±5f AUC | **-0.0482** | `[-0.0575, -0.0372]` | **Kill** (target `>= -0.01`) |
| `A1-H2 (VB2 AUC)` | `fsfz_enja_aug - delta_cos`, VB2 Dev `v_null` ±5f AUC | **-0.0484** | `[-0.0640, -0.0324]` | **Kill** (target `>= -0.01`) |
| `A1-H2 (TV FRR)` | `fsfz_enja_aug - delta_cos`, TalkVid `v_null` mean FRR | **+1.11 pp** | `[+0.07, +2.22]` | **Kill** (target `<= +1.0 pp`) |
| `A1-H2 (VB2 FRR)` | `fsfz_enja_aug - delta_cos`, VB2 Dev `v_null` mean FRR | **+6.37 pp** | `[+3.74, +9.73]` | **Kill** (target `<= +1.0 pp`) |
| `A1-H3` | Max swap FA at clean threshold on degraded doses | **1.75%** | `vb2_dev / v_occ75 / en` | **Pass** (target `<= 2.0%`) |
| `A1-H4` | `fsfz_enja_aug - fsfz_enja_noaug`, VB2 Dev `ja` degraded FRR | **-0.19 pp** | `[-6.85, +5.74]` | **Null** |

*(Permuted sanity dry run on the same 20 A1 CSVs + baselines ran prior to unblinding: [a1_hypotheses_permuted.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/results/addendum_a1/a1_hypotheses_permuted.csv).)*

---

## 3. Arm Comparison & Individual Seeds (`a1_arm_summary_ci.csv`, `a1_per_seed.csv`)

### Japanese FRR@1%FA (%) and Mean ±5f Hard-Shift AUC

| Dataset | Arm | `v_null` FRR | `v_occfh50` FRR | `v_fps8` FRR | `v_crf34` FRR | `v_crf40` FRR | `v_occ75` FRR | `v_null` ±5f AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **VB2 Dev** | `stock_syncnet` | 13.89% | 15.28% | 27.78% | 25.00% | - | 29.86% | 0.831 |
| **VB2 Dev** | **`delta_cos`** | **10.42%** | **9.72%** | **15.28%** | **15.28%** | - | **15.28%** | **0.836** |
| **VB2 Dev** | `fs_enja` (unfrozen) | 13.75% | 14.86% | 22.78% | 25.56% | - | 26.25% | 0.834 |
| **VB2 Dev** | `fsfz_enja_aug` (frozen) | 13.61% | 14.72% | 24.72% | 26.94% | - | 28.75% | 0.787 |
| **VB2 Dev** | `fsfz_enja_noaug` (frozen) | 13.19% | 13.75% | 25.56% | 26.11% | - | 29.31% | 0.796 |
| **TalkVid** | `stock_syncnet` | 4.24% | 4.24% | 11.86% | 14.41% | 35.59% | 35.59% | 0.919 |
| **TalkVid** | **`delta_cos`** | **4.24%** | **4.24%** | 9.32% | **7.63%** | 22.03% | **16.10%** | **0.921** |
| **TalkVid** | `fs_enja` (unfrozen) | 6.10% | 6.27% | **7.46%** | 9.66% | **20.34%** | 20.17% | 0.875 |
| **TalkVid** | `fsfz_enja_aug` (frozen) | 7.29% | 7.46% | 11.69% | 12.71% | 34.24% | 31.86% | 0.873 |
| **TalkVid** | `fsfz_enja_noaug` (frozen) | 6.95% | 7.12% | 13.90% | 14.58% | 35.93% | 34.75% | 0.871 |

### All 5 Individual Seeds (`s0..s4`)

| Metric | Arm | `s0` | `s1` | `s2` | `s3` | `s4` |
| --- | --- | --- | --- | --- | --- | --- |
| VB2 `v_null` `ja` FRR (%) | `fsfz_enja_aug` | 14.58 | 13.89 | 12.50 | 15.97 | 11.11 |
| VB2 `v_null` `ja` FRR (%) | `fsfz_enja_noaug` | 12.50 | 14.58 | 12.50 | 15.28 | 11.11 |
| VB2 `v_crf34` `ja` FRR (%) | `fsfz_enja_aug` | 29.17 | 25.00 | 29.86 | 32.64 | 18.06 |
| VB2 `v_crf34` `ja` FRR (%) | `fsfz_enja_noaug` | 23.61 | 31.94 | 27.78 | 27.78 | 19.44 |
| TalkVid `v_null` `en` ±5f AUC | `fsfz_enja_aug` | 0.887 | 0.898 | 0.878 | 0.880 | 0.891 |
| TalkVid `v_null` `en` ±5f AUC | `fsfz_enja_noaug` | 0.889 | 0.890 | 0.869 | 0.880 | 0.886 |

---

## 4. Normalisation Alone (`delta_cos - stock_syncnet`, `B = 2000`)

Replacing L2 distance on raw SyncNet embeddings with parameter-free cosine on mean-centered (`Delta-RMS`) clip embeddings reduces Japanese FRR significantly across degraded conditions with zero loss (slight gain on mouth occlusion) in ±5-frame hard-shift discrimination:

| Dataset | Condition | `delta_cos` FRR (`ja`) | `stock_syncnet` FRR (`ja`) | FRR Diff `[95% CI]` | Calibration Excess Diff `[95% CI]` | ±5f AUC Diff `[95% CI]` |
| --- | --- | --- | --- | --- | --- | --- |
| **TalkVid** | `v_null` | 4.24% | 4.24% | +0.00 pp `[-2.54, +2.48]` | +0.00 pp `[+0.00, +0.00]` | +0.00 `[+0.00, +0.01]` |
| **TalkVid** | `v_fps8` | 9.32% | 11.86% | -2.54 pp `[-5.88, +0.00]` | -1.69 pp `[-5.26, +4.07]` | -0.00 `[-0.01, +0.00]` |
| **TalkVid** | `v_crf34` | 7.63% | 14.41% | **-6.78 pp** `[-10.26, -1.57]` | -2.54 pp `[-6.14, +4.17]` | +0.00 `[-0.00, +0.01]` |
| **TalkVid** | `v_crf40` | 22.03% | 35.59% | **-13.56 pp** `[-21.24, -6.36]` | -6.78 pp `[-14.88, +1.75]` | +0.00 `[-0.01, +0.01]` |
| **TalkVid** | `v_occ75` | 16.10% | 35.59% | **-19.49 pp** `[-25.40, -10.08]` | -0.85 pp `[-5.22, +6.45]` | **+0.02** `[+0.01, +0.03]` |
| **VB2 Dev** | `v_null` | 10.42% | 13.89% | **-3.47 pp** `[-7.64, -0.68]` | +0.00 pp `[-4.76, +2.07]` | +0.00 `[-0.00, +0.01]` |
| **VB2 Dev** | `v_fps8` | 15.28% | 27.78% | **-12.50 pp** `[-21.43, -6.16]` | -4.86 pp `[-13.99, +1.37]` | +0.01 `[-0.00, +0.02]` |
| **VB2 Dev** | `v_crf34` | 15.28% | 25.00% | **-9.72 pp** `[-16.55, -4.69]` | -2.78 pp `[-7.59, +0.70]` | +0.01 `[-0.00, +0.02]` |
| **VB2 Dev** | `v_occ75` | 15.28% | 29.86% | **-14.58 pp** `[-22.54, -6.90]` | -5.56 pp `[-12.33, +0.70]` | **+0.02** `[+0.01, +0.03]` |
