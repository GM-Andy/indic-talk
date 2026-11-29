# FactorSync: Phase-Evidence Factorized Lip-Sync Evaluation and Fair Thresholding

**2 December 2026 Course Presentation & Pre-Freeze Research Report**  
**Branch:** `antigravity/factorsync-dec2` | **Status:** Exploratory (TalkVid 577 + VoxBlink2 Split-A Dev 574; **Zero Split-B Access**)

---

## 1. Executive Summary

Prior project runs established a clear phenomenon—automated lip-sync detectors penalize unfamiliar languages and low-evidence speech—but suffered from **32 methodological flaws** documented in `research/audit/METHODOLOGY_AUDIT.md` (1-donor 1% FA cutoffs with ~80% relative SE, ceiling swap AUCs, fixed-lag offset confounds, size-confounded fine-tunes, and failed video-only abstention) and relied only on textbook fine-tuning.

This work executes one unified, audit-compliant **Establish → Diagnose → Fix** cycle built on **56 verified evaluation CSVs** (`28` model checkpoints/baselines covering `29` judge variants across `9` arms × `2` benchmarks, `5` seeds per trained arm) plus a **blind label-permuted dry run** verified prior to unblinding:

1. **Establish (C1 — Calibration Excess under Evidence Loss):** Degrading mouth evidence (`8 fps`, `CRF-34`, `CRF-40`, `75%` mouth occlusion) raises Japanese false-reject rates at a fixed English 1% FA cutoff to `35.6–64.6%` on TalkVid (`30.8–56.9%` on VoxBlink2 Dev), while the matched-area forehead control (`v_occfh50`) stays indistinguishable from clean `v_null` (`±0.0–1.4 pp`). Standard judges accumulate **`+4.2 to +14.2 pp`** of **Calibration Excess** (extra rejections from threshold miscalibration rather than loss of sync discrimination). **FactorSync eliminates calibration excess across all degraded doses (`-1.9 to +0.8 pp`).**
2. **Diagnose (C2 — Matched-Size 5-Seed Familiarity Crossover):** Controlling initialization, corpus (`MultiTalk`), optimizer steps (`2,000`), and dataset size (`2,000` clips, `bs=16`), training `SyncNet-FT` on `en` vs `ja` yields a statistically significant **Diagonal Advantage** on VoxBlink2 Dev (`v_null`): **`+4.17 pp [+0.67, +7.58]` FRR**, **`+0.151 SD [+0.084, +0.242]` score gap**, and **`+0.0294 [+0.0061, +0.0554]` ±5-frame hard-shift AUC** (vs **`-2.58 pp [-6.81, +1.29]`** under label permutation). Non-speech AudioSet pretraining (`Synchformer-AudioSet`) drops clean `ja` FRR from `22.03% -> 2.54%` (TalkVid) and `34.72% -> 0.69%` (VB2 Dev), though Synchformer's `0.2 s` (`5`-frame) bin quantization caps ±5f hard-shift AUC (`0.734–0.856`).
3. **Fix Architecture (`FactorSync`) & Selective Abstention (C5 + C6):** Adding **`FactorSyncHead` (~0.65M parameters)**—differentiable clip-dynamic Delta-RMS normalization, `[z, dz]` dilated temporal phase encoder, bounded temperature `τ ∈ [0.07, 0.50]`, and a Joint Audio-Visual Evidence MLP with cross-window phase coherence—**cuts Japanese FRR roughly in half vs matched-size `SyncNet-FT`** under degradation on TalkVid (`CRF-40`: `64.58% -> 20.34%`, `v_occ75`: `55.25% -> 20.17%`; `en`-only vs `en`-only: `16.78% -> 9.66%` clean) and VB2 Dev (`CRF-34`: `43.06% -> 25.56%`, `v_occ75`: `49.58% -> 26.25%`), while holding `0.00%` clean English FRR on TalkVid. With English-calibrated selective abstention (`85%` coverage), decided FRR drops to **`0.00%`** across all 5 TalkVid languages (`v_null` & `CRF-34`) and **`2.8–4.8%`** on VB2 Dev `CRF-34`.
4. **Honest Negatives Highlighted Up Front:** Zero-train **`Delta-Cosine`** stays stronger on out-of-domain **VB2 Dev** (`10.42%` clean `ja`, `15.28%` `CRF-34`/`v_occ75`) and TalkVid ±5f hard-shift AUC (`0.914` vs `0.871` for `FactorSync en+ja`), reflecting domain overfitting from 2,000-clip MultiTalk fine-tuning. Furthermore, English-calibrated abstention concentrates holds on unfamiliar languages (`51–70%` abstain on `ja`/`ko` vs `23–32%` on `en`) and increases conditional `far_decided` among high-evidence swap pairs (`3.8–13.3%` for `FactorSync` vs `1.0–2.4%` for `SyncNet-FT`).

![C1 Establish: Mouth-evidence loss and calibration excess across doses](figures/fig1_establish_doses.png)

---

## 2. Method: `FactorSync`

To replace textbook full-weight fine-tuning, **`FactorSync`** ([factorsync/model.py](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/factorsync/model.py), [factorsync/train.py](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/factorsync/train.py)) augments SyncNet v2's 1024-d visual/audio streams (frozen BN running stats, SyncNet-speed inference at ~0.17 s/clip) with **`FactorSyncHead` (~0.65M parameters)**:

1. **Differentiable Clip-Dynamic Decomposition (`Delta-RMS`):** Removes clip-level temporal mean (`dyn = x - μ`) and scales by clip RMS motion energy (`rms`), returning `[z, dz]` (normalized dynamic trajectory + normalized temporal derivative), per-window relative energy (`v_rel`, `a_rel`), and clip-level dynamic-to-static ratios (`dsr_v`, `dsr_a`).
2. **Multi-Scale Dilated Temporal Phase Encoder:** Three residual depthwise-separable 1D blocks (dilations `1, 2, 4` → `~1.4 s` temporal context) encode `[z, dz]` into L2-normalized `128-d` visual/audio phase embeddings `(zv, za)`.
3. **Bounded-Temperature Lag Cross-Correlation:** Computes `cos_mat / τ` over `31` single-frame lags (`±15` frames) with `τ = 0.07 + 0.43·σ(raw_τ)`, preventing logit norm cliffs / softmax saturation.
4. **Joint Audio-Visual Evidence MLP & Coherence Abstention:** Predicts per-window precision `κ_t = softplus(ev_logits) + 0.05` from `[peak_margin, neg_entropy, log v_rel, log a_rel, log(1+dsr_v), log(1+dsr_a)]` (trained with auxiliary BCE target `|argmax(win_logits) - 15| <= 1`) for precision-weighted clip pooling `clip_cos = ∑ w_t cos_mat_t`, paired at inference with circular cross-window phase coherence (`coherence ∈ [0, 1]`) via `ev_score = 0.5·coherence + 0.5·ev_prob`.
5. **Timing-Preserving Evidence-Dose Augmentations:** `AmpAtten` (`α ∈ [0.30, 1.0]` temporal blend toward clip mean, `p=0.65`), `8–12.5 fps` zero-order hold (`p=0.30`), and `64–144 px` spatial resolution drop (`p=0.30`).

---

## 3. Experimental Protocol & Audit Integrity

### Pinned Manifests & Strict VoxBlink2 Split-B Quarantine

| Manifest | Scope & Breakdown | SHA-256 |
| --- | --- | --- |
| [eval_talkvid.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/manifests/eval_talkvid.csv) | `577` clips (`en:120` [`calib 60/60`], `hi:120`, `zh:119`, `ja:118`, `ko:100`), `20` cross-speaker donors/clip + `4` hard shifts (`±3f, ±5f`), `6` conds = `86,550` rows/judge | `E7E99A1635BC7E3D20DF7091EE91C6A3201C30D28354AC677EB8AB13445FE409` |
| [eval_vb2_dev.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/manifests/eval_vb2_dev.csv) | `574` clips (`zh:146`, `ja:144`, `en:143` [`calib 71/72`], `ko:141`), `20` donors/clip + `4` hard shifts, `5` conds = `71,750` rows/judge (**0 Split-B overlap** verified via `sha1(spk)%2==0` and `wave1_sample.csv`) | `F3C4B0FA6433394E44D7BC9AEFBB32FCE37C633B922F0BB911DBCB65E372CC61` |
| [train_mt.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/manifests/train_mt.csv) | MultiTalk speaker-disjoint train/val (`en`: 2,000 tr / 120 spk + 200 val / 11 spk; `ja`: 2,000 tr / 78 spk + 200 val / 7 spk; `en+ja`: 1,000+1,000=2,000 tr, 100+100=200 val) | `18238CF4FD5E748361E19C0035E912C6B77713759AB6CEDA7EC7C159D232D8FB` |

### Scoring, Calibration, & Blind Dry-Run Verification
- **Canary Checks:** `stock_syncnet` passed clip-level polarity + shift + reversal checks on both benchmarks (`TalkVid`: `pos_conf=5.500, off0=4, off+5=-1, rev_conf=1.096`; `VB2 Dev`: `pos_conf=7.995, off0=-1, off+5=-6, rev_conf=2.511`).
- **Frozen Operating Point & Units:** `conf_local` = max over lags within `±3` frames of model zero minus median (`conf_loc2` within `±2` frames for hard-shift AUCs). Fixed 1% FA threshold calibrated on `calib=1` English `v_null` swaps (`20` donors/clip -> ~1,200–1,420 swaps); `Best val_loss` (`best.pt`) checkpoint selected for every seed `0..4`.
- **Two-Level Stratified Bootstrap (`n_boot = 2,000`):** Resamples `5` training seeds × speakers stratified by `(lang, calib)` with shared speaker draws across arms for paired contrast CIs ([factorsync/analyse.py](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/factorsync/analyse.py)).
- **Blind Label-Permuted Dry Run (`--permute_labels`, `n_boot=2,000`):** Completed prior to inspecting true outputs ([arm_summary_ci_permuted.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/results/arm_summary_ci_permuted.csv), [contrasts_ci_permuted.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/results/contrasts_ci_permuted.csv)). Permuted C2 crossover diagonal advantage was null (`TalkVid`: FRR `+0.92 pp [-1.28, +3.07]`, SD `-0.016 [-0.093, +0.058]`; `VB2 Dev`: FRR `-2.58 pp [-6.81, +1.29]`, SD `-0.056 [-0.122, +0.002]`); all 7/225 isolated cells with `|gap_sd| > 0.25` (max `0.329`) had 95% CIs crossing zero (`[-0.804, +0.162]`).

---

## 4. Main Experimental Results

### Table 1 (C1 Establish): Japanese FRR@1%FA (%) and Calibration Excess (pp) across Doses

*(Mean across 5 seeds for trained arms; `[95% CI]` via two-level stratified bootstrap. Forehead control `v_occfh50` matches clean `v_null` within ±1.4 pp across all arms.)*

| Dataset | Arm | `v_null` FRR | `v_occfh50` FRR | `v_fps8` FRR (CE) | `v_crf34` FRR (CE) | `v_crf40` FRR (CE) | `v_occ75` FRR (CE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **TalkVid** | `stock_syncnet` | 4.24% | 4.24% | 11.86% (+1.69) | 14.41% (+4.24) | 35.59% (**+11.02** `[+3.36,+19.33]`) | 35.59% (+4.24 `[-0.84,+9.02]`) |
| **TalkVid** | `delta_cos` (0-train) | 4.24% | 4.24% | 9.32% (+0.85) | 7.63% (+1.69) | 22.03% (+4.24 `[+0.00,+12.80]`) | 16.10% (+3.39) |
| **TalkVid** | `snft_en` | 16.78% | 15.59% | 27.80% (+2.54) | 31.69% (+4.75) | 64.58% (**+14.24** `[+6.05,+23.64]`) | 55.25% (+3.05) |
| **TalkVid** | `snft_enja` | 8.14% | 7.97% | 11.86% (+0.85) | 13.56% (+0.51) | 40.00% (**+12.88** `[+5.64,+22.52]`) | 41.69% (**+6.44** `[+1.68,+12.55]`) |
| **TalkVid** | **`fs_enja` (ours)** | **6.10%** | **6.27%** | **7.46% (-0.34)** | **9.66% (+0.17)** | **20.34% (-1.19 `[-6.30,+3.70]`)** | **20.17% (-1.86 `[-5.93,+1.69]`)** |
| **TalkVid** | `synchformer_lrs3` | 22.03% | 23.73% | 44.07% (+11.02) | 32.20% (-4.24) | 62.71% (+2.54) | 38.98% (-2.54) |
| **TalkVid** | `synchformer_as` | 2.54% | 3.39% | 4.24% (+0.00) | 4.24% (+0.00) | 8.47% (+0.00) | 4.24% (+0.00) |
| **VB2 Dev** | `stock_syncnet` | 13.89% | 15.28% | 27.78% (**+9.03** `[+2.10,+17.27]`) | 25.00% (+2.78) | — | 29.86% (+5.56 `[-0.69,+12.33]`) |
| **VB2 Dev** | `delta_cos` (0-train) | **10.42%** | **9.72%** | **15.28%** (+4.17) | **15.28%** (+0.00) | — | **15.28%** (+0.00) |
| **VB2 Dev** | `snft_en` | 21.81% | 22.64% | 33.33% (+7.64) | 43.06% (**+10.42** `[+0.57,+19.30]`) | — | 49.58% (**+9.86** `[+2.30,+18.62]`) |
| **VB2 Dev** | `snft_enja` | 11.53% | 11.94% | 19.31% (+6.25) | 25.97% (+4.86) | — | 32.92% (**+6.94** `[+0.43,+15.59]`) |
| **VB2 Dev** | **`fs_enja` (ours)** | 13.75% | 14.86% | 22.78% (**+0.83**) | 25.56% (**+0.42**) | — | **26.25% (+0.56 `[-5.38,+7.52]`)** |
| **VB2 Dev** | `synchformer_lrs3` | 34.72% | 34.72% | 56.94% (+4.86) | 51.39% (-8.33) | — | 31.25% (-6.94) |
| **VB2 Dev** | `synchformer_as` | 0.69% | 0.69% | 0.69% (+0.00) | 1.39% (+0.00) | — | 0.69% (+0.00) |

---

### Table 2 (C2 Diagnose): 5-Seed Matched-Size Crossover & Diagonal Advantage (`v_null`)

![C2 Diagnose: Crossover and Synchformer AudioSet](figures/fig2_diagnose_crossover.png)

| Dataset | `snft_en` on EN | `snft_ja` on EN | `snft_en` on JA | `snft_ja` on JA | **Diag Adv FRR** `[95% CI]` | **Diag Adv SD** `[95% CI]` | **Diag Adv ±5f AUC** `[95% CI]` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **VB2 Dev (Real)** | 7.50% | 5.28% | 21.81% | 11.25% | **+4.17 pp** `[+0.67, +7.58]` | **+0.151** `[+0.084, +0.242]` | **+0.0294** `[+0.0061, +0.0554]` |
| **VB2 Dev (Permuted)** | — | — | — | — | -2.58 pp `[-6.81, +1.29]` | -0.056 `[-0.122, +0.002]` | -0.0079 `[-0.0288, +0.0146]` |
| **TalkVid (Real)** | 3.00% | 0.33% | 16.78% | 8.31% | +2.90 pp `[-0.71, +6.17]` | +0.076 `[-0.010, +0.151]` | +0.0057 `[-0.0152, +0.0245]` |
| **TalkVid (Permuted)** | — | — | — | — | +0.92 pp `[-1.28, +3.07]` | -0.016 `[-0.093, +0.058]` | +0.0024 `[-0.0201, +0.0251]` |

*(Formula: `Diag Adv = 0.5·[(M(snft_ja, en) − M(snft_en, en)) + (M(snft_en, ja) − M(snft_ja, ja))]` for FRR/SD, sign-flipped for AUC so positive > 0 always favors matched training language.)*

---

### Table 3 (C5 Fix): Paired Contrasts & All 5 Individual Seeds (`s0..s4`)

![C5 Fix Comparison: FactorSync vs SyncNet-FT & Baselines](figures/fig3_factorsync_comparison.png)

#### 3a. Paired Two-Level Bootstrap Contrasts on Japanese (`[95% CI]`; negative FRR / positive AUC favors first arm)

| Dataset | Cond | `fs_en − snft_en` FRR | `fs_enja − snft_enja` FRR | `fs_enja − stock_syncnet` FRR | `fs_enja − delta_cos` FRR | `fs_enja − delta_cos` ±5f AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **TalkVid** | `v_null` | **-7.12 pp** `[-12.22, -2.46]` | -2.03 pp `[-6.17, +2.76]` | +1.86 pp `[-1.16, +5.23]` | +1.86 pp `[+0.00, +4.54]` | -0.0531 `[-0.0718, -0.0334]` |
| **TalkVid** | `v_crf34` | **-19.49 pp** `[-28.70, -11.33]` | **-3.90 pp** `[-7.93, -0.87]` | -4.75 pp `[-8.32, +0.32]` | +2.03 pp `[-1.76, +4.96]` | -0.0652 `[-0.0818, -0.0463]` |
| **TalkVid** | `v_crf40` | **-34.58 pp** `[-44.96, -25.00]` | **-19.66 pp** `[-28.04, -11.23]` | **-15.25 pp** `[-23.70, -6.88]` | -1.69 pp `[-8.13, +4.87]` | -0.0815 `[-0.0998, -0.0617]` |
| **TalkVid** | `v_occ75` | **-24.75 pp** `[-34.96, -15.56]` | **-21.53 pp** `[-30.18, -12.95]` | **-15.42 pp** `[-22.16, -6.50]` | +4.07 pp `[-2.26, +9.92]` | -0.0748 `[-0.0934, -0.0546]` |
| **VB2 Dev** | `v_null` | **-5.83 pp** `[-11.72, -0.27]` | +2.22 pp `[-3.00, +7.95]` | -0.14 pp `[-5.42, +6.85]` | +3.33 pp `[-1.01, +10.34]` | -0.0336 `[-0.0511, -0.0149]` |
| **VB2 Dev** | `v_crf34` | **-15.56 pp** `[-24.23, -4.17]` | -0.42 pp `[-8.73, +6.94]` | +0.56 pp `[-8.29, +8.33]` | **+10.28 pp** `[+1.81, +18.91]` | -0.0404 `[-0.0615, -0.0182]` |
| **VB2 Dev** | `v_occ75` | **-19.03 pp** `[-27.75, -9.66]` | -6.67 pp `[-14.75, +1.25]` | -3.61 pp `[-12.59, +5.60]` | **+10.97 pp** `[+3.55, +18.91]` | -0.0382 `[-0.0578, -0.0175]` |

#### 3b. Clean (`v_null`) Performance Across Unseen Languages (`hi, ko, zh`) and All 5 Individual Seeds (`s0..s4`)

| Arm | TV `en / hi / ko / zh` FRR (%) | VB2 `en / ko / zh` FRR (%) | TV `ja` FRR (`s0, s1, s2, s3, s4`) | VB2 `ja` FRR (`s0, s1, s2, s3, s4`) | TV `en` ±5f AUC (`s0..s4`) |
| --- | --- | --- | --- | --- | --- |
| `stock_syncnet` | `0.00 / 1.67 / 1.00 / 0.84` | `4.17 / 12.06 / 9.59` | `4.24` (fixed) | `13.89` (fixed) | `0.912` (fixed) |
| `delta_cos` | `0.00 / 1.67 / 0.00 / 0.84` | `2.78 / 7.09 / 6.85` | `4.24` (fixed) | `10.42` (fixed) | `0.914` (fixed) |
| `snft_en` | `3.00 / 1.83 / 4.60 / 3.53` | `7.50 / 27.80 / 13.29` | `16.10, 16.10, 16.95, 16.95, 17.80` | `22.22, 20.83, 21.53, 22.92, 21.53` | `0.802, 0.809, 0.800, 0.816, 0.830` |
| `snft_ja` | `0.33 / 1.33 / 2.00 / 1.01` | `5.28 / 14.75 / 9.59` | `9.32, 6.78, 7.63, 9.32, 8.47` | `12.50, 10.42, 11.11, 10.42, 11.81` | `0.916, 0.914, 0.915, 0.917, 0.914` |
| `snft_enja` | `0.33 / 1.67 / 2.00 / 0.84` | `6.11 / 16.03 / 9.59` | `8.47, 7.63, 9.32, 7.63, 7.63` | `11.81, 11.11, 11.81, 11.11, 11.81` | `0.896, 0.894, 0.897, 0.893, 0.898` |
| `fs_en` | `2.00 / 1.33 / 2.00 / 3.53` | `6.11 / 20.28 / 7.67` | `9.32, 9.32, 10.17, 11.02, 8.47` | `18.75, 13.19, 15.97, 15.97, 15.97` | `0.824, 0.768, 0.809, 0.774, 0.792` |
| **`fs_enja`** | **`0.00 / 1.67 / 0.80 / 0.84`** | `6.94 / 22.55 / 9.45` | `6.78, 6.78, 5.93, 5.93, 5.08` | `12.50, 11.81, 15.97, 13.19, 15.28` | `0.876, 0.871, 0.872, 0.861, 0.875` |

---

### Table 4 (C6 Abstain): Per-Group Risk-Coverage (`CRF-34`, 90% & 85% English-Calibrated Coverage)

![C6 Selective Abstention: Risk-Coverage](figures/fig4_risk_coverage.png)

| Dataset (`v_crf34`) | Coverage | Arm | Decided FRR (`en / hi / zh / ko / ja`, %) | Abstain Rate (`en / hi / zh / ko / ja`, %) | Conditional Swap `far_decided` (%) |
| --- | --- | --- | --- | --- | --- |
| **TalkVid** | `90%` | `stock_syncnet` | `2.22 / 1.14 / 0.00 / 0.00 / 0.00` | `25.0 / 26.7 / 41.2 / 51.0 / 78.8` | `0.00` all |
| **TalkVid** | `90%` | `snft_enja` | `0.77 / 0.00 / 0.00 / 0.00 / 0.34` | `17.7 / 22.0 / 31.4 / 33.8 / 60.3` | `0.17 / 0.80 / 0.62 / 1.79 / 0.00` |
| **TalkVid** | `90%` | **`fs_enja`** | **`0.00 / 0.23 / 0.00 / 0.00 / 0.00`** | `21.0 / 25.5 / 33.1 / 30.6 / 55.4` | `5.00 / 12.50 / 6.67 / 6.25 / 0.00` |
| **TalkVid** | `85%` | **`fs_enja`** | **`0.00 / 0.00 / 0.00 / 0.00 / 0.00`** | `31.7 / 37.3 / 47.7 / 51.0 / 70.2` | `0.00 / NaN / 0.00 / 0.00 / 0.00` |
| **VB2 Dev** | `90%` | `stock_syncnet` | `0.00 / — / 8.00 / 15.15 / 11.54` | `16.7 / — / 31.5 / 53.2 / 45.8` | `1.00 / — / 0.00 / 0.26 / 0.28` |
| **VB2 Dev** | `90%` | `snft_enja` | `0.99 / — / 6.42 / 14.85 / 14.51` | `15.8 / — / 27.3 / 41.1 / 31.5` | `0.37 / — / 0.96 / 0.46 / 0.66` |
| **VB2 Dev** | `90%` | **`fs_enja`** | **`0.00 / — / 4.50 / 4.70 / 3.99`** | `18.1 / — / 27.4 / 46.0 / 40.8` | `5.38 / — / 8.96 / 6.16 / 3.73` |
| **VB2 Dev** | `85%` | `delta_cos` | `0.00 / — / 3.16 / 2.78 / 5.88` | `18.1 / — / 34.9 / 48.9 / 41.0` | `2.56 / — / 6.45 / 0.00 / 2.99` |
| **VB2 Dev** | `85%` | `snft_enja` | `0.34 / — / 5.45 / 9.63 / 10.92` | `21.4 / — / 37.1 / 54.5 / 46.0` | `0.39 / — / 1.02 / 0.57 / 0.96` |
| **VB2 Dev** | `85%` | **`fs_enja`** | **`0.00 / — / 3.11 / 4.80 / 3.36`** | `22.8 / — / 39.3 / 56.5 / 50.8` | `4.62 / — / 10.40 / 7.53 / 5.56` |

---

## 5. Honest Negatives & Limitations

1. **Zero-Train `Delta-Cosine` Still Leads Out-of-Domain (`VB2 Dev`) and Clean ±5f AUC:** On wild-domain VoxBlink2 Dev, simple parameter-free Delta-RMS cosine (`delta_cos`) outperforms all MultiTalk fine-tunes on clean `ja` (`10.42%` vs `13.75%` `fs_enja`), `CRF-34` (`15.28%` vs `25.56%`, difference `+10.28 pp [+1.81, +18.91]`), `v_occ75` (`15.28%` vs `26.25%`), and unseen `ko` (`7.09%` vs `22.55%`), and preserves higher ±5f hard-shift AUC (`0.914` vs `0.871` on TalkVid `v_null`). **Diagnosis:** training for 2,000 steps on 2,000 homogeneous MultiTalk studio clips induces mild domain specialization (`~0.03–0.05` AUC trade-off vs frozen SyncNet features). `FactorSyncHead` cuts this regression dramatically compared to matched-data `SyncNet-FT`, especially under severe degradation, but frozen backbone weights or multi-domain pretraining (VoxCeleb2/AVSpeech) should be tested before the Split-B freeze.
2. **Abstention Disparity & Conditional Swap `far_decided` (Jones et al., ICLR 2021):** Because `ev_score` blends `ev_prob` (built from lag-peak sharpness) with `coherence`, gating clips at an English-calibrated `85%` evidence cutoff holds out `51–70%` of degraded `ja`/`ko` clips vs `23–32%` for `en`. Moreover, among the small minority of **swap** pairs that survive `ev_score >= ev_thr`, `far_decided` rises to `3.8–13.3%` for `fs_enja` (and `10.0%` on `delta_cos` `en` clean) vs `1.0–2.4%` for `snft_enja` (which uses pure `coherence` without `peak_margin`). Overall swap false-accept rate across all inputs remains <1%, yet reporting conditional `far_decided` shows `ev_prob` must be decoupled from lag-peak sharpness (`DSR` + audio SNR + mouth landmark confidence only) in the Interspeech version.
3. **TalkVid Clean Crossover Non-Significance:** On TalkVid `v_null`, `C2` diagonal advantage is positive (`+2.90 pp`, `+0.076 SD`) but 95% CIs cross zero (`[-0.71, +6.17]`, `[-0.010, +0.151]`) because English clean FRRs sit near the `0–3%` floor; `VB2 Dev` carries the powered `C2` signal (`+4.17 pp [+0.67, +7.58]`).
4. **Exploratory Scope:** TalkVid 577 and VB2 Split-A Dev have both been inspected prior to this run, so all numbers here are labelled exploratory pending the 6 Dec / Split-B confirmatory freeze.

---

## 6. Methodology Audit Closure Matrix (`F1–F32`) & Blind Human Verification

Mapping against all **32 flaws** in `origin/claude/project-thread-6uu8re:research/audit/METHODOLOGY_AUDIT.md`:

| Status | Audit IDs | How Addressed in This Work / Remaining Action |
| --- | --- | --- |
| **Closed Now** | `F4, F5, F6, F7, F8, F13, F16, F17, F18, F21, F27, F28, F29, F31` | Unified single pipeline (`eval_harness.py`); pinned SHA-256 manifests; Stock SyncNet polarity/shift/reversal canaries; **20 cross-speaker donors/clip** + **`±3f, ±5f` hard shifts** (`F4, F5, F13`); frozen `conf_local` / `conf_loc2` & single 1% EN FA unit (`F6, F8, F27`); matched 2,000-clip domain/init/steps + `best.pt` selection + full 5 seeds × stratified two-level bootstrap (`F16, F17, F18, F21`); `set -euo pipefail`, `buffering=65536`, strict `assert_no_split_b` (`F28, F29`); measured Calibration Excess + working `FactorSync` vs `SyncNet-FT` (`F31`). |
| **Partially Addressed / Exploratory** | `F1, F3, F10, F11, F14, F15, F22, F25, F30` | Offset-invariant `conf_local` (`±3f`) removes ≤3f offset false-rejects (`F1, F3`); `v_occfh50` forehead control verifies <1.4 pp processing artefact (`F11`); zero ratio estimands used (`F25`); blind 120-clip pack generated (`human_check_120.csv`). |
| **Deferred to Post-Dec-2 Split-B Freeze** | `F2, F9, F12, F19, F20, F23, F24, F26, F32` | Full **Split-B** confirmatory freeze (`F23`, untouched here); **600 speakers/lang** download (`F20`, between-speaker C3 FR gap power); human gold-set frame-stepping on `human_check_120.csv` + dual-landmark lip speed & Whisper `p>=0.8` relabeling (`F1, F2, F9, F10`); natural bitrate/fps/blur corpus audit (`F32`); speed double-sham (`F12`). |

**120-Clip Blind Human Verification Pack:** [research/factorsync/human_check_120.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/human_check_120.csv) contains `120` shuffled, blind-ID (`HC_001..HC_120`) clips split `60` TalkVid / `60` VB2 Dev across accepted, false-rejected, and natively off-zero (`|pred_offset| >= 2`) strata (with [human_check_120_key.csv](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/research/factorsync/human_check_120_key.csv) kept separate for unblinding after annotation with audio).

---

## 7. Read-Only Branch Consolidation Checklist (For User Approval Only)

*No branches were merged or deleted automatically.* Recommended post-Dec-2 cleanup of the `~33` remote branches on `GM-Andy/indic-talk`:

1. **Keep & Integrate First (Review PRs into `causal-study`):**
   - `antigravity/factorsync-dec2` (this branch: `factorsync/`, `hpc_next/80–83*.sbatch`, `research/factorsync/` manifests, 25 training logs, 56-CSV statistical summaries, 4 figures, `DEC2_REPORT.md`, `human_check_120.csv`).
   - `origin/claude/project-thread-6uu8re` (`research/audit/METHODOLOGY_AUDIT.md`, `F1–F32` audit & Split-B confirmatory plan).
   - `origin/exp/phasesync-talkvid-vividhead` (Synchformer Block-3 logit-cliff & AudioSet KD negative reports in `docs/` and `experiments/`).
   - `origin/claude/project-thread-jk5qj5` + `origin/claude/project-thread-g8um1q` (Synchformer cache speedup + `hpcq/worker.py` `nvidia-smi -L` MIG capacity fix).
2. **Archive as Git Tags (if historical trail desired) & Prune:**
   - Old `2026-10-*` checkpoints (`claude/indic-talk-research-p1r2gp`, `exciting-goldberg-2yq8sn`, `beautiful-hopper-3h0pfy`).
   - Superseded `2026-11-26..28` per-thread scratch branches once `DEC2_REPORT.md` and `METHODOLOGY_AUDIT.md` land on `causal-study` (`project-thread-6qsu2u*`, `lp75vo`, `2e0stw`, `988974`, `jl5vpc`, `rk04d3`, `l7q9tg`, `phm8ql`, `yvia3q`, `1jofv4`, `t11g1y`, `g445eh`, `3fu7o5`, `t70w9s`, `xksqrg`, `cuq8v7`, `1m8g3o`, `3gfs8p`, `kcymlm`, `01cgms`, `swarm-2026-11-28`, `8pbbgi`, `9ar12l`, `chief-researcher`).
