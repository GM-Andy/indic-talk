# Preregistration ArticSync-ACV Confirmatory Protocol (Locked Before Training and Split-B1 Evaluation)

Timestamp: 2026-11-30 02:43 IST. Locked prior to running `ArticSync-ACV` / `ArticSync-ACV-FT` training on HPC and prior to any Split-B1 evaluation. (Supersedes the Phase-2 `DualGate` / `SoftFloorEvNorm` design cancelled in SLURM job `18428` after component ablation analysis.)

## 1. Lockbox and Split Hygiene

1. Split-B2 lockbox: Every VoxBlink2 speaker with `sha1(raw_speaker_id) % 4 == 3` (`~1,720` clips across EN, HI, JA, KO, ZH, UR) remains 100% quarantined (`assert_no_split_b2`).
2. Split-A training (`train_split_a.csv`): `6,378` clips (`1,277` speakers: `3,087` JA, `2,435` EN, `856` HI) with `sha1 % 2 == 0` strictly disjoint from `eval_vb2_dev.csv` and `test_bilingual_b1.csv`. Zero `KO, ZH, UR, ES, PT, RU, AR, FR` training clips.
3. Validation sets (`eval_talkvid.csv` `577` clips / `419` speakers; `eval_vb2_dev.csv` `574` clips / `300` speakers): used solely to verify component gains (`ACV` vs `BiEncoder-1D` vs `CCA`, `ACV-FT` vs frozen `ACV`, `delta_in=1` vs `2`) and freeze checkpoints prior to Split-B1 evaluation.

## 2. Locked Model Suite and Component Ladder

1. `ArticSync-CCA`: Closed-form regularised CPU CCA (`reg=0.05`, `d=128`) fit on Split-A clean English MultiVSR+MMS features (`1.9s`). Frozen-backbone linear floor.
2. `BiEncoder-1D`: Standard 1D dot-product neural baseline (`256`-d shared space, uniform mean temporal pooling, scalar `scale_clip` and `tau_null`). Isolates 2D cost-volume + structured head contribution.
3. `ArticSync-ACV`: Multi-Head Articulatory Cost Volume (`H=16` subspaces x `31` discrete `40 ms` lags), Lag-Equivariant 2D Cost-Volume Deconvolution (`ACVDeconvBlock2D` x 3), Cross-Modal Peak-Confidence Temporal Pooling, Cross-Lag Self-Attention, and 32-state Lag-or-Null Posterior with 2D-Texture Null MLP (`delta_in=1, delta_out=3`; `Wide` tests `delta_in=2, delta_out=4`).
4. Component ablations of `ArticSync-ACV`:
   - `ArticSync-ACV-NoDeconv`: `1x1` projection without 2D `(time, lag)` deconvolution blocks.
   - `ArticSync-ACV-NoPeakPool`: uniform temporal mean instead of Cross-Modal Peak-Confidence Pooling.
   - `ArticSync-ACV-NoNullHead`: scalar null bias instead of 2D-texture Null MLP.
   - `ArticSync-ACV-NoAug`: identical architecture trained with zero feature/pixel degradation (`use_aug=False`).
   - `ArticSync-ACV-EN`: trained on English Split-A only.
   - `ArticSync-ACV-ENJA`: trained on EN+JA Split-A only (Hindi unseen).
   - `ArticSync-ACV-Lite`: single MultiVSR visual stream (no VTP).
5. `ArticSync-ACV-FT` and `ArticSync-ACV-FT-NoAug`: Joint end-to-end LoRA adaptation (`r=16`, `~2.65M` params) of all 12 Transformer layers in `MultiVSR` directly on raw cached `VTP` `[B, T, 512]` jointly with `ACVHead`.

## 3. Fair Evaluation Protocol and Pre-Committed Endpoints

1. Fair baseline scoring: Score `Synchformer-AS` and `Synchformer-LRS3` strictly by `p(offset = 0)` (`softmax[zero_cls]`), and score all baselines with `shift_aware` off-peak-penalized distance/probability.
2. Primary confirmatory metric on held-out sets (`test_vb2_split_b1.csv` `1,816` clips / `965` speakers; `test_zeroshot_6lang.csv` `733` clips / `612` speakers):
   - Matched-FAR `mfrr_swap_1pct`: Pooled and per-language FRR at exact `1.0%` held-out English swap FAR.
   - Matched-FAR `mfrr_sh5_1pct`: Pooled and per-language FRR at exact `1.0%` held-out `±5f` shift FAR.
   - `msh5_fa_at_1pct_swap`: `±5f` shift false-accept rate at exact `1.0%` held-out EN swap FAR.
   - Primary compression dose: `v_crf34` (unseen by pixel/feature augmentations).
3. Secondary adversarial endpoints:
   - Bilingual causal delta (`test_bilingual_b1.csv`, `501` clips across `131` speakers speaking EN and HI/JA/KO/ZH).
   - Real vs LatentSync 1.6 dubbed detection AUROC (`240` clips across EN, HI, JA).
   - Relative temporal offset tracking (`±1f` accuracy and MAE in ms across `0, ±3f, ±5f`).
4. Statistical reporting: `B=1,000` speaker-clustered paired bootstrap 95% CIs on `mfrr_swap_1pct`, `mfrr_sh5_1pct`, `frr_swap_pooled`, and `auc_sh5`, plus per-seed min/max/std across all 3 seeds and permuted language-label negative control.

## 4. Dev-Phase Addendum (2026-11-30 07:55 IST, Locked Prior to Re-Evaluation and Split-B1 Holdout)

1. During dev inspection (`leaderboard_dev.csv`), we identified an unnormalized hypothesis-count bias (`+\log(24) \approx +3.18` nats toward the 24 off-zero lags over the single `NULL` identity state) inside `bayesian_posterior_log_odds`, alongside dataset-wide muxing offsets (`-1.6f` on TalkVid, `+1.2f` on VB2 Dev) falling at `|d|=2` frames (`80 ms`, within ITU-R BT.1359 lip-sync broadcast tolerance).
2. Prior to running any Split-B1 confirmatory evaluation, we lock the **Prior-Balanced LogMeanExp Bayesian Log-Odds**:
   $$\log \bar{L}_{\text{in}} = \operatorname{logsumexp}_{|d| \le 2}(L_d) - \log K_{\text{in}}, \quad \log \bar{L}_{\text{shift}} = \operatorname{logsumexp}_{|d| \ge 4}(L_d) - \log K_{\text{out}}, \quad S_{\text{sync}} = \log \bar{L}_{\text{in}} - \operatorname{logaddexp}(\log \bar{L}_{\text{shift}}, L_{\text{null}})$$
   applied uniformly across all evaluated models (`delta_in=2, delta_out=4`), and configure `ArticSync-ACV-FT-NoAug` and `ArticSync-ACV-FT` with `(delta_in=2, delta_out=4)`.

## 5. Dev Selection Freeze (2026-11-30 09:00 IST, Locked Prior to Split-B1 Holdout Evaluation)

1. Strictly on TalkVid + VB2 Dev (`leaderboard_dev.csv`), single-stream `ArticSync-ACV-Lite` (`use_vtp=False`, `MultiVSR -> ACV-Net`) outperformed dual-stream `ArticSync-ACV` (`use_vtp=True`) across all 9/9 conditions (`4.04%` clean, `6.43%` CRF34, `4.77%` fps8, `4.37%` occ75 on VB2 Dev; `1.42%` clean, `2.58%` CRF34 on TalkVid).
2. We therefore freeze `ArticSync-ACV-Lite` as the frozen-backbone flagship and configure `ArticSync-ACV-FT` / `ArticSync-ACV-FT-NoAug` with `use_vtp=False` (`MultiVSRLoRAEncoder -> ACV-Net`), still strictly prior to any Split-B1 confirmatory evaluation.
3. **Dev LoRA Outcome (2026-11-30 19:57 IST, Prior to Split-B1 Holdout Evaluation):** Evaluating the newly trained 3-seed `ArticSync-ACV-FT` and `ArticSync-ACV-FT-NoAug` checkpoints on dev confirmed a clear identity-vs-shift tradeoff: end-to-end LoRA inside `MultiVSR` lowered `TalkVid` clean swap FRR (`0.84%` / `0.45%`, `0.9996` Swap AUROC) but degraded `±5f` shift AUROC (`0.860 -> 0.768` on `TalkVid`, `0.910 -> 0.673` on `VB2 Dev`), `VB2 Dev` `CRF-34` FRR (`6.43% -> 10.80%`), and `±1f` offset accuracy (`99.0% -> 95.0%`). Therefore, frozen-encoder `ArticSync-ACV-Lite` remains our locked primary flagship, and `ArticSync-ACV-FT` / `ArticSync-ACV-FT-NoAug` are retained as confirmatory ablations alongside the frozen ladder.
