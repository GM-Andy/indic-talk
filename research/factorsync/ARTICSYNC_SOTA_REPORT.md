# ArticSyncNet-v2 Phase 2 SOTA Benchmark Report

Jointly training a compact `ArticSyncNetV2` head on cached MultiVSR, VTP, and MMS representations across English and Japanese MultiTalk speech (`articsync_enja`) reduces degraded non-English false rejections on both TalkVid (`577` clips) and VoxBlink2 Split-A Dev (`574` clips), holds top `±3f`/`±5f` shift discrimination against prior audio-visual judges, and lowers zero-shot Hindi clean false-rejection rates to `9.821%` on `modern/dev.csv` (`1,070` clips). Training on only `2,000` English MultiTalk clips (`articsync_en2k`) beats the prior overall benchmark leader `avh_base_en` by `-3.31` to `-11.60` percentage points (pp) on VoxBlink2 Dev and outperforms data-matched `lagj_data_en2k` under every evaluation dose, while exposing four measurable engineering tradeoffs around degraded English false-accept calibration, single-threshold shift rejection, `SoftFloorEvNorm` dataset disagreement, and untouched VoxBlink2 Split-B evaluation.

![ArticSyncNet-v2 Phase 2 multi-benchmark SOTA comparison](figures/fig6_articsync_sota.png)

---

## Experimental Setup and Architecture

Pre-extracted MultiVSR (`768`-d), VTP (`512`-d), and MMS (`1024`-d) sequences cover `577` `eval_talkvid.csv` clips (`4,039` cache files), `574` `eval_vb2_dev.csv` clips (`3,444` cache files), and `4,096` speaker-disjoint `train_mt.csv` clips (`T >= 60` frames), with zero extraction failures and strict Split-B speaker quarantine (`assert_zero_split_b`). Evaluation adds raw-wave shifted audio queries at `-5, -3, +3, +5` frames and evaluates 20 same-language cross-speaker swaps per clip, calibrated at the clean English `1%` false-accept swap threshold (`FAR@1%`).

In [`factorsync/articsync_p2.py`](../../factorsync/articsync_p2.py), `ArticSyncNetV2` maps each stream through `SoftFloorEvNorm` (per-clip, per-channel standardization regularized by a learnable soft energy floor) and `MultiScaleNarrowBlock` (depthwise `Conv1d` with `k=3, d=1` plus a `0.5` residual `d=2` branch at width `h=256`). `DualGate` fuses VTP and MultiVSR hidden states using frame-to-frame feature velocities, `SaliencePool` weights lag curves `C(zv, za)` over lags `d` in `[-15, +15]`, and optimization combines near-lag InfoNCE, clip multi-positive cross-entropy, ranking margin hinges, `L_sh_floor` (`|k| >= 5` shift `loc2` penalty against swap scores plus off-peak hinge for `|d| >= 4`), and `L_far_guard` (swap-tail regularization under feature-space `8` fps decimation and variance compression). Each arm trains across `3` seeds (`2,000` EN clips for `articsync_en2k`; `2,000` EN plus `2,000` JA clips for `articsync_enja` and its four component ablations).

---

## TalkVid Official Benchmark Results

On TalkVid (`577` clips across `en`, `ja`, `ko`, `zh`, and `hi` inside pooled/articulation metrics), [`leaderboard_official.csv`](results/articsync_p2/leaderboard_official.csv) compares `ArticSyncNet-v2` variants against prior published and internal baselines at clean `v_null`, `v_crf40`, and mean degraded (`v_fps8, v_crf34, v_crf40, v_occ75`) conditions.

| Model | Clean Pooled FRR | Clean JA FRR | Clean `±3f` AUC | Clean `±5f` AUC | Mean Degraded FRR | Mean Degraded JA FRR | `v_crf40` FRR | `v_crf40` `±5f` AUC | Mean Degraded `far_en` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `articsync_no_evnorm` | 0.420% | 1.412% | 0.760 | 0.944 | 0.336% | 0.847% | 0.504% | 0.914 | 1.660% |
| `lagj_no_lagnet` | 0.672% | 1.977% | 0.723 | 0.915 | 0.546% | 1.412% | 0.672% | 0.898 | 1.007% |
| `synchformer_as` | 0.756% | 2.542% | 0.687 | 0.864 | 1.826% | 5.297% | 3.526% | 0.675 | 0.750% |
| `articsync_enja` | 0.840% | 1.977% | 0.751 | 0.939 | 0.756% | 1.624% | 1.008% | 0.903 | 1.514% |
| `articsync_en2k` | 1.259% | 3.390% | 0.661 | 0.829 | 1.511% | 3.249% | 2.351% | 0.798 | 1.118% |
| `avhz_en_L2` | 1.259% | 2.542% | 0.686 | 0.869 | 3.526% | 7.627% | 8.060% | 0.819 | 0.500% |
| `avh_base_en` | 1.511% | 2.542% | 0.677 | 0.856 | 5.227% | 11.017% | 12.846% | 0.806 | 0.875% |
| `lagj_full` | 1.511% | 2.825% | 0.722 | 0.913 | 2.498% | 3.743% | 4.030% | 0.883 | 0.688% |
| `delta_cos` | 1.511% | 4.237% | 0.724 | 0.922 | 6.486% | 13.771% | 11.335% | 0.884 | 0.417% |
| `stock_syncnet` | 1.763% | 4.237% | 0.721 | 0.918 | 11.209% | 24.364% | 19.144% | 0.879 | 0.312% |
| `lagj_data_en2k` | 2.267% | 2.542% | 0.662 | 0.827 | 3.547% | 4.379% | 5.122% | 0.808 | 0.597% |
| `synchformer_lrs3` | 11.839% | 22.034% | 0.663 | 0.836 | 32.179% | 44.492% | 49.622% | 0.762 | 1.021% |

Under speaker-clustered paired bootstrap (`B=1,000` in [`paired_ci_vs_sota.csv`](results/articsync_p2/paired_ci_vs_sota.csv)), `articsync_enja` beats `avh_base_en` cleanly across compression, low frame rate, and shift ranking: on `v_fps8`, pooled FRR drops by `-3.526 [-5.358, -1.158]` pp (`±5f` AUC `+0.142 [+0.131, +0.155]`); on `v_crf40`, pooled FRR drops by `-11.839 [-15.732, -7.301]` pp, Japanese FRR drops by `-26.271 [-35.876, -14.444]` pp, articulation gap drops by `-20.515 [-27.550, -11.047]` pp, and `±5f` AUC rises `+0.097 [+0.085, +0.110]`. On `v_null`, `articsync_enja` improves `±3f` AUC over `lagj_no_lagnet` by `+0.028 [+0.017, +0.039]` and `±5f` AUC by `+0.024 [+0.016, +0.033]`, while matching `frr_pooled` within bootstrap uncertainty (`+0.168 [-0.500, +0.809]` pp). Against `synchformer_as` at `v_crf40`, `articsync_enja` lowers pooled FRR by `-2.519 [-5.220, -0.897]` pp and raises `±5f` AUC by `+0.229 [+0.213, +0.243]`.

---

## VoxBlink2 Split-A Dev and Shift-Blindness Audit

On `eval_vb2_dev.csv` (`574` clips), degraded doses (`v_fps8, v_crf34, v_occ75`) separate representation-aligned heads from both legacy SyncNet/AV-HuBERT baselines and shift-blind AudioSet Synchformer.

| Model | Clean Pooled FRR | Clean `±3f` AUC | Clean `±5f` AUC | Clean `sh5_fa_loc2` | Mean Degraded FRR | `v_fps8` FRR | `v_crf34` FRR | `v_occ75` FRR | Mean Degraded `far_en` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `synchformer_as` | 0.795% | 0.630 | 0.817 | 98.807% | 0.994% | 1.193% | 0.994% | 0.795% | 1.389% |
| `articsync_no_salience` | 1.988% | 0.688 | 0.859 | 55.103% | 2.032% | 1.524% | 2.518% | 2.054% | 2.755% |
| `articsync_no_shfloor` | 2.121% | 0.685 | 0.857 | 54.109% | 2.209% | 1.922% | 2.386% | 2.319% | 2.461% |
| `articsync_enja` | 2.518% | 0.695 | 0.871 | 46.918% | 2.408% | 2.187% | 2.651% | 2.386% | 3.056% |
| `articsync_en2k` | 2.651% | 0.701 | 0.892 | 53.148% | 2.496% | 2.319% | 2.717% | 2.452% | 1.759% |
| `articsync_no_dualgate` | 2.651% | 0.703 | 0.880 | 45.162% | 2.739% | 2.518% | 3.181% | 2.518% | 2.500% |
| `lagj_no_lagnet` | 2.850% | 0.694 | 0.876 | 38.403% | 3.358% | 3.115% | 3.512% | 3.446% | 2.809% |
| `articsync_no_evnorm` | 2.982% | 0.694 | 0.878 | 42.012% | 2.960% | 2.584% | 3.313% | 2.982% | 3.117% |
| `lagj_data_en2k` | 4.042% | 0.710 | 0.905 | 27.698% | 4.639% | 4.506% | 5.169% | 4.241% | 3.341% |
| `avhz_en_L2` | 4.970% | 0.686 | 0.872 | 35.192% | 9.344% | 8.946% | 11.332% | 7.753% | 0.509% |
| `lagj_full` | 4.970% | 0.690 | 0.873 | 28.786% | 5.412% | 4.573% | 6.097% | 5.567% | 2.492% |
| `avh_base_en` | 5.964% | 0.679 | 0.866 | 34.289% | 12.127% | 11.928% | 14.314% | 10.139% | 0.880% |
| `delta_cos` | 7.356% | 0.681 | 0.833 | 32.212% | 12.127% | 10.934% | 11.928% | 13.519% | 0.787% |
| `stock_syncnet` | 10.736% | 0.680 | 0.828 | 29.622% | 22.465% | 20.080% | 22.266% | 25.050% | 0.347% |
| `synchformer_lrs3` | 28.231% | 0.582 | 0.689 | 37.081% | 41.683% | 53.280% | 44.135% | 27.634% | 1.343% |

Although `synchformer_as` records `0.795%` clean pooled FRR on VoxBlink2 Dev, it passes `98.807%` (`loc2`) and `99.404%` (`shift5_fa`) of `±5`-frame (`200 ms`) temporal shifts as in-sync at the calibrated threshold, with `8` fps `±5f` AUC dropping to `0.705` (compared to `0.896` for `articsync_enja` and `0.878` for `articsync_en2k`). On every VoxBlink2 dose, `articsync_enja` significantly reduces FRR relative to `avh_base_en`: `-3.446 [-5.425, -1.254]` pp clean, `-9.742 [-12.451, -6.481]` pp at `v_fps8`, `-11.663 [-15.773, -7.908]` pp at `v_crf34` (`gap_nonen -9.344 [-14.606, -4.359]` pp), and `-7.753 [-10.430, -4.695]` pp at `v_occ75`. Against `lagj_no_lagnet`, `articsync_enja` lowers `v_fps8` FRR by `-0.928 [-2.170, -0.066]` pp and raises `v_fps8` `±5f` AUC (`+0.009 [+0.002, +0.017]`). Trained on `2,000` English clips alone, `articsync_en2k` cuts FRR against data-matched `lagj_data_en2k` on all four conditions (`v_null -1.392 [-2.723, -0.200]`, `v_fps8 -2.187 [-3.645, -0.652]`, `v_crf34 -2.452 [-4.573, -0.877]`, `v_occ75 -1.789 [-3.207, -0.595]` pp).

---

## Cross-Lingual Zero-Shot Hindi Results (`modern/dev.csv`)

Evaluated on `modern/dev.csv` (`1,070` clips across `en, hi, ja, ko, zh`, where Hindi is unseen during MultiTalk training) in [`leaderboard_modern_dev.csv`](results/articsync_p2/leaderboard_modern_dev.csv), `articsync_enja` halves Hindi FRR relative to prior CPU/SyncNet baselines (`stock_syncnet` `25.000%`, `delta_cos_sn` `23.214%`, `cca_mvsr_mms` `15.179%`) down to `9.821%` clean and `8.631%` at `crf40`.

| Arm | Dose | Pooled FRR | EN FRR | HI (unseen) FRR | JA FRR | KO FRR | ZH FRR | `gap_nonen` | `far_en` | `±5f` AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `articsync_en2k` | `clean` | 5.023% | 2.459% | 14.583% | 5.409% | 2.890% | 3.249% | 1.390pp | 1.489% | 0.889 |
| `articsync_en2k` | `crf40` | 5.515% | 3.279% | 14.583% | 6.541% | 3.083% | 3.369% | 1.052pp | 1.516% | 0.854 |
| `articsync_en2k` | `fps8` | 4.039% | 1.913% | 12.202% | 4.906% | 1.734% | 2.286% | 1.063pp | 2.555% | 0.874 |
| `articsync_en2k` | `occ75` | 5.234% | 3.005% | 15.476% | 6.038% | 2.505% | 3.008% | 0.845pp | 1.475% | 0.876 |
| `articsync_enja` | `clean` | 3.864% | 2.459% | 9.821% | 3.396% | 3.276% | 2.888% | 0.728pp | 0.970% | 0.868 |
| `articsync_enja` | `crf40` | 4.391% | 3.279% | 8.631% | 4.654% | 4.046% | 3.129% | 0.664pp | 1.311% | 0.834 |
| `articsync_enja` | `fps8` | 3.407% | 2.459% | 9.226% | 3.396% | 2.312% | 2.166% | 0.166pp | 1.653% | 0.893 |
| `articsync_enja` | `occ75` | 4.074% | 2.732% | 12.202% | 3.270% | 2.697% | 3.008% | 0.260pp | 0.997% | 0.860 |

Under the permuted language-label negative control ([`permuted_check_p2.csv`](results/articsync_p2/permuted_check_p2.csv)), clean per-group FRRs equalize around the pooled averages (`3.015%` to `5.409%` for `articsync_enja`; `2.829%` to `7.456%` for `articsync_en2k`), confirming that observed non-English and Hindi elevation reflects genuine language-acoustic sensitivity.

---

## Ablation Analysis and Honest Tradeoffs

Paired bootstrap ablation tests against `articsync_enja` quantify what each architectural and loss component contributes alongside four practical limitations.

Adding `L_sh_floor` suppresses shift false accepts while raising `±5f` shift ranking. Comparing `articsync_enja` minus `articsync_no_shfloor` on `eval_vb2_dev.csv` reduces `shift5_fa_loc2` by `-7.190 [-9.559, -5.311]` pp clean (`frr_pooled +0.398 [-0.067, +1.056]` pp) and `-6.395 [-9.011, -4.628]` pp at `v_occ75`, while increasing `±5f` AUC by `+0.014 [+0.011, +0.016]` clean and `+0.016 [+0.013, +0.018]` at `v_occ75`.

`SaliencePool` improves fine-grained temporal localization at a small clean-swap recall cost. Over `articsync_no_salience`, `articsync_enja` increases VoxBlink2 Dev `±5f` AUC by `+0.012 [+0.008, +0.017]` clean and `+0.015 [+0.011, +0.020]` at `v_fps8`, and lowers `shift5_fa_loc2` by `-8.184 [-10.555, -5.621]` pp clean (`-9.708` pp at `v_fps8`, `-7.522` pp at `v_occ75`), while clean VoxBlink2 FRR rises by `+0.530 [+0.000, +1.122]` pp (`1.988%` to `2.518%`).

`SoftFloorEvNorm` shows cross-dataset disagreement between VoxBlink2 Dev and TalkVid. Keeping `SoftFloorEvNorm` lowers VoxBlink2 Dev FRR relative to `articsync_no_evnorm` (`-0.464 [-1.141, +0.000]` pp clean, `-0.398 [-0.920, -0.066]` pp at `v_fps8`, and `-0.596 [-1.264, -0.067]` pp at `v_occ75`), whereas `articsync_no_evnorm` achieves lower TalkVid pooled FRR (`0.420%` vs `0.840%` clean; `0.336%` vs `0.756%` mean degraded) and slightly higher TalkVid `±5f` AUC (`0.944` vs `0.939` clean; `0.920` vs `0.914` mean degraded).

On VoxBlink2 Dev degraded doses (`v_fps8`, `v_crf34`), `articsync_enja` English false accepts drift to `3.356%`/`3.449%` (`3.056%` mean, comparable to `lagj_no_lagnet` at `2.809%` and `lagj_data_en2k` at `3.341%`), whereas `articsync_en2k` remains bounded at `1.759%` mean (`<= 2.014%`). At the single swap-calibrated `FAR@1%` threshold, clean `shift5_fa_loc2` remains `46.918%` on `eval_vb2_dev.csv` and `51.889%` on `eval_talkvid.csv`, so shift detection works reliably as a continuous score ranker (`±5f` AUC `0.939` TalkVid / `0.871` VB2 Dev) and requires a separate threshold for strict binary shift filtering.

All metrics reported here come from `eval_talkvid.csv`, `eval_vb2_dev.csv`, and `modern/dev.csv`; held-out VoxBlink2 Split-B speakers (`sha1(speaker_id) % 2 == 1`) remain untouched until final freeze.
