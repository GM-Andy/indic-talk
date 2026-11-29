# Cross-Lingual Audio-Visual Lip-Sync Calibration and Representation Alignment

Automated lip-sync detectors calibrate acceptance thresholds on clean English speech, which produces elevated false-rejection rates on unfamiliar languages and low-evidence video. Fitting a closed-form canonical correlation projection between frozen MultiVSR visual features and MMS acoustic features strictly on clean English clips (`cca_mvsr_mms`), or training a compact `ArticSyncNetV2` head on MultiVSR, VTP, and MMS (`articsync_enja`, `articsync_en2k`), cuts degraded non-English false rejections across TalkVid (`577` clips), VoxBlink2 Split-A Dev (`574` clips), and `modern/dev.csv` (`1,070` 5-language clips including unseen Hindi) while maintaining `±5`-frame shift discrimination. All reported results use exploratory development splits with zero VoxBlink2 Split-B access.

---

## Summary of Verified Results

Full tables, confidence intervals, and ablation details are documented in [the consolidated research report](research/factorsync/REPORT.md).

| Stage and Benchmark | Method | Clean Pooled / EN FRR | Clean JA FRR | Degraded / Stress FRR (`occ75` or `crf40`) | Clean `±5f` AUC | Reference |
| --- | --- | --- | --- | --- | --- | --- |
| Addendum A1, VB2 Dev (`574` clips) | `stock_syncnet` | 10.74% (4.17% EN) | 13.89% | 25.05% (`v_occ75`) | 0.828 | [`a1_arm_summary_ci.csv`](research/factorsync/results/addendum_a1/a1_arm_summary_ci.csv) |
| Addendum A1, VB2 Dev (`574` clips) | `delta_cos` (0-train) | 7.36% (2.78% EN) | 10.42% | 13.52% (`v_occ75`) | 0.833 | [`a1_arm_summary_ci.csv`](research/factorsync/results/addendum_a1/a1_arm_summary_ci.csv) |
| Addendum A1, VB2 Dev (`574` clips) | `fsfz_enja_aug` (killed) | 6.11% (EN) | 13.61% | 28.75% (`occ75` JA) | 0.787 (mean) | [`a1_hypotheses.csv`](research/factorsync/results/addendum_a1/a1_hypotheses.csv) |
| Frontier Lab, `modern/dev` (`1,070` clips) | `delta_cos_sn` (ref) | 4.92% (EN) | 15.47% | 32.08% / 28.68% (JA) | 0.817 | [`leaderboard.csv`](research/factorsync/results/frontier_lab/leaderboard.csv) |
| Frontier Lab, `modern/dev` (`1,070` clips) | `cca_mvsr_mms` (1.9s CPU) | 4.10% (EN) | 8.30% | 9.06% / 11.32% (JA) | 0.820 | [`leaderboard.csv`](research/factorsync/results/frontier_lab/leaderboard.csv) |
| Phase 1, VB2 Dev (`574` clips) | `abl_no_cca_res` (3-seed GPU) | 1.92% (0.00% EN) | 1.39% | 2.12% (`v_occ75`) | 0.889 | [`vb2_leaderboard.csv`](research/factorsync/results/articsync_p1/vb2_leaderboard.csv) |
| Phase 2 SOTA, TalkVid (`577` clips) | `avh_base_en` (prior leader) | 1.51% (0.00% EN) | 2.54% | 12.85% (`v_crf40`) | 0.856 | [`leaderboard_official.csv`](research/factorsync/results/articsync_p2/leaderboard_official.csv) |
| Phase 2 SOTA, TalkVid (`577` clips) | `articsync_enja` (ours) | 0.84% (0.00% EN) | 1.98% | 1.01% (`v_crf40`) | 0.939 | [`leaderboard_official.csv`](research/factorsync/results/articsync_p2/leaderboard_official.csv) |
| Phase 2 SOTA, VB2 Dev (`574` clips) | `synchformer_as` (`sh5_fa=99.4%`) | 0.80% (0.00% EN) | 0.69% | 0.80% (`v_occ75`) | 0.817 | [`leaderboard_official.csv`](research/factorsync/results/articsync_p2/leaderboard_official.csv) |
| Phase 2 SOTA, VB2 Dev (`574` clips) | `articsync_enja` (ours) | 2.52% (0.00% EN) | 2.78% | 2.39% (`v_occ75`) | 0.871 | [`leaderboard_official.csv`](research/factorsync/results/articsync_p2/leaderboard_official.csv) |
| Phase 2 SOTA, VB2 Dev (`574` clips) | `articsync_en2k` (EN-only) | 2.65% (0.00% EN) | 2.78% | 2.45% (`v_occ75`) | 0.892 | [`leaderboard_official.csv`](research/factorsync/results/articsync_p2/leaderboard_official.csv) |
| Phase 2 SOTA, `modern/dev` (`1,070` clips) | `articsync_enja` (ours) | 3.86% (9.82% HI) | 3.40% | 4.39% (`crf40`) | 0.868 | [`leaderboard_modern_dev.csv`](research/factorsync/results/articsync_p2/leaderboard_modern_dev.csv) |

Addendum A1 tested frozen-backbone `FactorSyncHead` (`fsfz_enja_aug`) against parameter-free `delta_cos` and rejected the frozen dilated head (`+11.53 pp [+5.88, +18.94]` VB2 Japanese degraded FRR). Moving to frozen MultiVSR and MMS features with closed-form English-fit CCA (`cca_mvsr_mms`) cuts degraded Japanese FRR on `modern/dev.csv` by `-17.358 [-22.223, -12.561]` pp relative to `delta_cos_sn`. In Phase 2, MultiTalk-trained `articsync_enja` outperforms `avh_base_en` on TalkVid `v_crf40` by `-11.839 [-15.732, -7.301]` pp (`-26.271 [-35.876, -14.444]` pp JA) and across every VoxBlink2 Dev dose by `-3.446` to `-11.663` pp, while exposing `synchformer_as` (`99.40%` clean `±5f` false-accept rate) and cutting unseen Hindi clean FRR to `9.821%`.

![ArticSyncNet-v2 Phase 2 SOTA comparison across VB2 Dev, TalkVid, and modern/dev](research/factorsync/figures/fig6_articsync_sota.png)

---

## Repository Structure

| Path | Contents |
| --- | --- |
| [`factorsync/`](factorsync/__init__.py) | Active Python package: shared utilities ([`common.py`](factorsync/common.py)), `FactorSync` model ([`model.py`](factorsync/model.py)), evaluation harness ([`eval_harness.py`](factorsync/eval_harness.py)), Addendum A1 analysis ([`analyse.py`](factorsync/analyse.py), [`analyse_a1.py`](factorsync/analyse_a1.py)), CPU Frontier Lab ([`frontier_lab.py`](factorsync/frontier_lab.py)), feature extractor ([`articsync_extract.py`](factorsync/articsync_extract.py)), Phase 1 lab ([`articsync_p1.py`](factorsync/articsync_p1.py)), Phase 2 benchmark ([`articsync_p2.py`](factorsync/articsync_p2.py)), and figure plotting ([`make_figures.py`](factorsync/make_figures.py)) |
| [`hpc_next/`](hpc_next/85_frontier_lab.sbatch) | SLURM launchers for CPU Frontier Lab ([`85_frontier_lab.sbatch`](hpc_next/85_frontier_lab.sbatch)), Phase 1 ([`86_articsync_p1.sbatch`](hpc_next/86_articsync_p1.sbatch)), Phase 2 feature extraction ([`87_articsync_extract.sbatch`](hpc_next/87_articsync_extract.sbatch)), and Phase 2 training/evaluation ([`88_articsync_p2.sbatch`](hpc_next/88_articsync_p2.sbatch)) |
| [`research/factorsync/REPORT.md`](research/factorsync/REPORT.md) | Consolidated research report covering Addendum A1, Frontier Lab, Phase 1 `ArticSync-CCA`, and Phase 2 `ArticSyncNet-v2` SOTA results |
| [`research/factorsync/manifests/`](research/factorsync/manifests/checksums.json) | Pinned evaluation and training manifests (`eval_talkvid.csv`, `eval_vb2_dev.csv`, `train_mt.csv`) with SHA-256 checksums |
| [`research/factorsync/results/`](research/factorsync/results/articsync_p2/leaderboard_official.csv) | Verified CSV outputs for [`addendum_a1/`](research/factorsync/results/addendum_a1/a1_hypotheses.csv), [`frontier_lab/`](research/factorsync/results/frontier_lab/leaderboard.csv), [`articsync_p1/`](research/factorsync/results/articsync_p1/vb2_leaderboard.csv), and [`articsync_p2/`](research/factorsync/results/articsync_p2/leaderboard_official.csv) |
| [`research/factorsync/figures/`](research/factorsync/figures/fig6_articsync_sota.png) | Frontier Lab 24-bet plot (`fig5_frontier_bets.png`) and Phase 2 SOTA comparison (`fig6_articsync_sota.png`) |

---

## Reproduction

Every Python module in `factorsync/` compiles cleanly (`python -m py_compile factorsync/*.py`). Running the SLURM launchers requires `$WORK` on HPC containing the pre-extracted MultiVSR, VTP, MMS, and SyncNet feature caches and video directories:

```bash
# 1. Verify syntax locally
python -m py_compile factorsync/*.py

# 2. Run CPU Frontier Lab (24 bets + B=1000 speaker-clustered CIs + permuted check)
sbatch hpc_next/85_frontier_lab.sbatch

# 3. Run ArticSync Phase 1 (7 GPU arms x 3 seeds + SOTA paired bootstrap)
sbatch hpc_next/86_articsync_p1.sbatch

# 4. Run Phase 2 ArticSyncNet-v2 feature extraction + SOTA benchmark
sbatch hpc_next/87_articsync_extract.sbatch
sbatch hpc_next/88_articsync_p2.sbatch
```

All VoxBlink2 Split-B speakers (`sha1(speaker_id) % 2 == 1`) remain strictly quarantined by `assert_no_split_b` and `assert_zero_split_b` across every module.
