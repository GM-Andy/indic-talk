# Cross-Lingual Audio-Visual Lip-Sync Calibration and Representation Alignment

Automated lip-sync detectors calibrate acceptance thresholds on clean English speech, which produces elevated false-rejection rates on unfamiliar languages and low-evidence video. Fitting a closed-form canonical correlation projection between frozen MultiVSR visual features and MMS acoustic features strictly on clean English clips (`cca_mvsr_mms`), or training a lightweight narrow-kernel `ArticSyncNet` head on top of MultiVSR, VTP, and MMS (`gpu_full`, `abl_no_cca_res`), cuts degraded non-English false rejections substantially while preserving `±5`-frame shift discrimination. All completed results use exploratory development splits (`eval_talkvid.csv`, `eval_vb2_dev.csv`, and `modern/dev.csv`) with zero VoxBlink2 Split-B access, while Phase 2 (`ArticSyncNet-v2` full TalkVid and MultiTalk evaluation) is queued on HPC and pending completion.

---

## Summary of Verified Results

Full tables, confidence intervals, and ablation details are documented in [the consolidated research report](research/factorsync/REPORT.md).

| Stage and Benchmark | Method | Clean EN FRR | Clean JA FRR | Degraded JA FRR (`occ75` / mean) | Clean `±5f` AUC | Reference |
| --- | --- | --- | --- | --- | --- | --- |
| Addendum A1, VB2 Dev (`574` clips) | `stock_syncnet` | 4.17% | 13.89% | 29.86% (`occ75`) | 0.831 (mean) | [`a1_arm_summary_ci.csv`](research/factorsync/results/addendum_a1/a1_arm_summary_ci.csv) |
| Addendum A1, VB2 Dev (`574` clips) | `delta_cos` (0-train) | 2.78% | 10.42% | 15.28% (`occ75`) | 0.836 (mean) | [`a1_arm_summary_ci.csv`](research/factorsync/results/addendum_a1/a1_arm_summary_ci.csv) |
| Addendum A1, VB2 Dev (`574` clips) | `fsfz_enja_aug` (killed) | 6.11% | 13.61% | 28.75% (`occ75`) | 0.787 (mean) | [`a1_hypotheses.csv`](research/factorsync/results/addendum_a1/a1_hypotheses.csv) |
| Frontier Lab, `modern/dev` (`1,070` clips) | `delta_cos_sn` (ref) | 4.92% | 15.47% | 32.08% / 28.68% | 0.817 | [`leaderboard.csv`](research/factorsync/results/frontier_lab/leaderboard.csv) |
| Frontier Lab, `modern/dev` (`1,070` clips) | `cca_mvsr_mms` (1.9s CPU) | 4.10% | 8.30% | 9.06% / 11.32% | 0.820 | [`leaderboard.csv`](research/factorsync/results/frontier_lab/leaderboard.csv) |
| Frontier Lab, `modern/dev` (`1,070` clips) | `cca_modern_only` (CPU) | 4.10% | 9.06% | 10.94% / 14.72% | 0.826 | [`leaderboard.csv`](research/factorsync/results/frontier_lab/leaderboard.csv) |
| ArticSync Phase 1, VB2 Dev (`574` clips) | `gpu_full` (3-seed GPU) | 0.00% | 2.55% | 2.55% (`occ75`) | 0.896 | [`vb2_leaderboard.csv`](research/factorsync/results/articsync_p1/vb2_leaderboard.csv) |
| ArticSync Phase 1, VB2 Dev (`574` clips) | `abl_no_cca_res` (3-seed GPU) | 0.00% | 1.39% | 1.62% (`occ75`) | 0.889 | [`vb2_leaderboard.csv`](research/factorsync/results/articsync_p1/vb2_leaderboard.csv) |

Addendum A1 tested frozen-backbone `FactorSyncHead` (`fsfz_enja_aug`) against parameter-free per-clip normalization (`delta_cos`) and rejected the frozen dilated head under both primary (`+11.53 pp [+5.88, +18.94]` VB2 Japanese degraded FRR) and `±5f` shift AUC (`-0.0482` TalkVid, `-0.0484` VB2 Dev) criteria. Moving from SyncNet-v2 features to frozen MultiVSR and MMS features with closed-form English-fit CCA (`cca_mvsr_mms`) cuts degraded Japanese FRR on `modern/dev.csv` by `-17.358 [-22.223, -12.561]` pp relative to `delta_cos_sn`, and Phase 1 GPU training (`ArticSyncNet`) improves `±5f` shift AUC to `0.896` on VoxBlink2 Split-A Dev (`+0.079` over `synchformer_as`).

![All 24 CPU bets leaderboard and Japanese dose curves](research/factorsync/figures/fig5_frontier_bets.png)

---

## Repository Structure

| Path | Contents |
| --- | --- |
| [`factorsync/`](factorsync/__init__.py) | Active Python package: shared utilities ([`common.py`](factorsync/common.py)), `FactorSync` model ([`model.py`](factorsync/model.py)), evaluation harness ([`eval_harness.py`](factorsync/eval_harness.py)), Addendum A1 analysis ([`analyse.py`](factorsync/analyse.py), [`analyse_a1.py`](factorsync/analyse_a1.py)), CPU Frontier Lab ([`frontier_lab.py`](factorsync/frontier_lab.py)), feature extractor ([`articsync_extract.py`](factorsync/articsync_extract.py)), Phase 1 lab ([`articsync_p1.py`](factorsync/articsync_p1.py)), Phase 2 benchmark ([`articsync_p2.py`](factorsync/articsync_p2.py)), and figure plotting ([`make_figures.py`](factorsync/make_figures.py)) |
| [`hpc_next/`](hpc_next/85_frontier_lab.sbatch) | SLURM launchers for CPU Frontier Lab ([`85_frontier_lab.sbatch`](hpc_next/85_frontier_lab.sbatch)), Phase 1 ([`86_articsync_p1.sbatch`](hpc_next/86_articsync_p1.sbatch)), Phase 2 feature extraction ([`87_articsync_extract.sbatch`](hpc_next/87_articsync_extract.sbatch)), and Phase 2 training/evaluation ([`88_articsync_p2.sbatch`](hpc_next/88_articsync_p2.sbatch)) |
| [`research/factorsync/REPORT.md`](research/factorsync/REPORT.md) | Consolidated research report covering Addendum A1, Frontier Lab, Phase 1 `ArticSync-CCA`, and queued Phase 2 status |
| [`research/factorsync/manifests/`](research/factorsync/manifests/checksums.json) | Pinned evaluation and training manifests (`eval_talkvid.csv`, `eval_vb2_dev.csv`, `train_mt.csv`) with SHA-256 checksums |
| [`research/factorsync/results/`](research/factorsync/results/frontier_lab/leaderboard.csv) | Verified CSV outputs for [`addendum_a1/`](research/factorsync/results/addendum_a1/a1_hypotheses.csv), [`frontier_lab/`](research/factorsync/results/frontier_lab/leaderboard.csv), and [`articsync_p1/`](research/factorsync/results/articsync_p1/vb2_leaderboard.csv) |
| [`research/factorsync/figures/fig5_frontier_bets.png`](research/factorsync/figures/fig5_frontier_bets.png) | Frontier Lab 24-bet leaderboard and Japanese stress-dose curves |

---

## Reproduction and Phase 2 Status

Every Python module in `factorsync/` compiles cleanly (`python -m py_compile factorsync/*.py`). Running the SLURM launchers requires `$WORK` on HPC containing the pre-extracted MultiVSR, VTP, MMS, and SyncNet feature caches and video directories:

```bash
# 1. Verify syntax locally
python -m py_compile factorsync/*.py

# 2. Run CPU Frontier Lab (24 bets + B=1000 speaker-clustered CIs + permuted check)
sbatch hpc_next/85_frontier_lab.sbatch

# 3. Run ArticSync Phase 1 (7 GPU arms x 3 seeds + SOTA paired bootstrap)
sbatch hpc_next/86_articsync_p1.sbatch

# 4. Run Phase 2 ArticSyncNet-v2 (queued on HPC, pending completion)
sbatch hpc_next/87_articsync_extract.sbatch
sbatch hpc_next/88_articsync_p2.sbatch
```

Phase 2 (`factorsync/articsync_p2.py`) is queued on HPC and pending completion; no Phase 2 output CSVs are included yet. All VoxBlink2 Split-B speakers (`sha1(speaker_id) % 2 == 1`) remain strictly quarantined by `assert_no_split_b` and `assert_zero_split_b` across every module.
