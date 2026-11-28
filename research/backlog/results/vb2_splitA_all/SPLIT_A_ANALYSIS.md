# Split A analysis, written 27 Nov 2026 before any split B analysis

Data: all 1,509 split A clips (HPC shards 0-2 from claude/project-thread-jl5vpc + Colab shards 3-5), core judges, `vb2_analyse.py` with 2,000 speaker-clustered resamples, FRR cutoff re-estimated inside each resample. Full tables: summary.md next to this file.

Reading at the preregistered tests (exploratory; split B decides):
- V1 (Japanese-specific: FRR(ja) minus max(FRR(ko), FRR(zh)) above 0): not supported for any judge. Point estimates -0.01 to +0.03, every 90% interval includes 0. Korean is as affected as Japanese for SyncNet (FRR 41% vs 40%) and StableSyncNet (19% vs 20%).
- V2 (FRR(ja) minus FRR(en) above 0): supported for SyncNet (+0.30 [+0.23, +0.41]) and StableSyncNet (+0.10 [+0.04, +0.14]); not for Synchformer (+0.03 [-0.02, +0.09]) or the full Synchformer (+0.02 [-0.03, +0.08]).
- V3 ordering of the ja score gap (SD): SyncNet 1.14, Synchformer 0.46, StableSyncNet 0.39, full Synchformer 0.36. Synchformer's gap is as large as StableSyncNet's, but its rejection excess is not significant.
- Swap AUC for Japanese is below English for StableSyncNet (0.875 vs 0.928) and Synchformer (0.861 vs 0.893); SyncNet 0.970 vs 0.989.

Split B (1,431 clips, hpc_next/results_hpc/vb2_splitB_sample.csv) is analysed once, with this same script and these tests, after its scoring finishes. No analysis choice changes after this commit.
