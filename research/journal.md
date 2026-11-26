# Journal (append only)

- 2026-11-26: 577-clip run results not on Tanmay's HPC account; rebuilding env, judges and clips on /scratch (home over quota, conda broken, using uv).
- 2026-11-26: Lit review: 22 cards. Closest prior: DH-FaceVid-1K (unquantified non-English SyncNet deviation), Nayak ICMI 2022 (dubs), TalkVid Table 4 (generated video). First-discovery of a language effect is not claimable; reframed to "confidence tracks articulatory salience" with mechanism + fix.
- 2026-11-26: Reproduced 577-clip headline from results_hpc (SyncNet ja 66.1%, StableSyncNet 18.6%). ko/zh also penalised by SyncNet. ja-FT barely moves ja gap (0.68->0.61, 1 seed); en-FT scoring missing. Shift rows cannot test discrimination for LSE-C (offset search); need swap negatives. research/repro/headline/REPORT.md
