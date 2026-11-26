# Journal (append only)

- 2026-11-26: 577-clip run results not on Tanmay's HPC account; rebuilding env, judges and clips on /scratch (home over quota, conda broken, using uv).
- 2026-11-26: Lit review: 22 cards. Closest prior: DH-FaceVid-1K (unquantified non-English SyncNet deviation), Nayak ICMI 2022 (dubs), TalkVid Table 4 (generated video). First-discovery of a language effect is not claimable; reframed to "confidence tracks articulatory salience" with mechanism + fix.
- 26 Nov 2026: fix pilot F1-F3 (`fix/RESULTS.md`, 652 TalkVid clips, Kaggle T4). At the 10%-English bar LSE-C rejects 82.5% ja; cohort Z-norm 54.4% with swap AUC 0.974 vs 0.963, but keeps 76% of the MediaPipe lip-motion slope (kill criterion met). Curve normalisation looks better only by passing swapped audio. At matched 1% false accepts ja FRR is 15.8% (LSE-C) vs 12.3% (Z-norm). Next: G5 trained heads.
