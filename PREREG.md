# Pre-Registration: Does Lip Slowness Cause the Japanese Penalty in Sync Judges?

Date: 2026-11-13
Branch: `causal-study`
Compute environment: Kaggle GPU (`anahadsingh3/notebook03a580fabe`; moved from Plaksha HPC per user instruction on 2026-11-13, retaining the 2 GPU-hour total cap).

## Hypotheses and Rules (from `hpc_next/CAUSAL_STUDY_DESIGN.md`, Section 3)

- **H1:** in T1, judge score rises monotonically with r for every language (Spearman, per-clip, one-sided).
- **H2:** AF for Japanese is > 0 (CI excludes 0). We will report the number whatever it is.
- **H3:** in T2, score rises with k at fixed audio.
- **H4:** the T1 per-SD slope is within the 95% CI of the observational slope (correlation ≈ causation check).
- **H5:** Japanese penalty ordered SyncNet ≥ StableSyncNet ≥ Synchformer.
- **Exclusions:** clips labelled not-talking; faces found on < 60% of frames; failed downloads (all reported).
- **Multiple tests:** Holm correction across H1 to H5.

## Exact Clip-Selection Rule (from `hpc_next/HPC_AGENT_PROMPT.md`)

1. **Main set (TalkVid):** From `team_per_clip.csv`, select all clips with `group` in `{"en", "ja", "ko", "zh", "hi"}` and `annotation` not in `{"N", "U"}` (1,210 rows in `team_per_clip.csv`).
2. **Talking / not-talking labels:** Clips with existing `annotation == "T"` keep their label. Every unlabelled clip (`annotation` blank) is evaluated with TalkNet-ASD (`TaoRuijie/TalkNet-ASD`), marked as `"AI"`, and excluded if the visible tracked face is the active speaker in `< 50%` of frames (`active_share < 0.5`).
3. **2 GPU-hour budget sizing:** Run a 10-clip pilot (2 per language) first to measure seconds per clip for Steps 4, 5, 6, 7, and ASD. If the full set exceeds the ~110-minute GPU budget, size down strictly in the pre-specified priority order:
   - **Keep:** all three judges (`syncnet_v2`, `stable_syncnet`, `synchformer`); versions `r1null`, `r076`, `r132`, `k1null`, `k140`; audio offsets `0` and `±2` frames.
   - **Cut first (if needed):** `r087`, `r115`, `k070`, offsets `±1` and `±5`, and MultiTalk replication.
   - **Clip count scaling (if still over budget):** keep all eligible `ja`, `ko`, `zh` talking clips and stratified-downsample `en` and `hi` to match (random, seed 0, stratified by `rejected` in proportion), or uniform cap `MAX_PER_LANG` (seed 0) without ever dropping a language.
4. **Replication set (MultiTalk, optional if downloadable and time permits):** Up to 150 clips each of `en`, `ja`, and `zh` (8 s segments; Korean is absent from MultiTalk), labelled with TalkNet-ASD (`"AI"`).
5. **SyncNet v2 judge:** Official `joonson/syncnet_python` (`run_pipeline.py` + `run_syncnet.py` with S3FD weights), validated against the `LSE-C` column in `team_per_clip.csv` on 20 clips (mean absolute difference reported).
