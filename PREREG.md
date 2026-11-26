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

## Addendum, 2026-11-26: phonetic controls were wrong; plan to redo H4

**What was wrong.** `09_phonetic.sbatch` sent Japanese text through uroman. uroman reads kanji with Mandarin readings: 東京 becomes "dongjing" and 日本語 becomes "ribenyu". So the Japanese `labial_share`, `rounding_share` and `morae_rate` were measured on Chinese readings. English was labelled by spelling, so "phone" counted as p and "one" counted as rounded. All rates divided by the summed length of aligned letter spans, not by speech time. That made them two to four times too high (Japanese "morae rate" was 28 per s in the 48-clip file; real Japanese speech is roughly 6 to 9 morae per s [estimate]). The H4 mixed model and the mediation in `analysis_items2.item8` use these columns as controls. So the headline "Japanese gap -1.34 SD with full controls, lip speed mediates 21% / 4%" is unverified for Japanese until it is rerun. The START_HERE speech-rate row (en 8.8, ja 8.7 per s) should also be rechecked, because 8.8 words per s is far above normal English speech (about 2.5 to 3 words per s [estimate]).

**Fix (done, `hpc_next/09_phonetic.sbatch` + `hpc_next/viseme.py`).** English phones come from CMUdict and Japanese phones from pyopenjtalk (proper kanji readings). Both are timed with MMS_FA through `viseme.py`. Hindi, Korean and Chinese keep uroman letters, which suits their scripts but still gives letter classes only. Rates now divide by speech time: first to last aligned phone, with pauses of 0.25 s or more removed. There are new columns: `labiodental_share`, `rounding_u_share` (which counts Japanese compressed u as rounded), `phone_rate`, `bilabial_rate` and `oov`.

**Text-only preview (exploratory, 10 en and 10 ja transcripts from the 48-clip file, phone counts not durations).** Bilabial phones are 6.9% of phones in English and 5.1% in Japanese. Labiodentals are 4.2% in English and 0.4% in Japanese. So lip-contact phones overall are 11.1% in English and 5.5% in Japanese. Rounded phones go the other way: 7.6% in English and 12.2% in Japanese. This is too small to test anything. It does say the content explanation is worth the window test.

**Plan to redo H4 (in order; no new hypotheses).**
1. Rerun the fixed `09_phonetic.sbatch` on every clip of the judge sample (577 clips; about 45 GPU-minutes on a 24 GB slice [estimate]). Write the output to `phonetic_v2.csv` and keep the old file for the comparison table.
2. Sanity gates before any model. Japanese median morae rate must be in 5 to 10 per s and English syllable rate in 3 to 7 per s. English OOV must be at most 5% of words. On 3 clips per language, a person listens and checks that the first five phone times are within 50 ms. If a gate fails, fix the script before going on.
3. Rerun `item8` (MediaPipe and FAN) with the new columns. The controls become `syll_rate`, `labial_share`, `labiodental_share` and `rounding_share`, with `rounding_u_share` as a sensitivity run. Report the old and new Japanese gap and the mediated shares side by side.
4. Add viseme content as a second mediator next to lip speed. Its exposure is Japanese vs English and its mediator is lip-contact share (`labial_share + labiodental_share`). In the old model, viseme mix was a control. That meant the reported gap was already net of (mismeasured) content, so it could not show how much content explains.
5. CIs: the current `statsmodels` Mediation bootstrap resamples rows, not speakers. Replace it with a speaker-clustered bootstrap, 2,000 draws, as this project's rules require.
6. Decision value. If content mediates a large share at clip level, that agrees with the window test (`PREREG_VISEME.md`), and the window test is the confirmatory one. If clip-level and window-level answers disagree, the window test wins, because it compares the same speakers' windows and is less confounded.
