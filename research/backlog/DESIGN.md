# One controlled design for Phase 1 and 2

Written 27 Nov 2026. Replaces the cell-by-cell testing that made results flip between datasets and judges. Everything below is fixed before a test-split score is looked at.

## Why the numbers flip (what we know, what we guess)
- Three different scorer and crop paths produced our tables: `08_judges` (TalkVid crops), `rep_judges` (MultiTalk, S3FD crop, 5.2 s) and `20_more_judges`. A flip such as StableSyncNet ja minus en going from +0.70 (TalkVid) to -0.06 (MultiTalk) mixes a dataset change with a preprocessing change. We cannot tell them apart yet. [fact: the paths differ; cause of the flip: unknown]
- Clips differ in length (TalkVid 8 s source, MultiTalk 5.2 s, VoxBlink2 variable), and one judge reads 0.2 s, another 0.64 s, another 4.8 s. A window effect and a language effect are confounded when length differs.
- Speakers explain 50 to 70% of score variance (ICC 0.53 to 0.69, 577-clip run). A cell with 20 to 70 speakers gives a gap CI of roughly +-0.4 to +-0.7 SD, so a cell can flip by chance alone (see power table).
- Zero points differ by judge (Synchformer +5 frames) and by dataset, which turns raw offset accuracy into an artefact.

## The design
1. **One pipeline.** `hpc_next/50_design_versions.py`: every clip from every dataset goes through the same S3FD track, crop, XVID round trip and is cut to exactly 125 frames (5.0 s). Shorter face tracks are dropped and logged, not padded. One scorer (`20_more_judges.py`, all judges) reads the result. `rep_judges` is retired for new tables.
2. **Ground truth by construction.** On each true clip we apply known audio shifts (0, +-2, +-5, +-10 frames) and a swap (another speaker's audio, same dataset). Rates at fixed rules (`50c_design_analyse.py`): false reject of in-sync clips at the English 10th-percentile cutoff, false accept of swaps and of |shift| >= 5 frames, offset hit (|pred - (zero point - shift)| <= 1 frame), swap AUC. Cutoff and zero point come from English dev clips only and are never refit per language. These replace bare rejection ratios. No human sync labels exist for any of our datasets (checked: `annotation` is empty in `multitalk_clips.csv`); hand-check 40 clips per language (20 dev, 20 test, blind to scores) for real sync before the test split is scored.
3. **One mixed-effects model.** `z(score) ~ language + dataset + covariates`, random intercept per speaker, variance component per video, one model per judge, clips of all datasets pooled. Covariates: lip speed, F0 level and spread, speech rate, face size, bitrate. Per-dataset language effects and a Cochran Q test across datasets say whether an effect is shared. **Findings** = language contrasts (ja, ko, zh, hi vs en) per judge, 4 per judge, Holm-corrected within judge; an effect counts as general if its sign agrees in all datasets and Q has p > 0.05, otherwise it is reported as dataset-dependent. Interactions with covariates are exploratory unless listed in PREREG_DESIGN (to write before the freeze).
4. **Bilingual same-speaker control.** VoxBlink2 speakers with clips in two languages (and any TalkVid speakers seen in two): the language effect is estimated inside the speaker, which removes speaker, voice and channel. Needs a speaker list; building it is a CPU job (`bk-design-bilingual`, to add once VoxBlink2 split B speaker ids land).
5. **Causal edits on the same clips, all judges.** Pitch ladder, speed and crop edits are applied to the design clips so each edit is a within-clip contrast. This is the only design that can see a 0.1 SD effect (Synchformer) with these sample sizes.
6. **Held-out confirmation.** VividHead (or another set with a new source) is added only after the freeze commit and scored once, with the rules above. The test split of the three current datasets is scored once at the end. Dataset request goes to the Kaggle/Colab/scraping thread.

## Questions Tanmay asked
- Are we only using ratios? Until now mostly yes. The design adds false-reject, false-accept and offset-hit rates with speaker-clustered CIs, and mixed-model effects in SD units.
- Do modern judges also fail? On TalkVid StableSyncNet shows a 0.7 SD gap but its rejection excess is within noise; Synchformer's gap is about 0.1 SD. Whether either persists is what the pooled model and the paired edits decide.
- Could the data itself be the artefact? Test: same pipeline, three datasets, Q test for heterogeneity. If a gap only appears in one dataset after the pipeline is unified, it is dataset-specific and goes in the paper as such.
- Where does the cause live (data, preprocessing, window, model)? Data: dataset effect and bilingual control. Preprocessing: BGR check done (no effect), unified crop, length fixed. Window: clip-length test (StableSyncNet ja gap 0.49 at 2.6 s, 0.72 at full length, so length does not flip it). Model: edits and internals.
- Bruteforce? No. The grid is fixed (3 datasets, 5 languages, 6 judges, 7 shifts plus swap), the analysis is fixed, and the edits are paired.

## Power (minimum detectable gap, English-SD units, 80% power, 5% two-sided; `design_power.py`)
Dev split (half the speakers), single dataset and language vs English:
| dataset | hi | ja | ko | zh |
|---|---|---|---|---|
| MultiTalk | 0.51 | 0.53 | n/a | 0.53 |
| TalkVid | 0.58 | 0.58 | 0.73 | 0.52 |
| VoxBlink2 | n/a | 0.41 | 0.41 | 0.41 |
Pooled over datasets (dev): hi 0.38, ja 0.28, ko 0.36, zh 0.28. Dev plus test: ja 0.20, ko 0.25, zh 0.19, hi 0.26. Bilingual same-speaker: 0.35 at 50 speakers, 0.25 at 100, 0.18 at 200. These use ICC 0.6 and 1 to 2 clips per speaker [estimate].
Reading: SyncNet (gap 1.5 SD) and StableSyncNet (0.7 SD) are detectable in any single cell with the full sample. Synchformer (about 0.1 SD) is not, even pooled; it can only be settled by the paired edits (5) or by the bilingual control with 200+ speakers. Claims about Synchformer must say so.

## Order of work (tasks in `hpcq/backlog/design.json`)
1. `bk-design-smoke` (2 clips per dataset and language). 2. `bk-design-vers-0..3`. 3. `bk-design-score-r100-*`, `bk-design-score-swap-*` (dev only). 4. `bk-design-f0`. 5. `50c_design_analyse.py` on dev. 6. Freeze commit, then test and confirmation set.
Untested on the cluster: the materialiser and the manifest ran only locally on CSVs; the analysis ran on synthetic scores. The smoke task exists to catch path errors.
