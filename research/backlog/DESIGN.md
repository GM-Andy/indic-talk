# One controlled design for Phase 1 and 2

Written 27 Nov 2026. Replaces the cell-by-cell testing that made results flip between datasets and judges. Everything below is fixed before a test-split score is looked at.

## Why the numbers flip (what we know, what we guess)
- Three different scorer and crop paths produced our tables: `08_judges` (TalkVid crops), `rep_judges` (MultiTalk, S3FD crop, 5.2 s) and `20_more_judges`. A flip such as StableSyncNet ja minus en going from +0.70 (TalkVid) to -0.06 (MultiTalk) mixes a dataset change with a preprocessing change. We cannot tell them apart yet. [fact: the paths differ; cause of the flip: unknown]
- Clips differ in length (TalkVid 8 s source, MultiTalk 5.2 s, VoxBlink2 variable), and one judge reads 0.2 s, another 0.64 s, another 4.8 s. A window effect and a language effect are confounded when length differs.
- Speakers explain 50 to 70% of score variance (ICC 0.53 to 0.69, 577-clip run). A cell with 20 to 70 speakers gives a gap CI of roughly +-0.4 to +-0.7 SD, so a cell can flip by chance alone (see power table).
- Zero points differ by judge (Synchformer +5 frames) and by dataset, which turns raw offset accuracy into an artefact.

## The design
1. **One pipeline.** `hpc_next/50_design_versions.py`: every clip from every dataset goes through the same S3FD track, crop, XVID round trip and is cut to exactly 125 frames (5.0 s). Shorter face tracks are dropped and logged, not padded. Two scripts with identical inputs, versions and shifts read the result: `20_more_judges.py` for the six extra judges (AV-HuBERT variants, Synchformer-AS, Wav2Lip expert) and `54_design_core.py` for the three core judges (SyncNet v2, StableSyncNet, Synchformer), which uses the 08_judges code verbatim. (The first queued scoring tasks covered only the six extra judges; the core judges were added 27 Nov 18:30 UTC.) `rep_judges` is retired for new tables.
2. **Ground truth by construction.** On each true clip we apply known audio shifts (0, +-2, +-5, +-10 frames) and a swap (another speaker's audio, same dataset). Rates at fixed rules (`50c_design_analyse.py`): false reject of in-sync clips at the English 10th-percentile cutoff, false accept of swaps and of |shift| >= 5 frames, offset hit (|pred - (zero point - shift)| <= 1 frame), swap AUC. Cutoff and zero point come from English dev clips only and are never refit per language. These replace bare rejection ratios. No human sync labels exist for any of our datasets (checked: `annotation` is empty in `multitalk_clips.csv`); hand-check 40 clips per language (20 dev, 20 test, blind to scores) for real sync before the test split is scored.
3. **One mixed-effects model.** `z(score) ~ language + dataset + covariates`, random intercept per speaker, variance component per video, one model per judge, clips of all datasets pooled. Covariates: lip speed, F0 level and spread, speech rate, gender (TalkVid and MultiTalk have it; VoxBlink2 needs an F0-based or classifier label), face size, bitrate. On TalkVid, gender and native F0 do not account for the SyncNet gap (see results/f0_gender). Per-dataset language effects and a Cochran Q test across datasets say whether an effect is shared. **Findings** = language contrasts (ja, ko, zh, hi vs en) per judge, 4 per judge, Holm-corrected within judge; an effect counts as general if its sign agrees in all datasets and Q has p > 0.05, otherwise it is reported as dataset-dependent. Interactions with covariates are exploratory unless listed in PREREG_DESIGN (to write before the freeze).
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

## A. A judge-independent sync reference (no circularity)
Problem: "true clip, shift 0" assumes the source video is in sync, and the only thing that told us so was a judge. The fix is a reference that uses no judge.
- **Reference measure (`hpc_next/51_native_offset.py`; estimator written and self-tested on synthetic data only, 0.00 frames median error; not yet run on real clips, needs MFA TextGrids for the design clips via the `20_mfa_phones.py corpus/align` steps).** Per clip: (1) phone times from forced alignment (MFA, already used in `20_mfa_phones.py`) give bilabial closures and releases (/p b m/) in the audio; (2) lip landmarks (already extracted for the lip-speed measure) give the frame where the lips close and open; (3) the native offset is the median over bilabial events of (audio release time minus visible lip opening time), in frames. A plosive-burst detector on the waveform is the fallback where alignment fails. Needs at least 4 bilabial events per clip. Languages with few bilabials (check ja, ko) will have fewer usable clips; report the yield per language.
- **Validation before use.** Inject known shifts (0, +-3, +-6 frames) into 200 clips; the measure must recover them with median error <= 0.5 frame and no language-dependent bias. If it fails for a language, it is not used for that language.
- **Use (i):** exclude clips whose native offset is more than 1 frame from 0; rerun every table on the kept clips and on all clips and report both. **Use (ii):** compare native offsets by language. If ja or ko clips are systematically off by a frame or more, that is a finding (the data, not the judge) and it explains part of the zero-point disagreement seen on MultiTalk. The MultiTalk re-cut check (PR #14) already shows the offsets are in the source videos or in SyncNet's zero point; this measure separates the two.
- **Human check.** 40 clips per language, frame-step review (audio click track against lip closure), scored blind to judge output and to the reference measure. Gives the reference's accuracy and a second opinion on native offset. Cost: about 3 hours of someone's time; nothing else substitutes for it. Sheet, instructions and blinded draw: `research/backlog/label_check/` (made by `hpc_next/52_label_sheet.py`; the blind-id key is in `label_check_key/`, keep it from the annotator). The 200 clips still need to be exported as `<blind id>.mp4` with sound.

## B. How much each test depends on absolute sync
| Test | Needs clips to be in sync? | If the native offset is nonzero (say 3 frames) |
|---|---|---|
| Swap (other speaker's audio) | No. The negative is wrong by construction. | Unaffected. A clip 3 frames off is still far from a swapped one. AUC can only fall a little. |
| Relative shift curve (score at shift k vs the same clip at 0) and offset hit relative to own shift-0 prediction | No. Uses only differences within a clip. | Unaffected in expectation; each clip is its own zero. |
| False reject at the English 10th-percentile cutoff | Yes, mildly. | A language whose clips are off by 3 frames looks like a language the judge rejects. This is what the reference measure and the clip exclusion test. |
| Absolute offset accuracy | Yes. | Biased. We do not report it against 0, only relative to each clip's own shift-0 prediction (change made after the MultiTalk re-cut check). |
So the headline rates (false reject) are the only ones that assume sync; they are reported both with and without the reference-based exclusion.

## C. Why this design and not the alternatives
| Choice | Question it answers | Alternative and why it fails |
|---|---|---|
| One pipeline, fixed 5.0 s | Is a difference from the data or from our processing? | Keep each dataset's own path: dataset and processing effects stay confounded, which is the flip we saw. |
| Ground truth by shifts and swaps | Does the judge tell right from wrong, per language, at a fixed cutoff? | Rejection ratios alone: a judge can be low-confidence on Japanese and still discriminate well, and the ratio cannot tell. Human labels: do not exist, and are costly. |
| Judge-independent reference | Are the "true" clips actually in sync, and does that differ by language? | Trusting a judge to select in-sync clips: circular. |
| Pooled mixed model | What is the language effect after speaker, video, dataset and voice or lip covariates? | Per-cell tests: 20 to 70 speakers per cell, so chance flips. Pooling without random effects: speakers are 50 to 70% of variance, CIs would be far too narrow. |
| Bilingual same-speaker | Language, or the speaker and channel? | Between-speaker comparison only: voice, microphone and speaking style travel with language. |
| Paired edits (pitch, speed, crop) | Which input property causes the shortfall? | Correlational regression (matched covariates) can only suggest; edits are the only causal test, and detect 0.1 SD where speaker comparison cannot. Matched regression is kept as a cheap cross-check, labelled correlational. |
| Several judges, same clips | Is it SyncNet only, or general? | One judge: cannot separate a judge quirk from a data property. |
| Held-out confirmation | Does the result survive new data? | Reusing the datasets we explored on: any bias we fit would confirm itself. |
| Not run: more window sweeps, more stream edits on one dataset | Already covered: clip length does not flip the ja gap; BGR, blur, resolution and formants do nothing. More cells would add noise before they add information. |

## D. Held-out confirmation, preregistered
- **Source.** VividHead does not fit as planned: no speaker or video ids, and only 595 ja and 1,168 ko clips (checked 27 Nov). It can serve only as a clip-level check on en, zh, ja, ko with clip-bootstrap CIs, which are optimistic because clips from one speaker are not independent. Held-out set with speaker ids: VoxBlink2 split B (preregistered, untouched, kept out of every fit and out of the pooled model). Caveat: split B shares its source and pipeline with split A, so it confirms the result on new speakers, not on a new source. Say so in the paper; a different-source set stays a stretch goal.
- **Prediction, fixed before scoring.** From the pooled dev-split model, for each judge and each language contrast, record the estimate and its 95% prediction interval = estimate +-1.96 sqrt(se^2 + tau^2), where tau^2 is the between-dataset variance of that contrast (Cochran Q). With only three datasets tau^2 is poorly estimated, so the interval is floored at +-0.15 SD.
- **Pass criterion.** The held-out estimate lies inside the prediction interval for at least 80% of the preregistered contrasts (judge x language), and no contrast with a CI excluding 0 in the pooled model has the opposite sign in the held-out set. If the held-out CI is wider than the interval, the contrast is reported as not tested, not as passed.
- **What failing means.** A miss is reported as a miss: the effect is dataset-dependent, and the paper's claim shrinks to the datasets where it replicated.

## E. Same-speaker control, what we actually have (27 Nov, 16:45 UTC)
Bilingual VoxBlink2 speakers after the strict checks (face in frame, Whisper p(target language) >= 0.5, 2 clips per language): en-ja 27 speakers (53 + 53 clips), en-zh 99 speakers (197 + 198 clips). The language contrast is within speaker, so SE is about sqrt(2 (1 - rho) / n): minimum detectable gap about 0.25 SD for en-zh and 0.48 SD for en-ja with all speakers, 0.39 and 0.76 on the dev half (42 and 11 speakers). en-ja is too small to decide anything below a 0.5 SD effect, so it is an indication, not a test. en-ko 31 speakers and en-hi 58 speakers also pass (Whisper detects Hindi on 246 of 352 Hindi-labelled clips and Urdu on only 24). Manifest: `hpc_next/results_hpc/design_bilingual_manifest.csv`; tasks `bk-design-bil-*`. Only dev speakers are scored until the freeze.
