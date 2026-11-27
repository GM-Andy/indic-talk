# Prereg: predictive sync judge (PJ)

Written 27 Nov 2026, 23:00 UTC, before any PJ feature or score exists on real clips. Design and reasoning: `research/swarm/pj_judge.md`. Code: `research/judge/`, `hpc_next/60_pj.sbatch`, tasks `hpcq/backlog/pj.json`.

## Question
Can a judge built to separate "in sync" from "how much evidence the clip carries" and "how familiar the language is" match existing judges on discrimination while removing the language and articulation penalty at a fixed false-accept rate?

## Judge
- Frozen inputs: SyncNet v2 visual window embeddings (lips) and MMS (wav2vec2 trained on 1,100+ languages) layer-15 audio features at 25 Hz.
- Head A: lips around frame t predict a Gaussian over the audio latent at t. Score at offset tau = precision-weighted agreement.
- Head G: share of the lips' unpredictable motion that the audio explains: 1 - err(past lips + audio) / err(past lips). A normalised Granger / transfer-entropy estimate (textbook idea, named as such).
- Both streams are centred and scaled per clip, so nothing constant over a clip can enter the score.
- Calibration: each clip's score is compared with the same statistic computed with the audio of K = 300 cohort clips from other speakers (rank p-value and z). Cohort normalisation is a known idea (speaker verification Z/S-norm, conformal rank tests); what we test is whether it gives equal false accepts across languages.
- Training: MultiTalk train tracks only (speakers disjoint from all design clips). Primary arm trains on **English only**, so any gain on Japanese cannot come from Japanese exposure.

## Arms (fixed)
Primary: P (MMS target, English only, temporal InfoNCE on, per-clip scaling on), seeds 0, 1, 2. Reported as the mean over seeds, with every seed listed.
Ablations (seed 0, exploratory): noNCE (pure prediction), synA (SyncNet audio embedding as target instead of MMS, isolates the multilingual target), enja (English plus Japanese training), noScale (no per-clip scaling).
Baselines on the same clips: SyncNet v2 from the same embeddings (raw and with the same cohort calibration, so the 2 x 2 judge x calibration effect can be split), plus SyncNet LSE-C, StableSyncNet, Synchformer and the six extra judges from the design scoring tasks.

## Data and unit
Design dev split (`hpc_next/results_hpc/design_manifest_dev.csv`: MultiTalk, TalkVid, VoxBlink2; en, ja, ko, zh, hi), version r100 at shifts 0, +-2, +-5, +-10 frames, and swap. Speaker is the unit: speaker-weighted rates, speaker-clustered bootstrap (B = 1000) within language, English threshold re-estimated in every draw. Test split and VoxBlink2 split B are scored once, after the freeze commit, with the arm and score chosen here.

## Primary score and outcomes
Primary score: head G, calibrated z (column `z`), primary arm. Head A z is co-primary for discrimination only. Fixed before scoring:
1. **Bias at fixed false accepts.** Threshold at 1% false accepts on English swaps. Japanese false-reject rate minus English: PJ-G must be at least 15 points lower than SyncNet LSE-C, with the bootstrap CI of the PJ minus SyncNet difference excluding 0. Same test against Synchformer and the Wav2Lip expert, the strongest low-bias baselines; there the bar is "not worse than 5 points" (non-inferiority) plus better swap AUC.
2. **Discrimination held.** Swap AUC at least 0.95 in every language with at least 30 dev speakers.
3. **Calibration transfers.** At the English threshold, swap false accepts per language within 0.3% to 3%. With the rank p-value, share of swaps with p <= 0.05 within 2% to 8% in every language.
4. **Articulation.** False-reject rate in the lowest lip-motion tercile (MediaPipe aperture speed) minus the highest: PJ-G at most half of SyncNet's.
5. **Speed edits (causal).** On TalkVid r076 vs r132 (both edited, so the double-processing confound in r1null does not apply), within-clip change in score per unit log speed, in English SD units: PJ-G at most half of SyncNet's, CI excluding SyncNet's value.
6. **Compute.** Trainable parameters and per-clip cost reported against SyncNet, StableSyncNet and Synchformer.

## Reading the result
- Outcomes 1, 2 and 3 pass: the paper's fix is PJ, with the calibration and English-only training as the two parts that need ablation support (synA and raw vs z isolate them).
- 3 passes but 1 fails: calibration alone equalises false accepts but not false rejects; the remaining gap is lower evidence per clip, which feeds the sequential (read until confident) judge.
- 2 fails: the frozen-feature judge loses evidence; next step is training the visual encoder end to end on more multilingual data.
- Any result that looks too good: check cohort leakage (same speaker in cohort), swap pairing, and that shifts are applied in the right direction (pred must track audio_shift) before reading it.

## Budget
About 6 GPU-h on a 24 GB slice for features, 7 training runs and scoring [estimate]. CPU analysis in the cloud.
