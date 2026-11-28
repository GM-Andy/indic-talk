# PJ first results: TalkVid 577 (exploratory)

**Correction, 28 Nov 09:10 UTC.** Sections 1 and 2's improvement does not hold. English TalkVid clips carry more real AV offsets than Japanese ones (best lag off zero in 34% vs 22%), and every fixed-lag score (distance at zero, PJ) is punished for them. On clips whose best lag is at zero, the Japanese gap is LSE-C 1.41, distance at zero 1.85, PJ 1.14 SD. On VoxBlink2 dev, PJ (0.60) does not beat SyncNet embeddings (0.66). See `BIAS_TAXONOMY.md`. Sections 3 and 4 stand.

28 Nov 2026, 07:30 UTC. Exploratory: TalkVid 577 clips were used in earlier work, so these numbers generate hypotheses. The confirmatory set (VoxBlink2 dev, then test and split B) is still running. Source: `results/tv577/` (scores, `combined_r100.csv`, `analysis_combined/`, `speed_slopes.csv`).

Setup: in-sync = r100 clips (604 clips, 435 speakers; en 126, hi 123, ja 124, ko 106, zh 125). Negatives = another speaker's audio (official judges: the existing same-language swaps; PJ and SyncNet-emb: one cohort clip). Speaker-clustered bootstrap, 95% CIs. PJ = Granger head, z score, primary arm (English-only training), mean of 3 seeds unless a seed is named.

## 1. The Japanese gap shrinks in two steps (artefact, see correction)
| Judge (same clips) | ja gap, English SD | ja false rejects minus en, threshold rejecting 10% of en |
|---|---|---|
| SyncNet LSE-C (official pipeline) | 1.49 [1.15, 1.92] | +51 points [28, 69] |
| Same SyncNet embeddings, at-zero score vs cohort (`syncnet_emb` z) | 0.59 [0.35, 0.90] | -4 [-10, 21] |
| PJ Granger head (3 seeds) | 0.37 [0.14, 0.71] | -0 [-8, 13] |
| StableSyncNet | 0.65 [0.42, 0.94] | +7 [0, 22] |

Paired differences: LSE-C minus SyncNet-emb 0.89 SD [0.54, 1.34]; SyncNet-emb minus PJ 0.22 [0.05, 0.38] (Korean 0.26 [0.08, 0.42]; Chinese and Hindi not different).
Reading (withdrawn): most of LSE-C's Japanese gap is not in SyncNet's embeddings. It enters through how the score is computed (or through extraction details); `bk-pj-lsec` splits this into padding, offset search and median subtraction. PJ removes a further, significant part.

## 2. Discrimination is kept
Swap AUC, PJ seeds 0 and 1: 0.97 to 0.99 in every language (LSE-C 0.97 to 1.00, StableSyncNet 0.96 to 0.99, Synchformer p_true 0.62 to 0.78). Seed 2 is weaker on Hindi and Chinese (false rejects at 1% FA 18% and 15%). Seed variation is real and is reported.

## 3. Training language reproduces the familiarity effect inside PJ
Same architecture and frozen inputs, trained on English plus Japanese instead of English only: ja gap 0.37 becomes -0.32 [-0.57, -0.02] (Japanese now scores above English); ko -0.23. Confound: the en+ja arm has twice the training clips. Matched-size arms (en-only, ja-only, half-half, 2,200 clips, 3 seeds) are queued (`bk-pj-lang-*`).

## 4. Speed edits do not flatten
Within-clip change from r076 to r132 per log speed (z, English SD): SyncNet-emb +0.62 [0.53, 0.70]; PJ Granger -0.71 [-0.84, -0.58] (seed 0), the opposite sign and similar size. PJ fails preregistered outcome 5. Likely cause to check: PJ was trained on natural-speed speech, and both edits are time-stretched (RIFE frames, atempo audio), so the edit itself moves PJ's score. Not a clean articulation test for a learned predictor.

## 5. Not yet known
VoxBlink2 dev (confirmatory under the prereg), the LSE-C split, the matched training-language arms, and every comparison on the rebuilt TalkVid and MultiTalk design clips.
