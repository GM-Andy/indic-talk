# Preregistration: encoders or design?

Written 2 Dec 2026, committed before any run of the arms below. Code: `scripts/extract_speech.py`,
`scripts/train.py` (arms `BiEncoder-1D-SpEN`, `-AllEN`, `-AllEN-HuBERT`), `scripts/train_sfhead.py`,
`articsync/sfhead.py`, `hpc_next/95_encdesign_part.sbatch`, tasks `hpcq/backlog/encdesign.json`.

## Question

ArticSync shows no evidence of a language effect on clean held-out video, where SyncNet and Synchformer
(LRS3) do. Its encoders were pretrained on far more, and more multilingual, data than either judge
(MMS-300M: 1,400+ languages; MultiVSR: 13 languages on top of the English-trained VTP front end).
Is the small language gap a property of those encoders, or of ArticSync's design (per-clip
normalisation, a dot product at each delay, near/far log-odds score, training on in-sync, shifted and
wrong-speaker pairs)?

## Cells

All cells train on Split-A (English, Japanese, Hindi), same clips, language-balanced batches, the same
pixel augmentation on half the samples, seeds 0, 1, 2. Encoders stay frozen.

| | ArticSync head | Synchformer head |
|---|---|---|
| Multilingual encoders: VTP + MultiVSR lips, MMS speech | `BiEncoder-1D` (exists) | `SF-ML` |
| English-only encoders: VTP lips, wav2vec 2.0 Large LV-60k + LS-960 speech | `BiEncoder-1D-AllEN` | `SF-AllEN` |

Lip and speech separately, ArticSync head: `BiEncoder-1D-VTPOnly` (English lips, MMS; exists) and
`BiEncoder-1D-SpEN` (both lip encoders, English speech).
Robustness: the English cell with HuBERT Large (LL-60k + LS-960) instead of wav2vec 2.0
(`BiEncoder-1D-AllEN-HuBERT`, `SF-AllEN-HuBERT`).
Reference rows, not cells: the released Synchformer checkpoints (AudioSet, LRS3), trained on other data.

Encoder facts the design rests on. VTP is pretrained on English lip reading; MultiVSR trains a
Transformer on frozen VTP features (Prajwal et al., ICASSP 2025, section IV). wav2vec 2.0 Large LV-60k
and HuBERT Large have the same architecture as MMS-300M (24 layers, 1024-d); all three are CTC fine-tuned
(MMS on 1,130 languages, the English pair on LibriSpeech). Every speech encoder is read at layer 15 and
pooled 50 to 25 Hz the same way. No layer search for any encoder.

Synchformer head: Synchformer's synchronisation module ported from its code (projection to 768-d,
LayerNorm per stream, [OFF, video, MOD, audio] with a learned position embedding, 3 blocks, 8 heads,
offset classifier on the OFF token), trained as Synchformer is, with cross-entropy over offsets drawn
uniformly and no wrong-speaker pairs. Forced changes: 25 fps per-frame tokens, a 2 s window (every test
clip is at least 2 s), 31 classes of 1 frame over +-15 frames. A clip's score is the log-odds that the
offset is within +-2 frames, averaged over windows covering the clip. It gets raw features (its own
LayerNorm), not ArticSync's per-clip normalisation.

## Tuning

ArticSync-head arms keep the published hyperparameters (2,800 steps, batch 64, lr 6e-4); none are tuned
for the new encoders. Synchformer-head arms: 6,000 steps, batch 64, AdamW with weight decay 0.01, 300
warmup steps then cosine, checkpoint with the lowest Split-A validation loss. Learning rate from
{5e-5, 1.5e-4, 4.5e-4}, chosen separately for `SF-ML` and `SF-AllEN` with seed 0 by the lowest mean
false rejection (`mfrr_swap_1pct`) over the two dev sets and all their conditions. `SF-AllEN-HuBERT`
uses the `SF-AllEN` choice. Nothing is chosen on held-out data.

## Test

Split-B1 (VoxBlink2, 965 held-out speakers, en/hi/ja/ko/zh) and the six-language set (es/en/pt/ru/ar/fr,
never trained on), scored once after all arms are trained and the learning rates fixed. Split-B2 stays
sealed. All arms are scored on the same clips (clips missing any encoder's features are dropped for all).

Metric: false rejection of real clips at the threshold that accepts 1% of English wrong-speaker pairs in
the same condition (`mfrr_swap_1pct`), per language. Intervals: 1,000 speaker-level bootstrap resamples,
paired across arms. Seeds: decisions per clip averaged over seeds 0-2 for the language tests; seed spread
reported.

Primary outcome: the language gap G = false rejection on non-English clips minus on English clips,
Split-B1, clean video. Secondary: per-language false rejection; the label-shuffle tests of
`scripts/language_bias_test.py` (spread, chi-square, non-English/English ratio); G on the six-language
set; G under 8 fps, H.264 CRF 34 and mouth 75% covered; overall false rejection; accepted 5-frame shifts.

## Predictions and decision rule

Encoder effect = mean of G over the two multilingual cells minus over the two English cells.
Head effect = mean of G over the two Synchformer-head cells minus over the two ArticSync-head cells.
Interaction = (G[SF-AllEN] - G[SF-ML]) - (G[AllEN] - G[BiEncoder-1D]). All with paired bootstrap CIs.

An effect matters if its 95% CI excludes 0 and its point estimate is at least 3 points. It is absent if
its CI lies within +-3 points. Otherwise the result is inconclusive and we say so.

- If the encoders carry it: encoder effect matters, head effect absent; `BiEncoder-1D-AllEN` shows a
  language gap (G CI above 0, ratio test p < 0.05) and `SF-ML` does not.
- If the design carries it: head effect matters, encoder effect absent; `BiEncoder-1D-AllEN` shows no
  language gap and `SF-ML` does.
- Both matter, or one only through the other (interaction CI excludes 0): we report both, with the
  lip/speech split from `-VTPOnly` and `-SpEN` saying which encoder carries the encoder effect.

What would make us distrust the result: an English-encoder cell whose overall false rejection is far
above every other cell (the encoder is weak, not biased); a Synchformer-head cell that does not learn
offsets on dev (offset accuracy within 1 frame below 50%, then the head is undertrained and we report it
as a failed reproduction, not as evidence about design).

## Second wave: Synchformer's own encoders (the pretraining-matched comparison)

Requirement (Tanmay, 2 Dec): a claim that a head is better must hold with the pretraining data of every
component matched. The cleanest match to Synchformer is its own encoders. Both heads are retrained on
Split-A on top of Synchformer's frozen stage-1 extractors (MotionFormer on RGB, AST on audio, 768-d each),
from the LRS3 checkpoint (English talking faces, primary) and the AudioSet checkpoint (secondary):
`BiEncoder-1D-SFEnc-LRS3`, `SF-SFEnc-LRS3`, `BiEncoder-1D-SFEnc-AS`, `SF-SFEnc-AS`
(`scripts/extract_synchformer_feats.py`; every 16-frame segment of the clip, stride 8, tokens mapped back
to 25 fps). The Synchformer-head learning rate is chosen on dev as in the first wave.

Head comparison, reported for each encoder set (multilingual, English-only, Synchformer LRS3, Synchformer
AudioSet): ArticSync head minus Synchformer head on overall false rejection, on G, and on accepted
5-frame shifts, with paired CIs. "Our design is stronger" is claimed only for an encoder set where the
ArticSync head is better on false rejection and no worse on G (CI of the difference within +3 points),
and the write-up names the encoder set. A win that holds only with the multilingual encoders is reported
as an encoder effect, not a design advantage.

## Budget

English speech features: about 2 GPU-hours. Training: 15 ArticSync-head runs (minutes each) and about 25
Synchformer-head runs (about 15 minutes each). Synchformer-encoder features: about 4 GPU-hours. Evaluation: about 2 GPU-hours. Under 25 H200-hours total.

## Amendment, 2 Dec 2026, before any run: head, objective and scoring on the same encoders

The professor's question is narrower than the 2x2: with the encoders fixed (MultiVSR + VTP lips, MMS
speech), does ArticSync's design add anything over Synchformer's and SyncNet's? A ladder of arms isolates
the three parts of the design. All train on the same Split-A clips with the same augmentation.

| Arm | Head | Objective | Score |
|---|---|---|---|
| `SN-ML` | SyncNet (5-frame streams, Euclidean distance) | contrastive, in-sync vs randomly shifted | median minus min |
| `SN-ML+LO` | same weights | same | near (delay within 2 frames) against far (4 or more) |
| `SF-ML` | Synchformer transformer | offset cross-entropy | mass within +-2 frames |
| `SF-ML+LO` | same weights | same | ArticSync log-odds |
| `SF-ML-Obj` | Synchformer transformer + no-sync state | ArticSync clip-level terms (shifted and wrong-speaker pairs) | ArticSync log-odds |
| `BiEncoder-1D` | ArticSync (per-clip normalisation, dot product per delay) | ArticSync | ArticSync log-odds |

`SF-ML` to `SF-ML+LO` is the scoring effect, `SF-ML+LO` to `SF-ML-Obj` the objective effect, and
`SF-ML-Obj` to `BiEncoder-1D` the architecture effect. `SF-ML-Obj` drops two ArticSync loss terms: the
frame-level InfoNCE (the transformer has no per-frame embeddings) and the degraded-view term (cost).
SyncNet head: each stream's convolutional trunk becomes a two-layer MLP on the 5-frame feature window;
SGD with momentum 0.9 and a learning rate decaying log-linearly by 100x, as SyncNet; negatives shift the
audio by 3 to 50 frames.

Changes to the plan above, all fixed now, before any of these arms is trained or scored. All GPUs are
busy, so these heads train on CPU. Every Synchformer- and SyncNet-head learning rate (all arms, including
`SF-AllEN` and the second wave) is chosen by the lowest Split-A validation loss of seed 0, not by dev false
rejection; grids: Synchformer head {5e-5, 1.5e-4, 4.5e-4}, SyncNet head {1e-3, 1e-2, 1e-1}. The
preliminary report (for 3 Dec) uses seeds 0 and 1 for every arm, clean video only, and scores
wrong-speaker pairs for English clips only (all the 1% rule needs). It reads Split-B1 and the six-language
set once, for this ladder; nothing is changed after that look, and the seed-2 numbers are added later
under the same rules. Decision rule for each step of the ladder: as above (matters if the paired CI
excludes 0 and the point estimate is at least 3 points), on pooled false rejection and on G.
Learning-rate grid rule (added 3 Dec, after seeing only Split-A validation losses): if the lowest
validation loss falls at the edge of a grid, the grid is extended by factors of about 3 in that direction
until the choice is interior. The SyncNet-head grid chose 1e-1, its upper edge, so 3e-1 and 1 were added.

## Amendment, 3 Dec 2026: shift-then-encode training for the Synchformer and SyncNet heads

The first preliminary run showed the Synchformer-style head rejecting about 90% of real Split-B1 clips at
the 1% rule. `scripts/debug_sfhead.py` traced it: trained on windows sliced from one feature sequence, the
head finds 5-frame shifts on such slices (about 40% within one frame, as on validation) but not on the
evaluation candidates, whose audio is shifted as a waveform and then encoded (8-17%). Slicing leaves cues of
absolute position from the contextual encoders in both windows, and the head matches those. Synchformer
itself shifts the raw signals before its encoders, so its recipe is shift-then-encode. New arms
`SF-ML-WS`, `SF-ML-Obj-WS`, `SN-ML-WS` (+LO scoring variants) train on training audio shifted and then
encoded by MMS (`scripts/extract_shifted_train.py`, 8 offsets per clip drawn once from +-1..15), with
wrong-speaker windows at the video window's own position. The slicing arms stay in the report. Everything
else (grids, selection by validation loss, seeds 0-1, clean video, English-only wrong-speaker pairs) is as
in the first amendment. ArticSync keeps its published recipe.
