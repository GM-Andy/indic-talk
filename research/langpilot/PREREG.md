# Preregistration: does a sync judge's language bias follow its training language? (pilot)

Written 7 Dec 2026, before any pilot clip is downloaded or any judge is trained. Plan doc: experiment 5
(Interspeech 2027 plan, 7 Dec). Code: `langpilot/`, `hpc_next/99_langpilot.sbatch`,
`hpcq/login/langpilot_download.sh`, tasks `hpcq/backlog/langpilot.json`. Status: exploratory pilot that
decides the 23 Dec gate (Long vs regular track). A confirmatory version, if run, gets its own
preregistration and is read on wave 2.

## Question
SyncNet rejects in-sync Japanese far more often than English (finding 1). AV-HuBERT checkpoints trained
on English score Japanese 1.9 to 2.3 SD lower, and one trained on Japanese scores it 1.0 SD higher
(finding 4: four checkpoints, one run each, no control). Is the training language the cause? We train
the same judge from scratch on English-only, Japanese-only and mixed data, matched in speakers and hours,
and measure each judge's Japanese-minus-English gap on the same held-out speakers.

## Hypotheses
- H1 (primary): the Japanese gap follows the training language. D = gap_ja(JA) - gap_ja(EN) > 0.
- H2: full crossover: gap_ja(EN) < 0 and gap_ja(JA) > 0.
- H3: the mixed arms fall between: gap_ja(EN) < gap_ja(MIXa), gap_ja(MIXb) < gap_ja(JA).
- E1 (exploratory): on Korean and Chinese, unseen by every arm, D_ko and D_zh are smaller than D.
gap_L = (mean conf_L - mean conf_en) / SD(conf_en), within one judge. conf is SyncNet's confidence
(median minus minimum of the distance curve over audio offsets -15..+15 frames), the LSE-C quantity.

Why a crossover design: if Japanese clips were simply harder (video quality, framing, speaking style),
every arm would score them lower and D would be near 0. Only a familiarity effect flips with the
training language. This rules out clip difficulty without having to measure it.

## Data (VoxBlink2, annotations CC BY-NC-SA 4.0; clips never committed)
Counted 7 Dec from VoxBlink2's Whisper labels (asr_res): Japanese 159,846 utterances, 256 h of speech in
all of VoxBlink2; English 4.35 M utterances, 7,286 h. Most Japanese speakers are already committed to
held-out sets (wave 1 split B, wave 2, dev). Training may only use speakers with sha1(spk) even, outside
wave 1 split B, wave 2, the dev set and every bilingual sample, with >= 90% of their labels in the
language. That leaves 152 Japanese speakers with 10,054 utterances >= 1.6 s, 19.0 h: Japanese caps the
design. The 152 English partners are listed with 21.6 h. VoxBlink2 gives several utterances of a video the
same start time (often 0.000) in about a third of videos; those starts cannot all be right. Partners were
chosen with these utterances excluded; they were then added back, because the face check below drops any
clip whose start time does not match the face track.
- Pairs: each Japanese speaker gets one English partner (seeded order) with enough English. After
  download and cropping, pair i gets budget H_i = min(usable ja hours of speaker i, usable en hours of
  partner i); each side contributes H_i.
- Arms (same number of speakers, same hours): EN = all partners; JA = all Japanese speakers; MIXa =
  Japanese speaker for half the pairs (sha1(pair) even), English partner for the rest; MIXb = the
  complement of MIXa. MIXb vs MIXa is the null control: same language mix, other speakers.
- Expected size [estimate]: about 11 h per arm after losses (wave 2 kept 76% of clips). Wav2Lip's
  sync expert, this architecture, was trained on LRS2 train-val, 29 h, so ours sees about 40% of that.
- Evaluation: the 300 dev speakers (75 each of en, ja, ko, zh; eval_vb2_dev.csv), up to 8 utterances
  each, >= 3 s, labelled in the speaker's language, round-robin over videos: 2,315 clips. Disjoint from all
  training speakers and videos. Wave 2 and Split B are not touched.
- All clips go through one pipeline: android client (360p on the HPC login node), 25 fps, VoxBlink2's
  per-frame face track scaled to our frame and smoothed over 5 frames, square crop, 96x96, lower half.
  Face check (added 7 Dec after a contact sheet of the first crops, before any training): OpenCV's Haar
  detector must find a face overlapping the track box in >= 3 of 5 evenly spaced frames. The first crops
  held cuts, captions, scenery and animated characters (VTubers) where the track had no real face.
  Pass rates are reported per language and arm, since the rule could remove more of one language.

- As built (8 Dec, before any training): downloads kept 13.9 h ja and 17.5 h en; the face check passed
  73% of ja and 76% of en training clips and 62 to 71% of evaluation clips per language. Pairs with a
  matched budget under 60 s are dropped (build_arms.py rule): 80 pairs, so each arm has 80 speakers and
  9.1 h (EN 3,636 clips, JA 4,350, MIXa 4,070, MIXb 3,916). Evaluation: about 400 clips per language.

## Model and training (identical for every arm and seed)
A network adapted from Wav2Lip's colour SyncNet (5 frames of the lower half face vs 16 mel frames, 14.1 M parameters; see the correction at the end), from
scratch, BCE on cosine similarity. Positives: aligned windows; negatives: the video window moved by 2 to 15
frames within the clip. Adam, lr 1e-4, batch 256, bf16, fixed step budget, last checkpoint evaluated.
Seeds 0, 1, 2 in every arm (init and batch order; the data are identical across seeds).
Smoke (before the 12 runs, on MIXa with seed 99, not part of any result): checks loading, speed and
memory, and fixes the step budget (STEPS) as the point where offset accuracy on the Korean and Chinese
dev clips stops improving, capped at 60k. Korean and Chinese are unseen by every arm, so the choice cannot
favour one arm. The Japanese and English scores of the smoke run are not looked at.

Smoke result (8 Dec, MIXa seed 99, 60k steps on a 24 GB rtx slice, 0.07 s/step, 14 GB peak): Korean +
Chinese offset accuracy (within 1 frame) rose to 0.62 by 12k steps, peaked at 0.65 at 32k (3-point mean
0.63 at 30k to 32k) and drifted down to 0.60 by 60k while training loss kept falling. STEPS = 30,000.
Compute: rtx slices under the faculty association instead of the H200 (same code, the data fit in 24 GB).

## Validity (checked before reading any gap)
A run is valid if its offset accuracy (within 1 frame) on Korean plus Chinese dev clips is >= 40%
(chance is about 10%). Invalid runs are reported. If any arm has fewer than 2 valid seeds, the pilot is
not read: training is fixed on the smoke arm and every arm is rerun.

## Amendment 1 (8 Dec, before any evaluation clip was scored)
With Wav2Lip's loss (BCE on the cosine itself), 8 of the 12 runs never left chance (training loss 0.693
for all 30,000 steps): every JA, MIXa and MIXb run except MIXb seed 2, which began to learn near 28k.
All three EN runs learned (loss 0.39 to 0.45). The smoke run (MIXa, seed 99) had learned by 2k steps,
so escaping the plateau depends on the seed and, it seems, on the data. Per the validity rule the
pilot is not read. Fix, chosen on MIXa seeds 0 to 2 with Korean and Chinese validation only: BCE on
s * cos + b with a learnable scale s (init 10) and bias b (init -5), as contrastive sync judges use.
All 12 runs are then redone with it. Exploratory note, not a result: from scratch, English-only data
escaped the plateau in 3 of 3 seeds, the other arms in 1 of 9.

## Amendment 2 (8 Dec, before any evaluation clip was scored)
The logit head learned on MIXa seeds 0 and 1 (final loss 0.49 and 0.43; Korean plus Chinese offset
accuracy 0.64 and 0.62) but not on seed 2 (loss 0.694, accuracy 0.07). Two seeds of three is not enough:
a run stuck at chance would decide its arm's gap. Data check (training clips, 300 per language): the
smoke judge, which learned, finds the offset within 1 frame on 74% of Japanese and 77% of English
clips, so Japanese clips carry sync signal and the plateau is an optimisation problem. (The EN seed 0
judge gets 57% on Japanese and 89% on English training clips; exploratory, not a result.)
Fix 2, chosen on JA and MIXa seeds 0 to 2 with Korean and Chinese validation only: multi-way matching
(`--head mw`; Chung et al., "Perfect match", ICASSP 2019). Each audio window is scored against the
in-sync video window and 4 video windows shifted by 2 to 15 frames in the same clip; softmax
cross-entropy over s * cos with a learnable scale s (init 10). Batch 128 audio windows (640 video
windows), 30,000 steps. The architecture and the confidence readout are unchanged. If it learns on all
six runs, all 12 runs are redone with it; if not, the pilot reports that training from scratch on
9 hours does not reliably converge, and no gap is read.
Outcome (8 Dec, still before any evaluation clip was scored): `mw` learned on JA seeds 0 to 2 (training
loss 1.61 at the start, 0.46 to 0.61 at 30,000 steps; Korean plus Chinese offset accuracy 0.57 to 0.59).
The three MIXa runs crashed at start-up on a corrupted shared compiler cache, not in training; each job
now gets its own cache. Since the six-run check is half done, the remaining nine runs (EN, MIXa, MIXb,
seeds 0 to 2) start now with the same settings and validation logging, and the MIXa runs complete the
check. The three JA check runs are the JA arm: they used the exact rerun settings. If any run fails
the validity gate, the rule above applies.

## Analysis (langpilot/analyze.py, run once on permuted language labels first)
Per run: gap_L, FRR_L (share of L clips below the 10th percentile of English conf), offset accuracy.
Arm values are seed means. 95% CIs by cluster bootstrap over evaluation speakers (4,000 draws, the same
draw for every run, so arms are paired). Reported: D, D_null, D_frr, D_ko, D_zh, the three seed-pair
values of D, and every per-run number. No test-split read: the dev speakers are the pilot's test.

## Decision rule for the 23 Dec gate
"Bias follows training language" if all hold: D >= 0.3 SD; its 95% CI excludes 0; all three seed pairs
give D > 0; |D| > 2 |D_null|. Then: scale to 5 seeds, add a second architecture, and confirm on wave 2
under a new preregistration; the paper goes for the Long track. Otherwise: report the null with its CI
(the minimum detectable D is about 0.5 SD [estimate: speaker-bootstrap SE about 0.15 to 0.2 per run]),
drop the causal claim, and submit a regular paper. If H1 holds but H2 fails (both arms penalise Japanese),
the claim is "training language shifts the bias", not "causes" it.

## Budget
GPU: 1 smoke (about 2 H200-h) + 12 runs (about 1.5 H200-h each, 4 packed per H200) + eval (1 H200-h):
about 25 H200-h. CPU: cropping about 30k clips. Login node: about 7k video requests. Calendar: downloads
8 to 11 Dec, runs 12 to 16 Dec, readout by 18 Dec, well before 22 Dec. Over 2x the GPU budget means stop
and reassess.

## Known limits
One architecture in the pilot. 360p sources. Whisper language labels are VoxBlink2's own. Japanese speaker
count (about 150) limits the arm size; we cannot grow it without touching held-out speakers.

## Correction (9 Dec)
The network is adapted from Wav2Lip's colour SyncNet, not identical to it: one 512-channel residual block
instead of two in the face tower, and padding 1 in the second-last 3x3 convolution, with adaptive pooling
at the end. Found when loading Wav2Lip's released expert. Results are unaffected; the description is fixed.
