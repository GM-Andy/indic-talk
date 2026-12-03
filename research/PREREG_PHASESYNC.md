# Preregistration: PhaseSync, a judge that reads timing and not articulation strength

Written 2 Dec 2026, committed before any run of the arms below. Code: `articsync/phase.py`, arch `phase` in
`articsync/model.py`, arms `PhaseSync*` and `*-TrainEN` in `scripts/train.py`, `hpc_next/96_phasesync_part.sbatch`,
tasks `hpcq/backlog/phasesync.json`. Builds on `research/PREREG_ENCODER_DESIGN.md` (same data, splits, seeds,
metric and features) and does not change any of its arms.

## Question

Can a sync judge be built so that its decision does not depend on how much articulation evidence a clip
carries, or on its speaking rate, and does that remove the language gap without large multilingual encoders?

## Why this design (what we measured, and the known idea that answers it)

1. Judge confidence mixes sync with evidence quality: in SyncNet the Japanese gap sits in kappa, the amount of
   usable lip-audio evidence, not in signal size or a static offset (internals I1, I2). ArticSync's head is a
   plain cross-correlation over delays with one null threshold shared by all clips, so a clip with weaker
   correlation at the true delay scores lower even when the peak is clearly at zero.
2. Speaking rate changes the autocorrelation of both streams. With a plain cross-correlation, the spread of the
   wrong-speaker curve, and so the false-accept rate at a fixed threshold, depends on rate.
3. Training language moves the gap (crossover +4.2 [+0.7, +7.6]); frozen multilingual encoders under a linear CCA
   readout are still biased (ratio 2.02, p = 0.003).

Known ideas applied, named as such:
- GCC-PHAT (Knapp and Carter 1976; learned front ends: Berg et al., Interspeech 2022). Divide the cross-spectrum
  by its magnitude, so only phase agreement across modulation frequencies remains. Under wrong-speaker pairs the
  phases are independent, so the null distribution of the curve no longer depends on either stream's spectrum
  (rate) or size (evidence). beta-PHAT divides by |C|^beta; beta = 0 is the plain correlation ArticSync uses.
  We found no use of PHAT, or of any spectral whitening, in an audio-visual or lip-sync judge (searched 2 Dec:
  PVSync 2610.09223, Align Then Reason 2610.00825, BioLip 2604.16808, SyncNet, Synchformer, VocaLiST). Full
  novelty audit goes in `lit/novelty.md` before any novelty claim.
- Studentised readout: centre and scale the curve by its own far delays (per-clip self-calibration).
- Gradient reversal (Ganin and Lempitsky 2015) against a training-language classifier on the channel series.
Note: differencing the features ("rate of change") is a linear filter applied to both streams; full PHAT
removes it exactly, so it is not a separate component.

Synthetic check before any real data (`/tmp`, not a result; latent band-limited articulation, language B twice
the rate and 2/3 the visual evidence of A, 400 clips each, threshold at 1% wrong-speaker FAR on A, no training):
plain correlation with a fixed null: FRR A 0.0 / B 26.5, FAR on B 0.0 (miscalibrated); PHAT: FRR 8.2 / 7.5,
FAR 1.0 / 1.2; PHAT + studentised 21.5 / 14.8; studentised alone 27.0 / 3.8. So PHAT is the core part, and
the studentised readout is an ablation, not the default.

## Model

Frozen encoder features (per-clip delta-RMS normalised as in ArticSync) -> per stream a stem (linear, depthwise
temporal conv, LayerNorm) -> K = 32 scalar channels, each standardised over the clip -> multichannel cross-spectrum
summed over channels, band 0.5-10 Hz, divided by |C|^beta -> curve over delays -15..+15 frames -> the same
lag/null log-odds score as ArticSync (delta_in 2, delta_out 4 at scoring). Same losses as ArticSync (frame InfoNCE,
lag-or-null posterior, log-odds, degraded-view) plus the adversary (weight 0.3, DANN ramp). 0.80 M trainable
parameters with both lip encoders, 0.61 M with VTP only (ArticSync: 0.86 M). Hyperparameters are ArticSync's
(2,800 steps, batch 64, lr 6e-4); none tuned.

## Comparisons, all data-matched (Tanmay's rule, 2 Dec: count the pretraining data of every component)

C1, same frozen encoders under every head. Each row shares identical features, so pretraining data is equal:

| Encoders | dot product (ArticSync head) | Synchformer head | PhaseSync |
|---|---|---|---|
| VTP + MultiVSR lips, MMS speech | `BiEncoder-1D` | `SF-ML` | `PhaseSync` |
| VTP lips, wav2vec 2.0 LV-60k + LS-960 (English only) | `BiEncoder-1D-AllEN` | `SF-AllEN` | `PhaseSync-AllEN` |
| VTP lips, HuBERT Large (English only) | `BiEncoder-1D-AllEN-HuBERT` | `SF-AllEN-HuBERT` | `PhaseSync-AllEN-HuBERT` |
| Synchformer's own encoders, LRS3 checkpoint (primary match) | `BiEncoder-1D-SFEnc-LRS3` | Synchformer as released | `PhaseSync-SFEnc-LRS3` |
| Synchformer's own encoders, AudioSet checkpoint | `BiEncoder-1D-SFEnc-AS` | Synchformer (AudioSet) | `PhaseSync-SFEnc-AS` |

The English-only rows use less pretraining data than Synchformer's own encoders (Kinetics/ImageNet video,
AudioSet audio, then LRS3) on the audio side, and are English-only on both sides.

C2, English-only everything: English encoders and Split-A English clips only (`PhaseSync-AllEN-TrainEN`,
`-TrainEN-Plain`, `BiEncoder-1D-AllEN-TrainEN`). No non-English audio or video anywhere in the pipeline, so
any small gap here cannot come from exposure.

The Synchformer-encoder rows use exactly Synchformer's pretraining; there PhaseSync and the dot product are trained
on Split-A, while released Synchformer saw LRS3 only. Following PREREG_ENCODER_DESIGN, "design is stronger" is
claimed only per encoder set, and the Synchformer-encoder LRS3 row is the primary one for that claim.

C3 (later, not part of this decision): SyncNet v2's towers fine-tuned end to end with the PhaseSync head against
SyncNet's own head on the same clips.

Ablations (C1 multilingual and English rows): `-Stud` (+ studentised), `-NoPHAT` (beta 0), `-NoAdv`,
`-LearnBeta`, `-Plain` (beta 0, no adversary: the channel stem under a dot product).

## Tuning (dev only)

Dev sets: TalkVid dev and VoxBlink2 dev, all conditions, as in PREREG_ENCODER_DESIGN. One choice is made on dev,
with seed 0: the default readout, `PhaseSync` vs `PhaseSync-Stud`, by lower mean `mfrr_swap_1pct` over both dev
sets and all conditions. The chosen readout is used for every PhaseSync cell. Nothing else is tuned.

## Test

Split-B1 (VoxBlink2, 965 held-out speakers, en/hi/ja/ko/zh) and the six-language set, scored once, jointly with
the encoder-design arms, after all dev choices of both preregistrations are fixed. Split-B2 stays sealed.
Metric: false rejection of real clips at the threshold accepting 1% of English wrong-speaker pairs in the same
condition (`mfrr_swap_1pct`), per language; 1,000 speaker-level bootstrap resamples, paired across arms; decisions
averaged over seeds 0-2; seed spread reported; failed or diverged seeds reported.

## Hypotheses and decision rules

G = non-English minus English FRR on Split-B1 clean. An effect "matters" if its 95% CI excludes 0 and the point
estimate is at least 3 points; "absent" if the CI lies within +-3 points; otherwise inconclusive.

- H1 (fair win). On Synchformer's own LRS3 encoders (primary) and on English-only encoders (secondary), PhaseSync
  has lower overall FRR than every other scoring method on the same encoders (dot product; Synchformer's head or
  released Synchformer), paired CI excluding 0, and |G| no larger than theirs.
- H2 (no language gap without multilingual encoders). G for PhaseSync-AllEN is absent, and its label-shuffle
  test (`language_bias_test.py`) gives p >= 0.05.
- H3 (mechanism). Within the English row, PHAT is what does it: G(-NoPHAT) - G(PhaseSync) matters. Same for
  mouth 75% covered, where ArticSync's gap returns (p = 0.003) and evidence is lowest.
- H4 (no exposure needed). G for PhaseSync-AllEN-TrainEN is absent, while BiEncoder-1D-AllEN-TrainEN shows G > 0.
- Calibration check (by construction claim): per-language wrong-speaker false-accept rate at the English 1%
  threshold. PhaseSync should keep every language within [0.5%, 2%]; we report it for every arm.

If H1 fails but H2-H4 hold, the claim is "an unbiased judge at equal accuracy", not "better". If H2 fails,
PhaseSync does not remove the bias and we say so. If PhaseSync's dev offset accuracy within 1 frame is below 50%,
it has not learned and the result is reported as a failed training, not as evidence.

Things that would make us distrust a win: overall FRR far below every other cell (check for leakage between the
shifted and swapped pairs, and that the eval uses the same clips for every arm); a gap closed only because English
FRR rose; seed spread larger than the effect.

## Budget

Training: 22 PhaseSync/TrainEN arms x 3 seeds, a few minutes each on a slice (about 5 GPU-hours). Dev eval about
2 GPU-hours, held-out eval with bootstrap about 3 hours. Under 15 GPU-hours.

## Dev outcome (3 Dec 2026, exploratory, seed 0, dev only)

Mean `mfrr_swap_1pct` over both dev sets and all conditions: BiEncoder-1D 5.11, PhaseSync-Plain 8.01,
PhaseSync-NoPHAT 8.83, BiEncoder-1D-AllEN 8.99, PhaseSync-AllEN-Plain 16.30, PhaseSync-Stud 50.55,
PhaseSync 56.71, PhaseSync-AllEN 52.40, PhaseSync-AllEN-TrainEN 46.08. The readout rule picks `-Stud`, but every
full-PHAT arm is far worse than the dot product on the same encoders. Offset accuracy within 1 frame is about 50%,
so timing is learned; the sync score is what fails. As run, H1 cannot hold for full PHAT. Leading explanation
(being tested, not established): heads train on 56-frame windows and dev scores whole clips, and the PHAT curve's
noise floor and scale change with clip length while the null is a constant. Diagnosis task `ps-devwin-*` scores the
same checkpoints on 56-frame windows averaged per clip (`PHASE_EVAL_WIN=56`). This is an amendment for diagnosis;
any new readout chosen from it is selected on dev only and gets its own prereg before held-out use.

Diagnosis result (3 Dec, seed 0, clean condition, mean of both dev sets; FRR all / gap = mean non-English minus English):
scoring on 56-frame windows roughly halves full PHAT's error (PhaseSync 49.1 / 9.8 whole clip, 23.0 / 4.7 windowed;
PhaseSync-AllEN 27.0 / 3.3 to 23.6 / 1.8) but leaves it far behind the plain correlation (PhaseSync-Plain 5.9 / 4.0
whole, 3.9 / 2.4 windowed; BiEncoder-1D 3.6 / 3.1; BiEncoder-1D-AllEN 6.7 / -0.2). So length mismatch is part of the
failure, and PHAT itself is the rest: lip-audio coherence is low, and PHAT gives every frequency equal weight,
including incoherent ones (the known weakness of GCC-PHAT at low SNR). Next, exploratory: Hannan-Thomson
(maximum-likelihood GCC) weighting, `PhaseSync*-HT`, chosen on dev only. Windowed scoring is reported as its own
readout, not substituted silently.

## External benchmark: LRS3 on Synchformer's own protocol (added 3 Dec, before any LRS3 run)

`scripts/lrs3_sf_protocol.py`. Synchformer's test list and fixed offsets (21 classes, -2 to +2 s, 4.8 s crop),
full-face LRS3 pretrain clips from a mirror that holds 3,821 of the 5,966 test clips; coverage is reported with every
number. Released Synchformer (LRS3 and AudioSet checkpoints) runs first with its own transforms as the reproduction
check: if its accuracy on our copies is far from the published 86.6 / 99.6 (exact / within one class), the clip
copies or readers differ and the comparison is reported with that caveat. Heads trained on Split-A score each of
the 21 candidates as a pair (video crop vs audio moved by offset minus candidate) and pick the highest sync
log-odds. Metrics: exact and within-one-class accuracy, mean and spread over seeds 0-2, video-clustered bootstrap
CIs for paired differences. Nothing is trained or tuned on LRS3.

Hannan-Thomson result (3 Dec, seed 0, dev, mean over both dev sets and all conditions; clean FRR / gap in brackets):
whole clip PhaseSync-HT 16.4 (11.6 / 3.5), windowed 6.6 (4.8 / 2.6); PhaseSync-Plain windowed 4.9 (3.9 / 2.4);
BiEncoder-1D 5.4 (3.6 / 3.2). English-only encoders: PhaseSync-AllEN-HT windowed 14.0 (9.0 / 0.7),
PhaseSync-AllEN-Plain windowed 14.9 (10.2 / -0.7), BiEncoder-1D-AllEN 9.8 (6.7 / -0.2), released Synchformer
(AudioSet) 8.0 (6.9 / -0.2). Coherence weighting recovers most of what full PHAT lost but does not beat the plain
correlation, and no phase-normalised head beats the dot product on English-only encoders. On dev, the gap
appears with the multilingual encoders and is near zero with English-only ones for every head. Exploratory only.
Next check: the same windowed readout on the dot-product heads (`ps-devwin-dot`, `SCORE_EVAL_WIN=56`).
