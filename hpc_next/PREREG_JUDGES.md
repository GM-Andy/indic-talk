# Preregistration: does the Japanese penalty generalise to other lip-sync judges? (26 Nov 2026)

Written and committed before any new judge has scored a study clip. Only the cloud CPU checks
listed under "Validation done" have run, on one LRS3 clip that is not in the study set.

## Why
SyncNet (2016) rejects 66% of Japanese clips at the cutoff that rejects 10% of English.
StableSyncNet rejects 19% and Synchformer shows a 0.11 SD gap (`results_hpc/HEADLINE_CHECK.md`).
A reviewer will ask whether this is a SyncNet quirk or a property of the judges people use now,
and whether the training language of a judge causes it. This study answers both.

## Judges (all public weights, all scored with the same grid)
Family A, judges used in published evaluation or training:

| id | model | train data | window | role in the field |
|---|---|---|---|---|
| `wav2lip_expert` | Wav2Lip SyncNet_color, `lipsync_expert.pth` | LRS2 (English) | 5 frames, 0.2 s | sync discriminator in Wav2Lip and its many descendants |
| `synchformer_as` | Synchformer, ckpt `24-01-04T16-39-21` | AudioSet | 4.8 s | the DeSync metric of MMAudio and video-to-audio work |
| `avh_large_vsr` | AV-HuBERT Large, `large_vox_433h` (VSR fine-tuned) | LRS3 + VoxCeleb2 | whole clip | AVS_u metric of Yaman et al. (CVPRW 2024) |

Family B, a training-language manipulation with the architecture and scoring held fixed
(AV-HuBERT Base, self-supervised, same code and same score):

| id | checkpoint | pretraining data |
|---|---|---|
| `avh_base_en` | Meta `base_lrs3_iter5` | LRS3, 433 h, English TED |
| `avh_base_vox` | Meta `base_vox_iter5` | LRS3 + VoxCeleb2, 1,759 h, multilingual, mostly English |
| `avh_base_ja` | ReazonSpeech `japanese-avhubert-base` (Apache 2.0) | about 2,250 h Japanese |

Dropped before scoring: VocaLiST (its public Google Drive weight folder is empty as of 26 Nov
2026). LatentSync's StableSyncNet and the LRS3 Synchformer are already scored (`judges.csv`).

## Scoring (hpc_next/judges_extra.py, 20_more_judges.py)
- Inputs: the existing 224x224 tracked face crops and 16 kHz wav of versions r076, r100, r132,
  r1null; audio shifts 0, -2, +2 frames; same 604 clips as `results_hpc/judge_sample.csv`.
- Embedding judges: dist(d) = 1 - mean cosine between video at t and audio at t + d,
  d in [-15, 15] frames, over a fixed range of t. Score = median(dist) - min(dist), the
  LSE-C construction. pred_offset = -argmin d (08's convention).
- Wav2Lip: 96x96 resize of the crop, lower half, 5 BGR frames; Wav2Lip's own mel settings.
- AV-HuBERT: unimodal passes (video only, audio only), last encoder layer, 88x88 grayscale
  mouth ROI. Meta checkpoints use the AV-HuBERT LRS3 recipe geometry (eye-line aligned square
  of 1.77 inter-ocular distances on the mouth); the Japanese model uses ReazonSpeech's own crop.
- Synchformer AS: identical code to 08; score = probability of the true offset class.
- No setting is tuned on study clips. Layer, ROI, window and lag range are fixed above.

## Validity gate (decided before looking at bias)
A judge enters the bias tests only if it tracks a known audio shift. On r1null, all languages
pooled: pred_offset(shift -2) - pred_offset(0) = +2 and pred_offset(+2) - pred_offset(0) = -2,
each within 1 frame, in at least 60% of clips. Synchformer classes are 0.2 s wide, so its gate
is: top class within one class of the true offset at shift 0 in at least 50% of English clips.
Failing judges are reported as failing, with their numbers, and not used for claims.

## Hypotheses
Analysis set and exclusions exactly as `analysis_core.prep` (577 clips, 419 speakers). CIs are
95% speaker-clustered bootstrap, 2,000 resamples, seed 0. z is standardised per judge over
its scored rate-arm rows (r076, r100, r132, r1null, all shifts). Code:
`hpc_next/21_judges_extra_analyse.py`, written and tested on relabelled old scores before any
new score existed.

**J1, generality (Family A).** For each judge, Japanese rejection rate at the English 10th
percentile cutoff (version r100, shift 0) minus the pooled hi/ko/zh rejection rate.
- Prediction if the penalty is general: excess at least 10 points, CI above 0.
- Second readout: en minus ja gap in within-judge SD (r1null, shift 0).
- Expectation from H5 (window length): `wav2lip_expert` gap at least 0.7 SD; `synchformer_as`
  and `avh_large_vsr` gaps under 0.3 SD. If Wav2Lip shows no gap, H5's window account is wrong.
- Holm correction across the three Family A judges.

**J2, training language (Family B, primary causal test).** d_ja(model) = mean z(ja) minus mean
z(hi, ko, zh), r1null, shift 0, z within judge. This isolates a Japanese-specific shift from any
English preference. Effect = d_ja(avh_base_ja) - d_ja(avh_base_en).
- Training-language bias predicts an effect of at least +0.3 SD with CI above 0, and
  d_ja(avh_base_vox) between the two.
- Falsified if the effect is under 0.1 SD or its CI includes 0, provided all three pass the gate.
- Robustness: the sign must hold with the ROI held equal (`avh_base_en_rz` vs `avh_base_ja`,
  and `avh_base_en` vs `avh_base_ja_meta`).
- Known confound: the Japanese model also differs in data size (2,250 h vs 433 h) and domain
  (broadcast TV vs TED). `avh_base_vox` (YouTube, larger) partly separates domain from language.
  A positive J2 supports "pretraining data", with language as the leading candidate, not
  language alone.

**J3, speed (H1 generality).** score(r132) - score(r1null), shift 0, per judge and language, in
SD. Prediction: positive for every judge that passes the gate, as for the first three judges.

Exploratory only (no claims): H2-style attributable fraction for judges with a gap over 0.3 SD;
per-layer AV-HuBERT scores; the pooled-shift gap used in HEADLINE_CHECK.

## Decision value
- J1 positive for Wav2Lip, null for long-context judges: the paper's claim becomes "short-window
  English sync experts, the ones behind LSE metrics and lip-sync training losses, penalise
  Japanese"; the fix targets the window and its calibration.
- J1 positive for long-context judges too: the penalty is general, which is the stronger paper.
- J2 positive: pretraining data drives the penalty within one architecture; the fix direction is
  multilingual data, and the fine-tune test (Step 3) becomes the main experiment.
- J2 null with all three valid: training language is not the lever for this architecture.

## Budget
Login-node setup about 1 h (downloads, about 9 GB on scratch). GPU: smoke 3 clips per language
(under 0.5 GPU-h), full run under 6 GPU-h on one 24 GB RTX slice [estimate]. Stop and reassess if
the full run needs more than 12 GPU-h.

## Validation done before this file (cloud CPU, one LRS3 English clip, not a study clip)
All base judges and Wav2Lip track audio shifts of -5, -2, 0, +2, +5 frames: pred_offset moves
by the shift within 0 frames, with constant leans of -1 to -2 frames. Converted fairseq weights
load with no missing or unexpected keys.
