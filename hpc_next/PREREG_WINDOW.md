# Pre-registration: window length inside Synchformer (H5-W)

Written 26 Nov 2026, before any clip is scored with this code. Code: `17_synch_window.py`,
`synch_window.py`, `17b_analyse_window.py`. Do not change the analysis after seeing results; any
later change goes in a dated section at the end and is labelled exploratory.

## Why
H5 found that the English minus Japanese gap shrinks as the judge window grows: 1.47 SD SyncNet
(0.2 s), 0.70 SD StableSyncNet (0.64 s), 0.19 SD Synchformer (4.8 s, after a hand-made +0.2 s
correction). Those judges also differ in training data, architecture and input format, so window
length is confounded. This test changes only the window, inside one judge.

## Manipulation
Synchformer LRS3 checkpoint `23-12-23T18-33-57`, inputs built by the repo's own `example.py` code
(`patch_config`, `get_model`, `get_transforms`, `get_video_and_audio`). Per-segment features are
computed once; the transformer then reads only S consecutive segments:
S = 14, 7, 4, 2, 1, that is 4.8, 2.56, 1.6, 0.96, 0.64 s. Sub-windows tile the same 4.8 s span and
the clip score is the mean over tiles, so every window sees the same evidence. Primary position
scheme: "native" (each token keeps its full-window position embedding). Sensitivity: "start".
No zero-point correction anywhere.

## Data
The clips in `results/judge_sample.csv` (the 577-clip TalkVid set scored by `08_judges`, en ja hi ko zh),
original full-frame clips (the LRS3 checkpoint was trained on full scenes), put into the official
input format by the same ffmpeg command as `example.py`. The `r1null` crops used by `08_judges` are
scored too (`INPUT=r1null`) as a secondary input, to connect to the earlier H5 numbers. Replication: the MultiTalk equal test split (`TAG=_multitalk`), scored
once, after the TalkVid analysis is written up.

## Conditions per clip
True audio at offsets -0.4, -0.2, 0, +0.2, +0.4 s, and one same-language cross-speaker swap at 0 s.

## Outcomes
- Clip score: logit of the tile-mean probability of the true offset class.
- Primary: Japanese gap in pooled SD, (mean en - mean ja) / pooled SD, at true offset 0, per window;
  and its slope against log(window seconds).
- Co-primary: Japanese rejection at the cutoff that rejects 10% of English, per window.
- Secondary: the same for hi, ko, zh; zero point (mean predicted minus true offset) per language and
  window; exact and within-0.2 s offset accuracy; swap AUC (true vs swapped audio), per language.
- CIs: 95%, speaker-clustered bootstrap within language, 2,000 reps.

## Hypothesis and predictions
H5-W: within Synchformer, a shorter window widens the en-ja gap.
- Supported if the slope of the gap per log(window s) is negative with a CI that excludes 0, and the
  gap at 0.64 s exceeds the gap at 4.8 s.
- Refuted if the slope CI includes 0 and the gap at 0.64 s is within 0.2 SD of the gap at 4.8 s.
  Then window length alone does not drive the gap in this judge, and the cross-judge H5 trend is
  better explained by training data or architecture.
- Anything else is inconclusive and is reported as such.
Prior expectation [estimate]: the gap at 0.64 s is between 0.3 and 0.8 SD if window is the driver.

## Validity guard
The model was trained only at 14 segments, so shorter windows are off its training distribution.
A window counts in the trend test only if its English swap AUC is at least 0.70. Windows below that
are reported but excluded, because a judge that cannot tell true from swapped audio is not measuring
sync at that length. The "start" scheme is reported next to "native"; if they disagree in the sign of
the slope, the result is called position-sensitive and is not used as evidence for H5-W.

## Second question: is the +0.2 s zero-point error ours?
`16_synch_zero_point.py` scores the LRS3 clip that ships with Synchformer
(`data/lrs3/.../C8zY0oAdQrs/00018.mp4`) through the official path. Result on CPU, 26 Nov
(`hpc_next/results/synch_zero_point_lrs3.md`): the official path itself predicts +0.2 s at true offset 0 on 3 of 5 crop starts, and our wav input path gives identical numbers. So the shift is not our preprocessing, on this one clip. The sweep reports the zero point per
language and window from raw outputs, which answers whether the shift is language dependent.

## Budget
One RTX 24 GB slice, under 1 GPU-hour for TalkVid plus MultiTalk [estimate]. Smoke test first
(`SMOKE=3`), counting valid rows per language and window.
