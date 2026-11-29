# Does Synchformer-AudioSet accept 99% of 5-frame shifts? (check, 30 Nov 2026)

Claim under test (Antigravity, ARTICSYNC_SOTA_REPORT): Synchformer-AudioSet accepts 98.8 to 99.4% of clips shifted by
5 frames at the 1% swap false-accept threshold, so it "detects same-clip identity, not lip sync" and is not a valid baseline.

Answer: the number is real for the score we used, but it measures our score, not the model. Synchformer's own offset
prediction moves with the shift. Scored by the probability it gives to the zero-offset class, it rejects most 5-frame
shifts and separates them about as well as the best judges.

Data: the existing eval_harness outputs `factorsync/eval_csvs/synchformer_as_{vb2,talkvid}.csv` on HPC (no new model runs),
clean condition (v_null), threshold from English calibration-speaker swaps (99th percentile), metrics on the other
speakers. Script: `scripts/sf_shift_check.py`.

## Why the benchmark score accepts shifts

Synchformer predicts one of 21 offset classes in 0.2 s steps (5 frames at 25 fps). The benchmark score `conf_local` is
the largest logit among classes -1, 0, +1 (-5, 0, +5 frames) minus the median logit. A 5-frame shift lands exactly on
class +1 or -1, so it is inside the accepted window by construction. The zero-class margin (`conf_loc2`) also fails: any
genuine audio-video pair has logits far above the median near zero, while swaps are flat, so a threshold set on swaps is
far below every real pair, shifted or not.

## What the model itself says

Share of clips whose top class is each offset (VoxBlink2 dev / TalkVid):

| Pair | top class 0 | top class at the shift |
| --- | --- | --- |
| in sync | 71% / 81% | (24% / 13% at -5 or +5 frames: native offsets or model bias) |
| audio shifted +5 frames | 2% / 11% | 74% / 84% |
| audio shifted -5 frames | 20% / 5% | 75% / 83% |

## Same model, three scores (1% false accept on English swaps)

| Score | Dataset | False rejects | 5-frame shifts accepted | AUC in sync vs 5-frame shift |
| --- | --- | --- | --- | --- |
| max of classes -1..+1 (benchmark) | VB2 dev | 0.8% | 99.4% | 0.49 |
| zero-class logit minus median | VB2 dev | 0.8% | 98.8% | 0.82 |
| probability of zero class | VB2 dev | 13.9% | 21.6% | 0.89 |
| max of classes -1..+1 (benchmark) | TalkVid | 0.6% | 99.1% | 0.44 |
| zero-class logit minus median | TalkVid | 0.8% | 99.2% | 0.86 |
| probability of zero class | TalkVid | 5.2% | 24.4% | 0.94 |

The rule "accept if the top class is zero" accepts 71% / 81% of in-sync clips, 12% / 8% of 5-frame shifts and 3% / 2% of swaps.

## What follows

1. "Synchformer is shift-blind" should not go in the talk or the paper. Its shift AUC with the zero-class probability
   (0.89 VB2, 0.94 TalkVid) is in the same range as ArticSync's reported 0.87 to 0.94.
2. Shift acceptance at a swap-calibrated threshold depends on how each judge's score treats off-zero peaks, for every
   judge, not only Synchformer. A fair benchmark gives each judge a score that penalises off-zero peaks (for example
   probability of the zero lag, or zero-lag minus best off-zero lag) and reports two operating points: false rejects at
   1% swap false accept, and false rejects at a fixed false accept on 5-frame shifts.
3. The Synchformer row in every leaderboard needs both numbers before any "best judge" claim. Its 0.8% false-reject
   figure holds only for a score that cannot see 5-frame shifts; with a shift-aware score its false rejects rise to
   5 to 14%. Part of that is the 0.2 s grid, and part may be native offsets in VB2 (24% of in-sync clips peak at a
   neighbouring class).
