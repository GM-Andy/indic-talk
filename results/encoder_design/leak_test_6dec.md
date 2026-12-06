# Leak test on the leak-free window arms (6 Dec 2026)

Script: `scripts/debug_sf_leak.py` (login job 261206-074112). 600 Split-A val windows per condition, seed-0 checkpoints.
Score: share of windows whose predicted offset is within 1 frame of the target. Chance is about 0.10.
A = own video with shifted audio. B = another speaker's video with the same audio. D = blank video.
A leak shows as B or D well above chance.

| Checkpoint | A own video | B other video | D blank video | predicts 0 (A) |
|---|---|---|---|---|
| SF-ML-Win | 0.10 | 0.09 | 0.09 | 0.84 |
| SF-ML-Obj-Win | 0.29 | 0.10 | 0.09 | 0.06 |
| SF-SFEnc-AS-Win | 0.34 | 0.10 | 0.11 | 0.35 |
| SF-SFEnc-AS-Obj-Win | 0.28 | 0.09 | 0.08 | 0.14 |
| SF-SFEnc-LRS3-Win | 0.08 | 0.08 | 0.08 | 1.00 |
| SF-SFEnc-LRS3-Obj-Win | 0.17 | 0.11 | 0.12 | 0.22 |
| SF-ML-Obj-WS (old, shift-then-encode) | 0.43 | 0.35 | 0.33 | 0.07 |

Findings:
- The leak is gone. For every window arm, B and D are at chance. The old shift-then-encode arm still finds the shift without the right video (B 0.35).
- Two Synchformer-objective arms (SF-ML-Win, SF-SFEnc-LRS3-Win) collapsed to always predicting offset 0.
  Cause: `sample_batch_win` drew offset 0 as one of each clip's 7 stored offsets, so class 0 was about 5x more
  frequent than any other class. Fixed in commit 19a5c60: offset 0 is now drawn with probability 1/31.
  On the real banks the class shares are now 0.028 to 0.037 (offset 0: 0.031).
- These 3 native-objective arms are being retrained (old weights kept in `checkpoints/old_imbal`). The ArticSync-objective
  (Obj) arms used a different sampler and are not affected.
- The seed-0 numbers above for the collapsed arms must not be used as results.
