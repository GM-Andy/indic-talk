# LagJudge paired differences vs tuned-layer AV-HuBERT and vs Synchformer AS (dev, 29 Nov)

Pooled FRR at 1% FAR, difference in percentage points, LagJudge arm minus reference, 95% speaker-bootstrap CI (shared draws). Negative favours LagJudge. Discovery only. Arm "no_lagnet" was chosen after seeing results.

## Reference: avhz_en_L2 (AV-HuBERT English, layer 9, zero-shot, the stronger AV-HuBERT variant)
| set | dose | full | no_lagnet |
|---|---|---|---|
| TalkVid | clean | +0.4 [-0.5, 1.4] | -0.5 [-1.3, 0.0] |
| TalkVid | crf34 | -0.1 [-1.4, 0.9] | -1.0 [-2.0, -0.3] |
| TalkVid | crf40 | -3.0 [-7.0, -0.1] | -6.2 [-10.0, -3.9] |
| VB2 dev | clean | -0.2 [-1.7, 1.9] | -2.3 [-3.6, -0.3] |
| VB2 dev | crf34 | -5.2 [-8.3, -2.4] | -7.8 [-10.2, -4.9] |
Articulation gap (low minus high lip-speed tercile), no_lagnet minus L2: TalkVid crf40 -13.0 [-19.8, -7.1]; VB2 crf34 -14.5 [-19.7, -8.0].

## Reference: synchformer_as
| set | dose | full | no_lagnet |
|---|---|---|---|
| TalkVid | clean | +0.8 [-0.1, 1.8] | -0.1 [-1.0, 0.4] |
| TalkVid | crf40 | +1.1 [-1.4, 3.2] | -2.1 [-4.1, -1.0] |
| VB2 dev | clean | +4.2 [2.4, 6.4] | +2.1 [1.0, 4.0] |
| VB2 dev | crf34 | +5.1 [2.8, 7.4] | +2.5 [1.1, 4.7] |
Synchformer is still better on VB2 dev. On TalkVid, no_lagnet ties it clean and beats it under crf40.
Non-English gap (gap_nonen) differences vs Synchformer: CIs include 0 for no_lagnet in all rows above.
Files: dev29nov_l2/, dev29nov_sf/ (summary, diff_vs_ref, headline_clean, per_judge).
