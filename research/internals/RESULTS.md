# Internals results (current state)

Branch `claude/project-thread-xksqrg`. Gap = (English mean minus other-language mean) / SD of English, speaker-clustered bootstrap, 95% CI.
Positive gap means English scores higher.

## Synchformer, I6 to I8 (full run, `bk-int-synch`)

Caveat: this run used 594 clips, not the 577-clip headline set (ASD `not_talking` and face rate < 0.6 were not dropped).
The exclusion patch is in and `bk-int-synch-excl` re-runs the analysis on 577 clips. Treat every number below as provisional until that lands.
Two checkpoints: `23-12-23T18-33-57` (A) and `24-01-04T16-39-21` (B). Re-implementation matches stock logits within 0.012 (A) and 0.005 (B).

### I6 metric check, mzp gap against p0 gap
| checkpoint | lang | gap p0 | gap mzp | entropy gap | near-mass gap |
|---|---|---|---|---|---|
| A | ja | 0.13 [-0.12, 0.34] | 0.15 [-0.08, 0.44] | -1.64 [-2.64, -0.98] | 0.50 [0.14, 1.32] |
| A | hi | -0.56 [-1.01, -0.22] | 0.35 [0.05, 0.74] | -0.34 [-0.79, -0.03] | -0.07 [-0.23, 0.25] |
| B | ja | 0.22 [-0.04, 0.56] | -0.36 [-0.64, -0.11] | -0.85 [-1.35, -0.46] | 0.08 [-0.17, 0.49] |
| B | ko | 0.22 [-0.04, 0.58] | -0.49 [-0.81, -0.24] | -0.71 [-1.03, -0.45] | -0.09 [-0.26, 0.19] |

Decision rule (|gap mzp| minus |gap p0| >= 0.2 SD means the p0 gap is masked): met only for ko on B (0.27). Not met for ja on either checkpoint (0.01 on A, 0.14 on B).
Reading: the probability at 0 s shows almost no Japanese gap, so the "modern judges are not biased" headline is not wrong on p0. But the entropy gap is large for Japanese on both checkpoints (the model is more uncertain on Japanese clips), and on B the sign of the gap flips between p0 and mzp. So the answer to "is Synchformer biased" depends on the readout. The prior-lean and ceiling masking idea is only partly supported.

### I7 logit lens and attention
Block 2 carries the largest margin gap (mzp lens gap ja 1.08 [0.86, 1.42] on A, 0.58 [0.30, 0.93] on B), and it shrinks again by block 3. Descriptive only. OFF-token attention on visual against audio tokens does not differ by language in any layer I looked at (tables in `synch_summary.json`).

### I8 interventions (change in mzp gap, ja)
| condition | A | B |
|---|---|---|
| visual static patched to English | 0.003 [-0.07, 0.07] | -0.052 [-0.14, 0.02] |
| audio static patched to English | 0.015 [-0.02, 0.05] | 0.010 [-0.08, 0.10] |
| visual gain 0.5 | 0.142 [0.04, 0.24] | 0.172 [0.08, 0.29] |
| visual gain 2 | -0.068 [-0.12, -0.02] | 0.035 [-0.04, 0.10] |
| visual shuffle (control) | -0.481 [-0.85, -0.22] | 0.503 [0.14, 0.88] |
| visual gain 0 (control) | -0.344 [-0.68, -0.08] | 0.517 [0.23, 1.38] |

Static patching does nothing, so identity and recording statistics do not carry the Synchformer gap. Margins move with visual amplitude (mean mzp change at gain 0.5 is -2.2 on A for English, so the judge is amplitude sensitive in spite of the input LayerNorm). The prediction that gain 0.5 and 2 would change mzp little failed on A.
The positive controls disagree in sign across checkpoints (shuffle and gain 0 widen the ja gap on B, narrow it on A). I do not read a mechanism from the dgap values yet; only the mean margin changes are clean controls.

## AV-HuBERT layer sweep, I9 (`bk-int-avh`)

Gap on the 577-clip headline set, recomputed from the per-clip CSVs (the HPC run itself used 602 clips; its gaps differ by under 0.15 SD and none of the conclusions change). Swap AUC is from the 602-clip run. Output: `collect-ft-1/out/bk-int-avh/` in the queue branch.
Ja gap (SD of English, layer 0 is the encoder input, last layer is what the judge reads):

| judge | layer 0 | layer 6 | layer 8 | last layer |
|---|---|---|---|---|
| base, English-trained (LRS3) | 1.50 [1.17, 1.93] | 1.65 [1.30, 2.13] | 1.82 [1.49, 2.27] | 1.92 [1.65, 2.28] |
| base, VoxCeleb2-trained | 1.42 [1.08, 1.88] | 1.76 [1.39, 2.30] | 1.86 [1.50, 2.37] | 2.25 [1.92, 2.72] |
| large VSR (25 layers) | 1.42 [1.08, 1.86] | 1.48 [1.13, 1.93] | 1.54 [1.19, 2.01] | 2.15 [1.84, 2.62] |
| base, Japanese-trained (ReazonSpeech) | 0.72 [0.43, 1.03] | 0.25 [-0.06, 0.60] | -0.12 [-0.49, 0.26] | -1.04 [-1.60, -0.58] |

Decision rule (ja gap CI includes 0 and swap AUC within 0.02 of the last layer's): met by the Japanese-trained model at layers 6 to 8 (swap AUC for ja 0.980, 0.978, 0.979 against 0.972 at the last layer; en 0.982 to 0.992 against 0.983). Met by no layer of the three other judges.
Reading, in plain words:
- The English-trained and VoxCeleb-trained judges already show a 1.4 to 1.5 SD Japanese gap at the encoder input and the transformer layers widen it. Nothing in the stack is language-robust.
- The same architecture trained on Japanese flips the sign: by the last layer Japanese clips score 1.0 SD above English. So training language, not architecture, sets the direction, at least for this family. This is correlational across checkpoints (different data, one training run each), not a controlled intervention.
- The gap exists at the input to the transformer, so some of it comes from the front ends (visual ResNet and audio filterbank features), not from the deep layers alone. The preregistered energy and amplitude factors (I1 to I4) are the next place to look.
- The Japanese-trained model has a robust middle depth and loses it by the last layer, which suggests the layer a judge reads is a free choice that was never tuned for sync.

## Still to land
`bk-int-syncnet` (I1 to I5, running), `bk-int-gain` (I4, waits on syncnet), `bk-int-synch-excl` (577-clip rerun). Pilot SyncNet numbers are in `PILOT.md` and are pilot only.
