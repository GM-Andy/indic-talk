# Internals results (current state)

Branch `claude/project-thread-xksqrg`. Gap = (English mean minus other-language mean) / SD of English, speaker-clustered bootstrap, 95% CI.
Positive gap means English scores higher.

## Synchformer, I6 to I8 (`bk-int-synch`, 577-clip rerun `bk-int-synch-excl`)

Numbers are on the 577-clip headline set (file `results/synch_summary_577.json`). The first analysis used 594 clips; every conclusion held on 577 and the only CI that changed side is noted below.
Two checkpoints: `23-12-23T18-33-57` (A) and `24-01-04T16-39-21` (B). Re-implementation matches stock logits within 0.012 (A) and 0.005 (B).

### I6 metric check, mzp gap against p0 gap
| checkpoint | lang | gap p0 | gap mzp | entropy gap | near-mass gap |
|---|---|---|---|---|---|
| A | ja | 0.12 [-0.14, 0.34] | 0.07 [-0.16, 0.33] | -1.60 [-2.58, -0.93] | 0.37 [0.03, 1.06] |
| A | hi | -0.56 [-1.00, -0.23] | 0.34 [0.02, 0.69] | -0.30 [-0.73, -0.01] | -0.10 [-0.26, 0.17] |
| B | ja | 0.17 [-0.11, 0.49] | -0.36 [-0.64, -0.13] | -0.91 [-1.42, -0.51] | 0.05 [-0.20, 0.39] |
| B | ko | 0.20 [-0.07, 0.53] | -0.48 [-0.78, -0.21] | -0.70 [-1.02, -0.43] | -0.09 [-0.27, 0.16] |

Decision rule (|gap mzp| minus |gap p0| >= 0.2 SD means the p0 gap is masked): met for ko on B (0.28), not for ja on A (-0.05) or B (0.20, borderline, CIs overlap).
Reading: the probability at 0 s shows almost no Japanese gap, so "modern judges are not biased" holds on p0. But Japanese clips leave the model much more uncertain (entropy gap -1.60 on A, -0.91 on B), and on B the sign of the gap flips between p0 and mzp. Whether Synchformer is biased depends on the readout. The prior-lean and ceiling masking idea is only partly supported.

### I7 logit lens and attention
Block 2 carries the largest margin gap (mzp lens gap ja 1.01 [0.75, 1.32] on A, 0.57 [0.21, 0.88] on B) and it shrinks by block 3. Descriptive only. OFF-token attention on visual against audio tokens does not differ by language in any layer (tables in `synch_summary_577.json`).

### I8 interventions (change in the ja mzp gap)
| condition | A | B |
|---|---|---|
| visual static patched to English | 0.02 [-0.05, 0.09] | -0.06 [-0.14, 0.01] |
| audio static patched to English | 0.01 [-0.03, 0.05] | 0.02 [-0.06, 0.10] |
| visual gain 0.5 | 0.14 [0.04, 0.24] | 0.17 [0.06, 0.30] |
| visual gain 2 | -0.06 [-0.13, -0.01] | 0.04 [-0.03, 0.09] |
| visual shuffle (control) | -0.41 [-0.76, -0.12] | 0.51 [0.22, 0.89] |
| visual gain 0 (control) | -0.26 [-0.57, 0.07] | 0.53 [0.21, 1.49] |

Static patching does nothing, so identity and recording statistics do not carry the Synchformer gap. The margin is amplitude sensitive in spite of the input LayerNorm (mean English mzp change at visual gain 0.5 is -2.1 on A), so the prediction that gain 0.5 and 2 would barely move it failed on A. The gain-0 control on A no longer excludes zero on 577 clips. The shuffle and gain-0 controls disagree in sign across checkpoints, so I do not read a mechanism from the dgap values; only the mean margin changes are clean controls.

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

## SyncNet v2 and StableSyncNet, I1 to I5 (577-clip rerun `bk-int-syncnet-excl2`), gain curves, I4 (`bk-int-gain-excl`)

All numbers below use the 577-clip headline set (en 120, hi 120, ja 118, ko 100, zh 119 clips; ja has 71 speakers). Outputs: `results/261130-213310-backlog-collect/out/bk-int-syncnet-excl2/` in the queue branch. They replace the earlier 602-clip run. No rule outcome changed. Ja gap is in English SDs.

### I1 and I2 (what the gap is made of, and what removes it)
SyncNet v2 raw ja gap 1.69 [1.32, 2.15] (ko 0.86, zh 0.75, hi 0.38). Log-factor gaps (en minus ja): confidence 0.59 [0.46, 0.73], evidence quality kappa 0.34 [0.25, 0.45], visual energy sv 0.15 [0.11, 0.18], audio energy sa 0.07 [0.05, 0.09].
| arm (ja clips only) | share of ja gap removed, SyncNet v2 | StableSyncNet |
|---|---|---|
| energy, visual and audio (gain_va) | 0.18 [0.16, 0.22] | 0.02 [0.02, 0.04] |
| centre or static patch to English | 0.05 [0.03, 0.06] | 0.14 [0.10, 0.22] |
| energy-free readout (ncc) | 0.07 [-0.06, 0.18] | -0.06 [-0.15, 0.02] |
| random-gain control | -0.01 [-0.03, -0.00] | -0.01 [-0.03, -0.00] |
Rule check: control below 0.15 on both. M-energy needs >= 0.5: not met. M-static needs >= 0.3: not met. M-evidence (energy < 0.3 and ncc keeps >= 0.7 of the gap): met for both, more clearly than at 602 clips (ncc now keeps 0.93 of the SyncNet gap, against 0.87 before). So the gap is not mostly signal size and not a static offset. It sits in how much usable lip-audio evidence the score finds (kappa). Cosine scoring does not remove the bias: StableSyncNet keeps a 0.68 [0.44, 0.97] ja gap.

### I3 speed route
For 0.76 speed, 0.22 [0.21, 0.23] of the SyncNet confidence drop goes through visual energy (rule: under 0.3 means it works through evidence quality). For 1.32 speed the confidence change is about zero (-0.01 [-0.06, 0.03]), so the share is undefined. StableSyncNet: 0.04. Same reading as before.

### I4 motion-gain transfer function (577-clip rerun `bk-int-gain-excl`)
Mean SyncNet confidence at alpha 0, 0.5, 1, 1.5: English 2.00, 5.65, 6.77, 6.76; Japanese 1.19, 3.05, 3.95, 4.08. Scores saturate above alpha 1, so mouth-motion amplitude is not a free dial.
Elasticity (d log score / d log alpha): SyncNet en 0.19 [0.17, 0.20], ja 0.30 [0.27, 0.33]; StableSyncNet en 0.29, ja 0.33; Wav2Lip expert en 0.36, ja 0.26; AV-HuBERT judges 0.13 to 0.34. The prediction e >= 0.5 for SyncNet, StableSyncNet and Wav2Lip failed for all three, so a linear front end does not make scores proportional to motion. Japanese elasticity is higher than English for SyncNet, so Japanese clips sit on the steeper part of the curve.
Equivalent gain (alpha at which English matches the Japanese mean score): Wav2Lip 0.68, StableSyncNet 0.48, SyncNet about 0.27 (hand-interpolated; the table returns NaN because the English curve is flat past 1). The measured ja/en lip-speed ratio is 0.68. Only Wav2Lip matches it exactly. For SyncNet and StableSyncNet, motion size cannot explain the gap at the measured motion difference.
Synchformer (the kill test, now run; elasticity is d margin / d log alpha, in log-odds, so it is not on the same scale as SyncNet's): the readouts disagree in sign. On checkpoint A the margin at the measured zero point (mzp) has elasticity 0.12 [-0.15, 0.43] for English and 1.12 [0.65, 1.59] for Japanese; on B it is -0.48 [-0.55, -0.42] English and -0.44 Japanese. The margin at 0 s on B is +0.27 English and +0.38 Japanese. So there is no single Synchformer elasticity to compare with SyncNet's 0.19. The kill rule (within 0.1 of SyncNet's) is inconclusive, not met and not failed. One real signal: on A, Japanese margins respond much more to mouth amplitude than English ones (1.12 against 0.12, CIs do not overlap).

### I5 layerwise information ceiling (SyncNet v2)
CCA kappa, en-fit on en / en-fit on ja / ja-fit on ja: input 0.129 / 0.082 / 0.075, conv1 0.081 / 0.074 / 0.067, conv stack 0.558 / 0.365 / 0.413, final 0.590 / 0.404 / 0.408. A random-init SyncNet gives 0.056 to 0.070 at every depth. These are point estimates on one split (59 to 61 clips per language), with no CI.
Input and conv1 sit at the random floor, so they cannot show where information is lost. Evidence first becomes readable in the conv stack. The ja/en ratio there is 0.65 and 0.68 at the end, so no later layer loses more (the 0.15 drop rule never fires). Projection test at the conv stack: ja-fit reaches 74% of the en-fit-on-en value (needs 80%) and en-fit reaches 65.5% (needs under 65%), so neither condition is met, the second only just. The ja-fit direction recovers 0.05 of the 0.19 gap. Reading, unchanged: the evidence is mostly missing from the conv features of Japanese clips, not just badly projected, so re-projecting alone would not fix it. The encoder front end would have to change.

### What this adds up to so far
Across SyncNet and the AV-HuBERT family the Japanese deficit is present at the first layer where lip-audio evidence is readable. It is not explained by lip-motion size, energy, or static offsets. Training language sets its direction (AV-HuBERT sweep). Synchformer hides it in the 0 s probability but shows it in entropy. Open: why the conv features carry less evidence for Japanese (articulation visibility, mouth ROI statistics, or the training data), and a trained fix. The synthetic and counterfactual tests for that are the next preregistered step.

## Still to land
The front-end fix arms (`PREREG_FRONTEND.md`, tasks `bk-fe-*`), which wait on `GO_FIX`. Pilot SyncNet numbers in `PILOT.md` are superseded by the tables above.
