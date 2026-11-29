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

## SyncNet v2 and StableSyncNet, I1 to I5 (`bk-int-syncnet`), gain curves, I4 (`bk-int-gain`)

Both runs used 602 clips (no headline exclusions; the exclusion patch landed after they started). Outputs: `collect-sp-1/out/bk-int-syncnet/` and `.../bk-int-gain/` in the queue branch. Treat as provisional, like the Synchformer run. Ja gap is in English SDs.

### I1 and I2 (what the gap is made of, and what removes it)
SyncNet v2 raw ja gap 1.49 [1.16, 1.95]. Log-factor gaps (en minus ja): confidence 0.56, evidence quality kappa 0.32, visual energy sv 0.14, audio energy sa 0.07.
| arm (ja clips only) | share of ja gap removed | SyncNet v2 | StableSyncNet |
|---|---|---|---|
| energy, visual and audio (gain_va) | | 0.19 [0.16, 0.22] | 0.02 [0.02, 0.04] |
| centre or static patch to English | | 0.05 [0.03, 0.06] | 0.14 [0.10, 0.23] |
| energy-free readout (ncc) | | 0.13 [-0.01, 0.24] | -0.05 [-0.14, 0.03] |
| random-gain control | | -0.02 [-0.03, -0.00] | -0.01 [-0.02, -0.00] |
Rule check: control below 0.15 on both. M-energy needs >= 0.5: not met. M-static needs >= 0.3: not met. M-evidence (energy < 0.3 and ncc keeps >= 0.7 of the gap): met for both. So the gap is not mostly signal size and not a static offset. It sits in how much usable lip-audio evidence the score finds (kappa), which is the weakest-understood factor. The Euclidean score loses an extra 0.19 of the gap to energy, the cosine score almost none, so cosine scoring does not remove the bias (StableSyncNet keeps a 0.65 [0.39, 0.91] ja gap).

### I3 speed route
For 0.76 speed, 0.22 of the confidence drop goes through visual energy (rule: under 0.3 means it works through evidence quality). For 1.32 speed the confidence change is about zero, so the share is undefined. StableSyncNet: 0.04. Same reading.

### I4 motion-gain transfer function
Mean SyncNet confidence at alpha 0, 0.5, 1, 1.5: English 1.97, 5.54, 6.64, 6.63; Japanese 1.19, 3.04, 3.93, 4.06. Scores saturate above alpha 1, so mouth-motion amplitude is not a free dial.
Elasticity (d log score / d log alpha): SyncNet en 0.19 [0.18, 0.20], ja 0.30 [0.27, 0.33]; StableSyncNet en 0.29, ja 0.33; Wav2Lip expert en 0.35, ja 0.26; AV-HuBERT judges 0.12 to 0.32. The prediction e >= 0.5 for SyncNet, StableSyncNet and Wav2Lip failed for all three, so a linear front end does not make scores proportional to motion. The Synchformer kill test (e within 0.1 of SyncNet's) was not run, because the gain task did not include Synchformer. Japanese elasticity is higher than English for SyncNet, so Japanese clips sit on the steeper part of the curve.
Equivalent gain (alpha at which English matches the Japanese mean score): Wav2Lip 0.66, StableSyncNet 0.48, SyncNet about 0.27 (hand-interpolated, the table computation returned NaN because the English curve is flat past 1). The measured ja/en lip-speed ratio is 0.68. Only Wav2Lip is consistent with motion size. For SyncNet and StableSyncNet, motion size cannot explain the gap at the measured motion difference.

### I5 layerwise information ceiling (SyncNet v2)
CCA kappa, en-fit on en / en-fit on ja / ja-fit on ja: input 0.130 / 0.083 / 0.082, conv1 0.080 / 0.069 / 0.066, conv stack 0.527 / 0.352 / 0.395, final 0.549 / 0.395 / 0.411. A random-init SyncNet gives about 0.06 at every depth.
Input and conv1 sit at the random floor, so they cannot show where information is lost. Evidence first becomes readable in the conv stack, and the ja/en ratio there is already 0.67 and stays about 0.72 at the end, so no later layer loses more (the 0.15 drop rule never fires). Projection test at the conv stack: ja-fit reaches 75% of the en-fit-on-en value (needs 80%) and en-fit reaches 67% (needs under 65%), so neither condition is met. The ja-fit direction recovers only 0.04 of the 0.17 gap. Reading: the evidence is mostly missing from the conv features of Japanese clips, not just badly projected, so re-projecting alone would not fix it. The encoder front end would have to change.

### What this adds up to so far
Across SyncNet and the AV-HuBERT family the Japanese deficit is present at the first layer where lip-audio evidence is readable. It is not explained by lip-motion size, energy, or static offsets. Training language sets its direction (AV-HuBERT sweep). Synchformer hides it in the 0 s probability but shows it in entropy. Open: why the conv features carry less evidence for Japanese (articulation visibility, mouth ROI statistics, or the training data), and a trained fix. The synthetic and counterfactual tests for that are the next preregistered step.

## Still to land
`bk-int-synch-excl` (577-clip Synchformer rerun, waits for a CPU worker) and a 577-clip rerun of the SyncNet and gain analyses. Pilot SyncNet numbers in `PILOT.md` are superseded by the tables above.
