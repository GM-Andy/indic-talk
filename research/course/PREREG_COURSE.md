# Prereg: course mini-cycle (DL final presentation, 2 Dec 2026)

Written 27 Nov 2026 (UTC 26 Nov 23:00), before any run of this arm. Separate from the paper track; nothing here is a paper claim until it is rerun under the paper's own prereg. Code: `course/diag.py`, `course/train_fix.py`, `course/eval_fix.py`, `course/analyse.py`.

## Question
Three judges (SyncNet v2, StableSyncNet, Synchformer) show a shrinking English minus Japanese confidence gap (about 1.4, 0.7, 0.1 SD on the 577-clip TalkVid set). They differ in many ways. One difference is how they normalise activations:
- SyncNet v2: BatchNorm with fixed running statistics from training. A clip with small lip movements produces small activations, and nothing rescales them, so the size of the movement reaches the score.
- StableSyncNet: GroupNorm, which normalises every input by its own statistics at every block.
- Synchformer: LayerNorm on every token before the transformer.

Hypothesis H-norm: per-input normalisation is part of why the newer judges show a smaller gap. If so, turning SyncNet's BatchNorm into per-clip normalisation should shrink its gap, and turning StableSyncNet's GroupNorm or Synchformer's input LayerNorm into fixed statistics should grow theirs. Each change is made inside a trained judge with every weight fixed, so the comparison is causal for that judge.

## Data
577-clip study set (`hpc_next/results_hpc/judge_sample.csv`), r100 crops (Kaggle `iztanmaymohan/indicsync-versions`, same files as `WORK/versions`). Swap pair: the audio of the next clip of the same language from another speaker. Speakers are split in half per language (seed 0). Statistics needed by an intervention (English BatchNorm, GroupNorm and LayerNorm statistics, English median layer energy) come from the calibration half only. Every number is reported on the other half. 95% CIs: speaker bootstrap within language, 2,000 draws.

Metrics per judge and condition: gap = (mean en - mean ja) / SD of en under that condition; Japanese rejection at the 10th percentile of English; swap AUC (true vs swapped pair), all languages and Japanese only. Synchformer score: logit margin of the +0.2 s class (its measured zero point), with the 0 s margin also reported.

## Tests
N1 SyncNet, BatchNorm to per-clip statistics (`bn_clip_all`, `bn_clip_conv`, one tower, one lip layer at a time). AdaBN baselines `bn_en`, `bn_ja` (running statistics re-estimated per language).
N2 StableSyncNet, GroupNorm to fixed English statistics (`gn_fix_v`, `gn_fix_a`, `gn_fix_va`).
N3 Synchformer, input LayerNorm to fixed English statistics (`ln_fix_v`, `ln_fix_a`, `ln_fix_va`).
Decision: H-norm is supported if N1 cuts the SyncNet gap by at least 30% (CI of the change excludes 0) with swap AUC within 0.02, and at least one of N2, N3 raises its judge's gap (CI excludes 0). Rejected if N1 does not move the gap and neither N2 nor N3 raises a gap. Anything else: mixed, report each.

Supporting probes (descriptive or causal at one stage, no decision rule):
P1 SyncNet activation patching. At lip layer k (6 conv blocks and fc1), the clip's dynamic part (deviation from its mean over windows) is rescaled to the English median energy at that layer. Share of the gap removed per layer shows where the size deficit enters.
P2 StableSyncNet attention. Each of the 4 self-attention blocks bypassed (residual only), and both visual ones together.
P3 Synchformer heads and depth. Each of 24 heads zeroed, each of 3 blocks bypassed, logit lens after each block. A head that carries sync evidence lowers swap AUC when removed; a head that carries the gap changes the gap.
P4 StableSyncNet RGB vs BGR input (pipeline check C7).

## Fix: per-clip normalised SyncNet, 3 seeds
Change: every conv BatchNorm of both towers uses the statistics of the clip itself (instance-style normalisation, a known idea: Ulyanov 2016; AdaBN, Li 2016, here per clip), keeping the learned scale and shift. Fine-tuned end to end so the rest of the network adapts. Control: the same fine-tune with stock BatchNorm. Both arms: English-only ID-LoRA TalkVid training clips (`fix/manifest_train2.csv`, speakers in the study set dropped), softmax over 31 offsets (F4 showed it beats the contrastive loss on swap AUC), AdamW 1e-5, 3,000 steps [reduce to the step count that fits one Kaggle session if the smoke shows it will not], batch 16 clips x 24 windows, seeds 0, 1, 2, speaker-disjoint 5% validation split. Nothing is tuned on the study set.
References: pretrained stock, pretrained with per-clip normalisation (no training).
Outcomes, paired by seed (fix minus control), mean over 3 seeds:
- F-a gap: the fix cuts the en minus ja gap by at least 0.3 SD.
- F-b evidence kept: swap AUC (all and Japanese) within 0.02 of the control.
- F-c invariance: the change in score from motion gain 0.5 to 2.0 (pixel edit of the lower face, every version in sync) is at least 30% smaller.
- Also: Japanese rejection at the 10%-English bar, offset accuracy, failed or diverged seeds.
If the fix narrows the gap only by losing swap AUC, it is reported as a failure.

## Not claimed
H-norm can at most show that normalisation is one carrier of the gap. Japanese clips may also contain less visual evidence (Japanese swap AUC is lower for every SyncNet variant so far); no rescaling can add evidence that is not there. Only 73 Japanese speakers (about 36 in the evaluation half), so CIs will be wide.

## Budget [estimate]
Diagnosis: one Kaggle T4 session, about 3 h. Fix: crop extraction about 1.5 h on 2 T4s, 6 runs at about 45 min each, eval about 30 min. HPC copies queued as backup.
