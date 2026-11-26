# Prereg: end-to-end SyncNet v2 fine-tune with a motion-decorrelation arm (fix phase, E1 to E4)

Status: written 26 Nov 2026, before any training. **Low priority.** The project runs in gated
phases (establish, diagnose, fix). These runs wait behind every diagnostic task and start only
when the diagnosis names the cause (backlog gate: `$WORK/fix/GO_FIX`, written by the owner or
coordinator). If the diagnosis rules out lip-motion salience, revise this prereg before running.
Code: `fix/e2e_syncnet.py`, `fix/extract.py`, `fix/analyse.py`, `fix/dose.py`; job
`hpc_next/29_e2e_syncnet.sbatch`; backlog `hpcq/backlog/e2e.json`.

## Why, and how it differs from bk-obj
The Kaggle pilot (`fix/RESULTS.md`) found that heads trained on frozen SyncNet embeddings with a
softmax over offsets raise Japanese swap AUC (0.931 to 0.970) but keep the full lip-motion slope
(1.22 to 1.24 vs 1.23). So the slope sits in the encoder or in the task. bk-obj
(`research/backlog/PREREG_OBJECTIVE.md`) fine-tunes **StableSyncNet** on **en + ja** MultiTalk
with bce / nce / nce_x. This study is complementary on three axes:
1. Judge: **SyncNet v2** (5-frame window, the largest Japanese gap, 1.44 SD on the HPC set).
2. Data: **English only** (ID-LoRA TalkVid, 2,766 clips, 575 speakers). A gain here cannot come
   from seeing Japanese, which bk-obj and the ja-FT / en-FT runs cannot rule out.
3. Mechanism arm: only this study adds a penalty aimed at the hypothesised cause (confidence
   tracking lip motion), so it tests whether the slope can be removed without losing evidence.

## Arms (seeds 0, 1, 2 in every trained arm; 10 runs)
All start from public `syncnet_v2.model`, update all weights, frozen BatchNorm statistics,
AdamW 1e-5, weight decay 0.01, grad clip 1, bf16, 3,000 steps, batch 16 clips x 16 windows,
same speaker-disjoint 5% validation split (seed 0). No setting is tuned on evaluation clips.
- `pretrained` (1 run): no training. Reference, and the HPC confirmatory run of the pilot F1 to F3.
- `contrastive`: SyncNet's own loss (positive at offset 0, one random offset |k| >= 2, margin 20).
  Controls for fine-tuning on TalkVid English alone.
- `softmax`: cross-entropy over the 31 offsets, learned temperature (InfoNCE over time shifts).
- `softmax_decor`: softmax + 1.0 x corr(margin, log ROI motion)^2 over the clips of each batch.
  margin = mean over windows of median_k d - d_0. A decorrelation penalty as used in fairness
  regularisers; lambda = 1 is fixed here, not tuned.

## Evaluation (unchanged scorer)
604 clips of `hpc_next/results_hpc/judge_sample.csv`, 224 crops at r076, r100, r132. LSE-C on
31 offsets as in the pilot. Swap negatives: 5 same-language, other-speaker audios per clip.
95% speaker-clustered bootstrap CIs, 2,000 resamples. Training speakers that appear in the
evaluation sample are dropped before training (`--exclude_speakers`).

## Outcomes (paired by seed against `contrastive`; means over 3 seeds; Holm over E1 to E4)
- **E1, gap:** `softmax_decor` cuts the en minus ja gap at r100 by >= 0.3 SD, CI excluding 0.
- **E2, evidence kept:** its swap AUC (all, and Japanese) is within 0.02 of `contrastive`. A gap
  cut that loses AUC is not a fix.
- **E3, mechanism (causal):** the playback-rate dose-response slope (`fix/dose.py`, LSE-C in SD
  of English r100 vs log rate, mean over clips) falls by >= 30%.
- **E4, objective alone:** `softmax` vs `contrastive` on E1 and E3. If `softmax` alone matches
  `softmax_decor`, the penalty adds nothing; if neither moves E3, the motion dependence is not
  removable by fine-tuning this encoder on English, which supports "less visible articulation
  is less evidence" over "judge quirk".
- Reported for every run: Japanese and Korean rejection at the 10%-English bar, rejection at 1%
  false accepts, offset accuracy, training and validation curves, diverged seeds.

## Budget
Per run [estimate]: ~8 to 12 GB GPU, 1.5 h training + 1 h eval on a 24 GB slice. 10 runs
~25 lane-hours; up to 8 pack onto one H200 if the owner approves it. Prep (S3FD crops of 2,766
clips) ~1.5 h on one slice. A 20-step smoke runs first and records peak memory and step time.
