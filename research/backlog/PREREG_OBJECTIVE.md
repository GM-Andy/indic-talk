# Prereg: fix candidate, offset-contrastive fine-tuning of StableSyncNet

Status: written 26 Nov 2026 before any training. Trainer `hpc_next/27_ft_objective.py`, job `27_ft_objective.sbatch`.

## Question
The judges score absolute similarity, which rises with lip-motion salience. A judge trained to pick the right offset among the clip's own offsets (a relative objective, like Synchformer's offset classification) should depend less on salience. Does changing only the objective shrink the Japanese penalty while keeping swap discrimination?

## Arms (3 seeds each: 42, 43, 44; 9 runs)
All start from the public StableSyncNet, use the MultiTalk train tracks (`mt_train/lists`, en and ja merged 1:1), 3,000 steps, batch 32, AdamW 1e-5, fp16, grad clip 1, same windows (16 frames, audio at d = -15..15).
- bce (control): LatentSync's cosine BCE, positive d = 0, one negative drawn from d != 0.
- nce: softmax over the 31 offsets, learnable temperature (InfoNCE over time shifts, a known idea applied here).
- nce_x: nce plus in-batch aligned audio of other clips as extra negatives.
Scoring is unchanged (08_judges median minus min of cosine distance, r076 r100 r132 r1null), plus swap negatives (22_swap_negatives, stable_syncnet).

## Outcomes (paired by seed, means over 3 seeds, speaker bootstrap within each seed then pooled)
- O1: nce reduces the ja gap at r100 by >= 0.2 SD against bce (CI excludes 0).
- O2: nce keeps ja and en swap AUC within 0.02 of bce. A gap reduction that loses AUC is not a fix.
- O3, mechanism: the dose-response slope (score vs log speed over r076, r100, r132) falls by >= 30% against bce.
- If bce itself closes the gap as much as nce, the effect comes from mixed-language fine-tuning, not the objective. The running ja-FT and en-FT seeds give the single-language reference.
Report all 9 runs, including diverged ones.

## Budget
About 3 h training + 1 h scoring per run on a 24 GB slice [estimate], about 14 GB GPU. 9 runs about 36 lane-hours; 6 fit one H200.
