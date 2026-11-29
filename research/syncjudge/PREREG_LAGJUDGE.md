# Prereg (dev, discovery): LagJudge, a learned sync judge on frozen English and Japanese AV-HuBERT

Status: written 29 Nov 2026 before any LagJudge number existed. The owner asked for this work in the thread
"Build a judge that beats AV-HuBERT by 2 Dec" (29 Nov 09:37 UTC) for the 2 Dec course talk. Dev data only.
Results are discovery and do not support paper claims. VoxBlink2 split B, wave 2 and VividHead are not read.
Code: `syncjudge/`, job script `hpc_next/85_lagjudge.sbatch`, tasks `hpcq/backlog/lagjudge.json`.

## Question
English AV-HuBERT is the best existing filter on our benchmark (pooled FRR 5.2% at 1% FAR, research/benchmark).
It scores sync with a plain cosine on its last layer, which was never trained for sync, and that layer carries a
large Japanese gap (I9: 1.9 SD). Can a small trained head on the same frozen features lower overall FRR at 1% FAR
and shrink the non-English and low-articulation gaps at the same time?

## Model (syncjudge/model.py)
Frozen encoders: AV-HuBERT base English (LRS3) and AV-HuBERT base Japanese (ReazonSpeech), unimodal passes, hidden
states 3, 6, 9 and last. Trained head: softmax layer weights per encoder and stream; LayerNorm, Linear to 256;
two residual temporal Conv1d blocks; per-clip, per-channel temporal standardisation ("evidence normalisation");
cosine lag map over d in -15..15; a 3-layer 2D CNN over the (time, lag) map with attention pooling over time; 31 lag
logits plus a learned "unrelated" logit.
Loss: multi-positive cross-entropy for own audio (lags |d| <= 1), own audio moved k in +-{3..8} frames (lags
|d - k| <= 1), same-language swap from another clip (unrelated), plus a frame-level InfoNCE (0.5).
Training data: MultiTalk en and ja (research/factorsync/manifests/train_mt.csv, 2,000 + 2,000 clips, speaker-
disjoint 200 + 200 val), windows of 64 frames, a timing-preserving low-evidence video version used half the time.
4,000 steps, batch 64, AdamW 1e-3, best val loss checkpoint. Seeds 0, 1, 2 for every arm. ko, zh, hi are never
in training.

## Arms (ablation)
full; enc_en (English encoder only); last_layer (no layer routing); no_evnorm; no_lagnet (learned-temperature mean
cosine curve); no_aug; data_en2k vs data_enja2k (matched 2,000 clips, language effect); plain_head (English encoder,
last layer, no evnorm, no lag CNN, no aug, English data: the textbook fine-tuned head).
Baselines on the same features, frames and pairs: zero-shot AV-HuBERT en and ja at each stored layer (avhz_en_L3 is
stock English AV-HuBERT), delta-cos on the last layer, the layer chosen on calib English swaps (tuned baseline),
plus the eval_harness avh_base_en and stock SyncNet CSVs when present.

## Evaluation (syncjudge/analyse.py)
FactorSync dev pairs: TalkVid 577 and VoxBlink2 split A dev 574, 20 same-language cross-speaker swaps and +-3, +-5
frame shifts per clip, doses v_null, fps8, crf34, crf40 (TalkVid), occ75, occfh50. Score conf_local (offset-tolerant
|d| <= 3). Threshold: 1% of calib English v_null swaps accepted. Metrics on calib=0 clips: pooled FRR, FRR per language,
gap_nonen = mean(ja, ko, zh) - en, artic_gap = FRR lowest minus highest lip-speed tercile (within language), swap AUC,
shift AUC. 95% CIs from 1,000 speaker bootstrap draws within (dataset, language, calib), threshold re-estimated per
draw, shared across judges for paired differences.

## Predictions (dev; stated before results)
P1: full beats stock English AV-HuBERT on pooled clean FRR in both datasets, paired CI below 0.
P2: full has a smaller gap_nonen than stock AV-HuBERT, paired CI below 0, with ko and zh (unseen) improving too.
P3: full has a smaller artic_gap than stock AV-HuBERT.
P4: each removed component raises pooled FRR or a gap; components whose removal changes nothing are reported as such.
If P1 fails the talk says so. Failed and diverged seeds are reported.

## Budget
Features: about 6 GPU-hours on slices [estimate]. Training: 27 runs, about 2 GPU-hours [estimate]. Scoring: about
2 GPU-hours plus CPU for zero-shot scoring [estimate].
