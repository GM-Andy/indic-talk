# Report

Every number below comes from a CSV in `results/`, named next to it. Figures are drawn by `scripts/make_figures.py` from those CSVs.

## 1. The task and how we score it

A lip-sync judge gets a face crop at 25 fps and 16 kHz audio. It returns a score (high means the voice belongs to this face and is in time) and an estimated offset in frames.

We test every judge on three kinds of pairs built from the same real clips:

| Pair | How it is made | Should the judge accept it? |
| --- | --- | --- |
| real | the clip as recorded | yes |
| wrong speaker | the face with audio from one of 20 other speakers | no |
| shifted | the right audio moved by 3 or 5 frames (120 or 200 ms) | no |

**Matched threshold.** Judges output scores on different scales, so comparing raw scores is meaningless. For each judge we pick the threshold at which it accepts exactly 1% of wrong-speaker pairs on English clips (`calib = 1` in the manifests). At that threshold we count the share of real clips it rejects (false rejections), per language. Every judge then makes the same number of false accepts on English, and any difference is in how many real clips it throws away. Column `mfrr_swap_1pct` in the CSVs.

**Conditions.** We degrade the video only, never the audio, to vary how much lip evidence there is:

| Condition | What we do | Why |
| --- | --- | --- |
| clean | nothing | reference |
| forehead covered | grey patch over the upper face | control: hides pixels but not the mouth |
| 8 fps | keep every third frame and hold it for 3 frames | low frame-rate video calls; removes fast lip motion |
| heavy compression | re-encode with H.264 at CRF 34 | blocky, smeared lips as on low-bandwidth streams |
| mouth 75% covered | grey patch over 75% of the mouth box | removes most lip evidence directly |

ArticSync never sees compression or occlusion during training. It does see a feature-level version of the 8 fps hold, so 8 fps is not an unseen condition for it.

**Confidence intervals.** 1,000 bootstrap resamples of speakers (not clips), paired across judges, so two judges are compared on the same resampled speakers.

## 2. Establish: judges reject real non-English speech, more so when the lips are hard to see

![establish](figures/establish.png)

Stock SyncNet on the VoxBlink2 dev set (`results/diagnosis/arm_summary_ci.csv`, arm `stock_syncnet`): on clean clips it rejects 4.2% of real English clips and 13.9% of real Japanese clips at the same threshold. Covering the forehead changes this little (5.6% and 15.3%). Removing lip evidence widens the gap: with 75% of the mouth covered it rejects 11.1% of English and 29.9% of Japanese clips, and 36.2% of Korean.

The forehead control is the point of this figure. It hides pixels without touching the mouth and the gap stays the same; every degradation that reduces lip evidence makes it larger. The judge falls back on something other than lip motion when lip motion is weak, and that something favours English.

The same holds for newer judges on the dev sets (`results/dev/leaderboard_dev.csv`, clean, pooled over languages, VoxBlink2 dev): AV-HuBERT trained on English rejects 7.6%, rising to 15.9% under heavy compression. Synchformer trained on English TED talks (LRS3) rejects 57.5% of real clips, including 58.3% of English ones, so its problem there is domain, not language. Synchformer trained on AudioSet rejects 9.5% clean and 17.3% with the mouth covered.

Synchformer predicts one of 21 offset classes 200 ms apart. We score it by the probability of the zero-offset class. An earlier version of our code took the best of the three middle classes, which accepts 5-frame shifts by construction because the neighbouring classes are 5-frame shifts.

## 3. Diagnose: the gap follows the training language

![crossover](figures/crossover.png)

To separate "the judge learned English" from "Japanese is harder to lip-read", we fine-tuned the same SyncNet twice with equal numbers of clips, once on English only and once on Japanese only, 5 seeds each, and tested both on both languages (VoxBlink2 dev, clean; `results/diagnosis/arm_summary_ci.csv`, arms `snft_en`, `snft_ja`).

| | tested on English | tested on Japanese |
| --- | --- | --- |
| fine-tuned on English | 7.5% | 21.8% |
| fine-tuned on Japanese | 5.3% | 11.2% |

Training on Japanese helps Japanese by 10.6 points and English by 2.2 points. Half the difference of those two, the home-language advantage, is +4.2 points with a 95% interval of [+0.7, +7.6] (`results/diagnosis/contrasts_ci.csv`, contrast `c2_crossover_diag_adv`, `vb2_dev`, `v_null`, metric `frr_1fa`). When we shuffle the language labels and recompute, the effect disappears: −2.6 points [−6.8, +1.3] (`contrasts_ci_permuted.csv`). It holds with the forehead covered (+4.9 [+1.2, +8.1]) and is larger under heavy compression (+6.7 [+0.8, +11.4]).

Japanese is also harder overall: both models reject more Japanese than English clips. So there are two effects, a language-independent difficulty and a training-language advantage, and the second is the one a judge can fix.

What this means for a fix: the judge's encoders should be trained on many languages, and its decision should depend on how well lips and audio line up in time, not on how much the lip features look like the training language.

## 4. Fix: ArticSync

### Starting point

The cheapest test of the "use multilingual encoders" idea needs no training. We take frozen MultiVSR (a lip reader trained on 13 languages, 768-d features at 25 fps) and frozen MMS-300M (speech, trained on over 1,000 languages, 1024-d at 25 fps after pooling), fit a linear CCA on clean English training clips, and score each lag by cosine similarity. This **ArticSync-CCA** baseline already rejects 6.6% of real clips on VoxBlink2 dev against AV-HuBERT's 7.6% (`leaderboard_dev.csv`, clean). The encoders carry most of the gain. The question for the learned head is what it adds on top.

### Architecture

![architecture](figures/architecture.png)

```
lips:   frames -> MultiVSR (frozen) -> per-clip normalise -> stem -> 16 heads x 16-d unit vectors per frame
speech: wave   -> MMS-300M (frozen) -> per-clip normalise -> stem -> 16 heads x 16-d unit vectors per frame

cost volume  V[h, t, d] = <lips_h(t), speech_h(t + d)>      16 heads x T frames x 31 lags (-15..+15 frames)
2D conv over (time, lag), 3 residual blocks                   -> 64 channels x T x 31
peak-confidence pooling over time                             -> 64 x 31
self-attention across the 31 lags                             -> one logit per lag, L_d
wrong-speaker head (MLP on volume statistics)                 -> one more logit, L_null
```

`articsync/model.py`: `ArticulatoryStem`, `multihead_cost_volume`, `ACVDeconvBlock2D`, `ACVHead`.

Each part and the problem it targets:

- **Per-clip normalisation** (`delta_rms`). Lip features lose energy when the video is blurred or low frame rate. Old SyncNet compares raw distances, so a blurred clip looks dissimilar at every lag and is rejected. Normalising each clip's features removes the overall energy and keeps the shape over time.
- **Unit vectors, 16 heads.** Each head compares lips and speech in its own 16-d subspace by cosine similarity, so no single loud feature dominates and the score is bounded.
- **Cost volume over time and lag.** SyncNet and AV-HuBERT average similarity over time first and then look for a peak over lags. We keep the full time-by-lag grid. In a correctly synced clip, the high-similarity cells line up along the zero-lag column across many frames; for a different speaker they are scattered.
![cost volume](figures/cost_volume.png)

Similarity averaged over the 16 heads for one held-out clip (`results/heldout/cost_volume_examples.csv`, written by `scripts/dump_cost_volume.py`). Real pair: a bright column at lag 0. Audio 5 frames late: the column moves to lag +5. Another speaker: no column.

- **2D convolution over (time, lag).** Looks for that column structure: a 3x3 kernel plus a dilated 1x3 kernel along the lag axis that compares each lag with its neighbours two lags away.
- **Peak-confidence pooling.** For each frame we measure how sharply it peaks over lags (max, max minus mean, negative entropy) and weight frames by that, so frames with a closed mouth or silence count less than frames with clear articulation.
- **Lag self-attention.** Lets the 31 lag positions compare with each other before the final logits.
- **Wrong-speaker state.** A wrong speaker is not "the right speaker at some other offset", so it gets its own state, scored from statistics of the whole volume. The model outputs a distribution over 32 states: 31 lags plus "wrong speaker".

### Turning 32 states into one score

$$S = \Big[\operatorname{logsumexp}_{|d|\le 2} L_d - \log 5\Big] \;-\; \operatorname{logaddexp}\Big(\operatorname{logsumexp}_{|d|\ge 4} L_d - \log 24,\; L_{\text{null}}\Big)$$

In sync means within 2 frames (80 ms), which matches the small audio-video offsets already present in web video and broadcast tolerance. Out of sync means 4 or more frames off, or a wrong speaker. The `- log 5` and `- log 24` terms average instead of sum. Without them the 24 out-of-sync lags outvote the single wrong-speaker state by a factor of 24 (`+log 24`, about 3.2 in log-odds) and the score mostly measures time shifts. We found this on dev data and fixed it before the held-out run (`PREREGISTRATION.md`, section 4). `bayesian_posterior_log_odds` in `articsync/model.py`.

### Losses

`articsync/losses.py`, `compute_losses`. Total = frame + posterior + 0.90 x score + 0.65 x degraded.

- **Frame loss.** For each frame, the right audio frame must beat other audio frames at nearby lags (2 to 5 frames off, the hard cases) and audio frames from other clips in the batch at the same time step. Cross-entropy over these candidates.
- **Posterior loss.** Cross-entropy over the 32 states. Real pair: any lag within 1 frame of zero. Shifted pair: within 1 frame of the true shift. Wrong-speaker pair: the wrong-speaker state.
- **Score loss.** Binary cross-entropy on S: 1 for real, 0 for shifted and wrong-speaker pairs, plus a penalty when a negative pair scores above -2.
- **Degraded-view loss.** The posterior and score losses again on a degraded copy of the lip features: the 8 fps hold, or the features faded towards their mean with added noise. This teaches the head to stay calibrated when lip evidence is weak. It never sees compression or occlusion.

### Training

Training data is Split-A: 6,378 clips from 1,277 speakers in English, Japanese and Hindi (`data/manifests/train_split_a.csv`). Encoders frozen; only the stems and head train (about 1 M parameters [estimate]). 2,800 steps, batch 64, AdamW, learning rate 6e-4, 3 seeds. About 4 minutes per seed on one RTX 6000.

## 5. Which parts matter (dev sets only)

We trained every variant with 3 seeds and compared them on the two dev sets before touching the held-out set (`results/dev/leaderboard_dev.csv`, per seed in `per_seed_dev.csv`). The removal ablations were run on the two-stream version of the model (lips from both MultiVSR and a second lip encoder, VTP); the flagship drops VTP.

![ablation](figures/dev/ablation.png)

VoxBlink2 dev, rejection of real clips at the matched threshold, mean over clean, 8 fps, heavy compression and mouth covered:

| Variant | Change vs full model |
| --- | --- |
| no 2D convolution | +1.33 points (worse) |
| no peak-confidence pooling | +0.23 |
| no degraded-view training | -0.10 |
| no wrong-speaker head | -0.56 (better) |
| plain dot-product head (no cost volume) | -0.91 (better) |

On TalkVid dev the same comparison gives: no 2D convolution -2.13, no peak pooling -1.77, no degraded-view training -1.60, no wrong-speaker head -0.56, plain dot-product head +0.48.

Read this table plainly: the parts of the head do not give consistent gains. The 2D convolution helps on VoxBlink2 and hurts on TalkVid. A plain dot-product head on the same frozen features is as good as the full head on VoxBlink2 (4.04% clean for both) and slightly worse on TalkVid. Most of the improvement over published judges comes from the frozen multilingual encoders, per-clip normalisation and training the head on a matched mix of positive, shifted and wrong-speaker pairs; the cost-volume head adds the offset estimate and the separate wrong-speaker state but not a reliable drop in false rejections. We report it as the flagship because it was chosen on dev before the held-out run, and we show the dot-product head next to it on the held-out set.

Two further choices were made on dev data and locked before the held-out run (`PREREGISTRATION.md`, section 5):

- **Drop the second lip encoder.** The single-encoder model (ArticSync-ACV-Lite) beat the two-encoder model in all 9 dev comparisons, and its seed-to-seed spread on VoxBlink2 dev was a third as large. It is the flagship.
- **Keep the lip encoder frozen.** LoRA fine-tuning of MultiVSR (rank 16) lowered clean rejections on TalkVid (0.84% vs 1.42%) but made the judge worse at catching 5-frame shifts (shift AUC on VoxBlink2 dev 0.910 to 0.673) and worse under heavy compression (6.43% to 10.80%). Fine-tuning made the lip features better at telling speakers apart and worse at timing.

## 6. Held-out results

HELDOUT_SECTION

## 7. Limits

- ArticSync is a better wrong-speaker detector than a timing detector. At the 1% wrong-speaker threshold it accepts more 5-frame shifts than Synchformer does. A system that must catch small offsets should use the offset output or a second threshold on shifts.
- The removal ablations were run on the two-encoder model, not on the flagship.
- 8 fps is close to a training augmentation, so it is not an unseen condition for ArticSync.
- The six-language set has no compression condition and fewer than 100 clips for Portuguese, Russian, Arabic and French.
- We have one held-out split. A second, Split-B2, is sealed and unread for a later confirmation.
