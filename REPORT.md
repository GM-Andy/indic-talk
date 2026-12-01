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

None of these is fully unseen by ArticSync. For about half of its training samples the lip features come from frames passed through a pixel augmentation (`low_evidence_pixel_aug` in `articsync/features.py`): lower contrast, a 2- or 3-frame hold, a blur from downscaling to 56 to 111 px, and, a quarter of the time, a grey patch over 45% to 80% of the mouth box. The mouth-covered test (75%) lies inside that range, the hold is close to the 8 fps test, and the blur is close to compression. H.264 itself is never applied in training.

**Confidence intervals.** 1,000 bootstrap resamples of speakers (not clips), paired across judges, so two judges are compared on the same resampled speakers.

## 2. Establish: judges reject real non-English speech, more so when the lips are hard to see

![establish](figures/establish.png)

Stock SyncNet on the VoxBlink2 dev set (`results/diagnosis/arm_summary_ci.csv`, arm `stock_syncnet`): on clean clips it rejects 4.2% of real English clips and 13.9% of real Japanese clips at the same threshold. Covering the forehead changes this little (5.6% and 15.3%). Removing lip evidence widens the gap: with 75% of the mouth covered it rejects 11.1% of English and 29.9% of Japanese clips, and 36.2% of Korean.

The forehead control is the point of this figure. It hides pixels without touching the mouth and the gap stays the same; every degradation that reduces lip evidence makes it larger. The judge falls back on something other than lip motion when lip motion is weak, and that something favours English.

The same holds for newer judges on the dev sets (`results/dev/leaderboard_dev.csv`, clean, pooled over languages, VoxBlink2 dev): AV-HuBERT trained on English rejects 7.6%, rising to 15.9% under heavy compression. Synchformer trained on English TED talks (LRS3) rejects 57.5% of real clips, including 58.3% of English ones, so its problem there is domain, not language. Synchformer trained on AudioSet rejects 9.5% clean and 17.3% with the mouth covered.

Synchformer predicts one of 21 offset classes 200 ms apart. We score it by the probability of the zero-offset class. An earlier version of our code took the best of the three middle classes, which accepts 5-frame shifts by construction because the neighbouring classes are 5-frame shifts.

Why not Synchformer's own argmax? Synchformer has no accept rule of its own, only a predicted offset class. `results/heldout/synch_accept_rules.csv` compares rules on Split-B1, clean, AudioSet checkpoint. Accepting only when the argmax class is 0 rejects 40.1% of real clips (macro over languages) and accepts 2.6% of wrong-speaker pairs and 15.4% of 5-frame shifts. On real English clips the argmax is 0 for 64.6% and one class early (-5 frames) for 32.7%, so the model's zero point on our inputs sits between two classes. Accepting the argmax within one class rejects 3.8% of real clips but accepts 10.2% of wrong-speaker pairs and 80.7% of 5-frame shifts, since a neighbouring class is a 5-frame shift. Thresholding p(offset = 0) at the 1% English wrong-speaker point gives 28.0% real rejected (28.7% in the leaderboard, which calibrates on the `calib = 1` subset), 1.2% wrong-speaker and 22.9% shifts accepted. Neither argmax rule is at matched strictness, so neither can be compared with the other judges; p(offset = 0) is the only one we can calibrate. The LRS3 checkpoint behaves the same way (argmax = 0: 40.0% real rejected).

## 3. Diagnose: the gap follows the training language

![crossover](figures/crossover.png)

To separate "the judge learned English" from "Japanese is harder to lip-read", we fine-tuned the same SyncNet twice with equal numbers of clips, once on English only and once on Japanese only, 5 seeds each, and tested both on both languages (VoxBlink2 dev, clean; `results/diagnosis/arm_summary_ci.csv`, arms `snft_en`, `snft_ja`).

| | tested on English | tested on Japanese |
| --- | --- | --- |
| fine-tuned on English | 7.5% | 21.8% |
| fine-tuned on Japanese | 5.3% | 11.2% |

Training on Japanese helps Japanese by 10.6 points and English by 2.2 points. Half the difference of those two, the home-language advantage, is +4.2 points with a 95% interval of [+0.7, +7.6] (`results/diagnosis/contrasts_ci.csv`, contrast `c2_crossover_diag_adv`, `vb2_dev`, `v_null`, metric `frr_1fa`). When we shuffle the language labels and recompute, the effect disappears: −2.6 points [−6.8, +1.3] (`contrasts_ci_permuted.csv`). It holds with the forehead covered (+4.9 [+1.2, +8.1]) and is larger under heavy compression (+6.7 [+0.8, +11.4]).

Japanese is also harder overall: both models reject more Japanese than English clips. So there are two effects, a language-independent difficulty and a training-language advantage, and the second is the one a judge can fix.

### Two cheap fixes inside SyncNet

Before building anything new we tried two fixes that keep SyncNet (same file and protocol, VoxBlink2 dev).

- **Train on more languages.** SyncNet fine-tuned on English and Japanese together (`snft_enja`) rejects 11.5% of real Japanese clips, close to the Japanese-only model. Korean, which it never saw, stays at 16.0% against 6.1% for English, worse than stock SyncNet (12.1%). Adding a language fixes that language only.
- **Normalise the features.** SyncNet's own features, normalised per clip and compared by cosine, with no training (`delta_cos`): with the mouth 75% covered, Japanese rejections fall from 29.9% to 15.3% and Korean from 36.2% to 17.7%. On clean clips Japanese is still 10.4% against English 2.8%. On held-out speakers this gives SyncNet nothing (52.8% vs 52.0%, `results/heldout`).

What this points to: per-clip normalisation helps when lip evidence is weak, but the language gap sits in features learned from one language, and fine-tuning cannot cover every language. A fix should start from strong pretrained features rather than a small sync network trained on one language, and the part that is trained should see several languages. Our first guess was that both encoders also need to be multilingual; section 6 tests that for the lip side, and it turns out to matter only when the mouth is mostly hidden.

## 4. Fix: ArticSync

### Starting point

The cheapest test of the "use multilingual encoders" idea needs no training. We take frozen MultiVSR (a lip reader trained on 13 languages, 768-d features at 25 fps) and frozen MMS-300M (speech, trained on over 1,000 languages, 1024-d at 25 fps after pooling), fit a linear CCA on clean English training clips, and score each delay by cosine similarity. This **CCA baseline** already rejects 6.6% of real clips on VoxBlink2 dev against AV-HuBERT's 7.6% (`leaderboard_dev.csv`, clean). Per language it rejects 6.9% of English, 6.2% of Japanese and 7.1% of Korean clips: on dev the language gap is gone. On held-out speakers part of it returns (Hindi 24.6% vs English 9.4%, section 6). The encoders carry most of the gain. ArticSync keeps the per-clip normalisation from the SyncNet test and replaces the linear fit with a small trained projection and trains it on the pairs a judge must tell apart.

### Architecture

![architecture](figures/architecture.png)

```
lips:   frames -> VTP front end (frozen) -> MultiVSR encoder (frozen); both outputs -> concatenate -> normalise per clip -> stem -> 256-d unit vector per frame
speech: wave   -> MMS-300M (frozen)                              -> normalise per clip -> stem -> 256-d unit vector per frame

similarity at delay d:  c(d) = mean over frames t of <lips(t), speech(t + d)>    31 delays, -15..+15 frames
delay logits:           L_d = scale x c(d)                                        scale is learned
wrong-speaker logit:    L_null = one learned number
```

`articsync/model.py`: `ArticulatoryStem`, `multihead_cost_volume` (with one head), `BiEncoderHead`. The arm is called `BiEncoder-1D` in `scripts/train.py` and in every CSV.

- **Frozen encoders.** The lip side is one pipeline read at two depths. Its visual front end ("VTP", 512-d per frame, `feature_extractor.pth`) comes from VTP, a lip reader trained on English. MultiVSR's transformer encoder runs on top of those front-end features and is trained on 13 languages (768-d). We feed both outputs to the stem. MMS-300M covers speech in over 1,000 languages. None of them is updated.
- **Per-clip normalisation** (`delta_rms`). Lip features lose energy when the video is blurred or low frame rate. Old SyncNet compares raw distances, so a blurred clip looks dissimilar at every delay and is rejected. We scale each frame to unit length, subtract the clip's average frame, and divide by the clip's overall size. What is left is how the features move over time.
- **Stem.** One small network per side: a linear layer, a 3-frame convolution over time, layer normalisation, and a linear layer to 256 numbers, scaled to length 1. These are the only trained weights apart from two numbers in the head.
- **Similarity at 31 delays.** For each delay from -15 to +15 frames (plus or minus 600 ms) we take the dot product of each lip frame with the speech frame that many steps later, and average over the clip. For a real clip the curve peaks near delay 0. If the audio is 5 frames late it peaks near +5. For another speaker it is flat.
- **Score.** The curve, times a learned scale, gives one logit per delay; a single learned number is the logit for "wrong speaker". The score S compares the evidence for "in sync" (delays within 1 frame of zero) against the evidence for "out of sync" (delays of 3 frames or more, or the wrong-speaker logit). S above the threshold means accept. `bayesian_posterior_log_odds` in `articsync/model.py` computes it; the cost-volume variant in section 5 uses the same function.

### Losses

`articsync/losses.py`, `compute_losses`. Total = frame + posterior + 0.90 x score + 0.65 x degraded.

- **Frame loss.** For each frame, the right audio frame must beat other audio frames at nearby lags (2 to 5 frames off, the hard cases) and audio frames from other clips in the batch at the same time step. Cross-entropy over these candidates.
- **Posterior loss.** Cross-entropy over the 32 states (31 delays plus wrong speaker). Real pair: any lag within 1 frame of zero. Shifted pair: within 1 frame of the true shift. Wrong-speaker pair: the wrong-speaker state.
- **Score loss.** Binary cross-entropy on S: 1 for real, 0 for shifted and wrong-speaker pairs, plus a penalty when a negative pair scores above -2.
- **Degraded-view loss.** The posterior and score losses again on a degraded copy of the lip features: the 8 fps hold, or the features faded towards their mean with added noise. This teaches the head to stay calibrated when lip evidence is weak. Separately, about half the training samples use lip features from augmented frames (blur, frame hold, part of the mouth covered; see section 1).

### Training

Training data is Split-A: 6,378 clips from 1,277 speakers in English, Japanese and Hindi (`data/manifests/train_split_a.csv`). Encoders frozen; only the stems and the two head numbers train (856,579 parameters, `results/heldout/latency_tiers.csv`). 2,800 steps, batch 64, AdamW, learning rate 6e-4, 3 seeds. About 4 minutes per seed on one RTX 6000.

### How ArticSync was chosen

`PREREGISTRATION.md` lists this model as the "standard 1D dot-product neural baseline" and locks a cost-volume variant (arm `ArticSync-ACV-Lite`, section 5) as the flagship, because it rejected fewer real clips on TalkVid dev (1.42% vs 2.71% clean, 2.97% vs 6.32% at 8 fps) and tied on VoxBlink2 dev (4.04% for both). On the held-out sets the two tie (section 6), and the dot-product model is the one whose every part can be explained, so we present it as ArticSync. This choice was made after the held-out run. The preregistered flagship's held-out numbers are reported next to it everywhere, and Split-B2 is still sealed for a confirmation.

## 5. What we added on top (dev sets only)

We trained every variant with 3 seeds and compared them on the two dev sets before touching the held-out set (`results/dev/leaderboard_dev.csv`, per seed in `per_seed_dev.csv`).

![what each step adds, dev](figures/dev/ladder.png)

Each bar adds one thing to the one before. Rejections of real clips at the matched threshold, clean:

| Step | VoxBlink2 dev | TalkVid dev |
| --- | --- | --- |
| frozen encoders + linear CCA, no training | 6.56% | 4.84% |
| ArticSync: trained stem and pairs | 4.04% | 2.71% |
| + cost-volume head, MultiVSR only (`ArticSync-ACV-Lite`) | 4.04% | 1.42% |
| + LoRA fine-tuning of MultiVSR (`ArticSync-ACV-FT`) | 4.51% | 0.84% |

**The cost-volume head.** Instead of averaging similarity over the clip first, it keeps the full grid of time by delay, in 16 separate 16-d subspaces, and reads it with a 2D convolution, a pooling step that weights frames by how sharply they peak, attention across delays and a small network for the wrong-speaker logit (`ACVHead` in `articsync/model.py`, 931,557 parameters with its stems). The idea was that in a real clip the high-similarity cells line up in one column during speech, while for another speaker they do not.

![cost volume](figures/cost_volume.png)

Similarity in the cost-volume variant, averaged over its 16 heads, for one held-out English clip (`results/heldout/cost_volume_examples.csv`, written by `scripts/dump_cost_volume.py`; dashed lines at lag 0 and +5). Dark green is high similarity. Real pair: the dark patches during speech (frames 45 to 95) sit between lags -3 and 0. Audio 5 frames late: the same patches move about 5 lags to the right. Another speaker: the patches drift diagonally and do not stay at one lag. Frames 20 to 45 are pale in all three panels, most likely a pause: little evidence either way. That variant's scores for these three pairs are +0.85, +0.44 and -3.70 (`cost_volume_examples_logits.csv`): the wrong speaker is rejected clearly, the 5-frame shift only weakly, the same weakness ArticSync has (section 6).

![removing one part at a time](figures/dev/head_parts.png)

Removing one part at a time from the two-encoder cost-volume model, VoxBlink2 dev, mean over clean, 8 fps, heavy compression and mouth covered:

| Part removed | Change in rejections |
| --- | --- |
| 2D convolution | +1.33 points (worse) |
| peak-confidence pooling | +0.23 |
| degraded-view training | -0.10 |
| wrong-speaker network | -0.56 (better) |
| whole head, replaced by the dot product | -0.91 (better) |

On TalkVid dev the same comparison gives -2.13, -1.77, -1.60, -0.56 and +0.48. The parts do not give consistent gains: the 2D convolution helps on VoxBlink2 and hurts on TalkVid. The head adds a time-by-delay picture that is nice to look at, not a reliable drop in false rejections.

**Fine-tuning the lip encoder.** LoRA fine-tuning of MultiVSR (rank 16) lowered clean rejections on TalkVid (0.84% vs 1.42%) but made the judge worse at catching 5-frame shifts (shift AUC on VoxBlink2 dev 0.910 to 0.673) and worse under heavy compression (6.43% to 10.80%). Fine-tuning made the lip features better at telling speakers apart and worse at timing. It stays an ablation.

## 6. Held-out results

Evaluated once, after `PREREGISTRATION.md` was locked. Two sets, neither used for training or model choice:

- **Split-B1**: 1,816 VoxBlink2 clips from 965 speakers whose ID hash puts them outside training and dev (Japanese 528, Hindi 495, Korean 358, English 223, Mandarin 212; `data/manifests/test_vb2_split_b1.csv`). 74 English clips (`calib=1`) set the threshold; the other 1,742 are scored.
- **Six languages never trained on**: 733 clips in Spanish, English, Portuguese, Russian, Arabic and French (`data/manifests/test_zeroshot_6lang.csv`). No compression condition.

Rejections of real clips at the matched threshold (1% of English wrong-speaker pairs accepted). ArticSync numbers are means over 3 seeds. Files: `results/heldout/leaderboard_holdout_vb2_b1.csv` and `leaderboard_holdout_zeroshot_6lang.csv`.

![per-language rejections, Split-B1](figures/language_gap.png)

### Clean clips

| Judge | Split-B1 | English | Hindi | Japanese | Korean | Mandarin | Six unseen languages |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SyncNet | 52.0% | 35.6 | 53.1 | 52.3 | 59.8 | 46.7 | 14.3% |
| AV-HuBERT (English) | 17.1% | 13.4 | 20.6 | 13.1 | 20.1 | 16.5 | 10.0% |
| Synchformer (AudioSet) | 28.7% | 27.5 | 35.4 | 22.4 | 29.9 | 27.4 | 7.3% |
| CCA on the frozen features | 18.2% | 9.4 | 24.7 | 16.9 | 18.4 | 12.3 | 2.6% |
| **ArticSync** | **11.3%** | 7.2 | 13.2 | 11.4 | 11.2 | 9.7 | **1.6%** |
| + cost-volume head | 11.0% | 8.5 | 12.5 | 9.5 | 12.1 | 11.0 | 2.7% |

![what each step adds, held out](figures/ladder.png)

Paired differences, ArticSync minus the other judge, with 95% intervals from 1,000 speaker-level bootstrap resamples (`paired_ci_holdout_*_biencoder.csv`; seed 0, so point values differ slightly from the 3-seed means):

| ArticSync minus | Split-B1, clean | Six unseen languages, clean |
| --- | --- | --- |
| SyncNet | -41.2 [-46.2, -37.9] | -12.9 [-16.2, -9.9] |
| AV-HuBERT | -6.3 [-11.0, -3.2] | -8.6 [-11.3, -6.3] |
| Synchformer | -17.9 [-25.4, -13.0] | -5.9 [-8.6, -3.5] |
| CCA, same features | -7.4 [-11.8, -4.6] | -1.2 [-3.2, +0.2] |
| + cost-volume head | +1.6 [-1.4, +4.7] | -0.8 [-1.5, +0.3] |

What this shows:

1. **The fix works on clean video.** ArticSync rejects fewer real clips than every published judge on both sets, and every interval excludes zero. On Split-B1 the spread across the five languages is 7.2% to 13.2%, against 35.6% to 59.8% for SyncNet. On the six unseen languages it stays between 0% and 4.8%.
2. **The gain comes from the frozen multilingual encoders and the trained pairs.** The cost-volume head is within 2 points of ArticSync everywhere and the paired interval includes zero. On the unseen languages even the untrained CCA is close. This confirms the dev reading in section 5.

### Degraded video

![rejections as the video degrades, Split-B1](figures/degradations.png)

| Split-B1 | clean | 8 fps | heavy compression | mouth 75% covered |
| --- | --- | --- | --- | --- |
| SyncNet | 52.0% | 58.1 | 57.0 | 80.0 |
| AV-HuBERT | 17.1% | 18.8 | 20.8 | 41.2 |
| Synchformer | 28.7% | 17.5 | 15.0 | 35.1 |
| ArticSync | 11.3% | 19.8 | 18.1 | 43.8 |
| + cost-volume head | 11.0% | 17.9 | 16.9 | 41.5 |

Once the video is degraded, ArticSync's clean-video advantage is gone: Synchformer is level or a few points better. The cost-volume variant is 1 to 2 points better than ArticSync here, and at 8 fps the paired interval excludes zero (-3.0 [-7.3, -1.1], seed 0); ArticSync minus Synchformer is +1.5 [-4.4, +6.6] at 8 fps, +1.9 [-2.8, +5.6] compressed and +7.5 [-4.5, +13.9] mouth covered: tied, with every interval including zero. With 75% of the mouth covered every judge rejects more than a third of real clips. On the six unseen languages the order flips: mouth covered, ArticSync 11.3%, cost-volume variant 15.9%, Synchformer 17.3%, CCA 10.3%.

### Catching small time shifts

![rejecting real clips vs accepting shifted ones](figures/tradeoff.png)

At the same threshold, ArticSync accepts 29.2% of clips whose audio is 5 frames (200 ms) late on Split-B1, against 22.7% for Synchformer and about 11% for SyncNet and AV-HuBERT (`msh5_fa_at_1pct_swap`); the cost-volume variant accepts 33.7%. Paired on seed 0, ArticSync minus Synchformer is +7.0 [+1.1, +16.8]. On the unseen languages the gap is larger (38.4% vs 12.8%, +25.6 [+20.4, +36.3]). ArticSync is tuned to say "same speaker or not". Its offset estimate is still good (within 1 frame of the true relative shift for 97.2% of shifted Split-B1 pairs, `off_rel_acc1`), so a system that must catch 200 ms shifts should threshold that estimate separately.

### Which lip encoder matters

ArticSync reads the lip pipeline at two depths: the English-trained VTP front end and the 13-language MultiVSR encoder built on top of it. They are not independent: the MultiVSR features are computed from the VTP features. We trained the same model with only one of them, 3 seeds each, and scored it once on the held-out sets (`results/heldout/encoder_swap/`, paired intervals on seed 0, both minus the variant):

| Lip encoder | Split-B1 clean | Six unseen, clean | Split-B1, mouth covered | Six unseen, mouth covered |
| --- | --- | --- | --- | --- |
| both (ArticSync) | 11.3% | 1.6% | 43.8% | 11.3% |
| MultiVSR only (13 languages) | 11.7% | 2.0% | 40.8% | 10.8% |
| VTP only (English) | 11.4% | 1.5% | 46.2% | 20.5% |

On clean video the lip reader's training language makes no difference: both minus MultiVSR-only is -0.2 [-1.8, +1.7] on Split-B1, both minus VTP-only 0.0 [-3.9, +2.6]. An English-trained lip reader, frozen and paired with a multilingual speech encoder and a mapping trained on three languages, does not bring back the language gap. The multilingual lip reader matters when lip evidence is scarce: with the mouth 75% covered on the six unseen languages, the English-only variant rejects 20.5% against 10.8%, and both minus VTP-only is -7.6 [-13.9, -3.9]. So the bias of the published judges is not explained by their lip side being English. Note that "MultiVSR only" still rests on the English-trained front end, so this test asks whether multilingual training on top of that front end matters, not whether a fully non-English lip encoder would differ. The likelier sources are what those judges learn end to end from one language's paired audio and video, and their speech side; we did not swap MMS for an English speech encoder, so the second is untested.

### Removing parts of the cost-volume head, held out

![held-out removal ablation](figures/head_parts.png)

Removing one part from the two-encoder cost-volume model and averaging over conditions, every removal except the degraded-view training lowered rejections on Split-B1, and every removal lowered them on the unseen languages (by 2.7 to 6.6 points). The held-out data does not support the claim that the 2D convolution, peak pooling or the wrong-speaker network reduce false rejections.

### Loss and normalisation ablations on ArticSync, held out

`results/ablations/` holds six ArticSync variants, three seeds each, trained after the main held-out run and scored on the dev sets, Split-B1 and the six unseen languages. The flagship was not changed on these results. Numbers are seed means at the 1% English wrong-speaker threshold; the range is over the three seeds.

| Variant | Split-B1 real clips rejected | Split-B1 5-frame shifts accepted | Six languages, real rejected | Six languages, shifts accepted | Dev real rejected |
|---|---|---|---|---|---|
| ArticSync (per-clip delta-RMS) | 11.3 (9.4 to 12.6) | 29.2 (27.6 to 31.4) | 1.6 | 38.4 | 2.7 |
| No frame loss | 12.0 (10.8 to 13.2) | 22.9 (20.2 to 24.6) | 2.5 | 29.5 | 2.6 |
| No delay loss | 10.8 (9.6 to 11.5) | 26.8 (25.9 to 28.6) | 1.8 | 33.9 | 2.8 |
| No score loss | 8.3 (8.2 to 8.6) | 34.1 (33.9 to 34.6) | 1.3 | 36.8 | 1.5 |
| No degraded loss | 10.5 (10.0 to 11.0) | 27.4 (26.7 to 28.8) | 1.8 | 34.3 | 2.6 |
| No normalisation | 6.0 (4.5 to 7.9) | 40.9 (34.7 to 45.5) | 1.8 | 33.9 | 2.3 |
| Plain L2 normalisation | 4.9 (4.5 to 5.6) | 43.8 (41.8 to 45.2) | 2.4 | 30.9 | 1.8 |

- On Split-B1, per-clip delta-RMS normalisation trades real clips for timing. Without it, or with plain L2 instead, real-clip rejections fall by about half and accepted 5-frame shifts rise by 12 to 15 points. The seed ranges do not overlap. With the mouth 75% covered the effect is larger: 43.8% for ArticSync against 25.1% without normalisation and 17.7% with L2.
- The trade-off does not carry over to the six unseen languages. There all variants reject 1.3% to 2.5% of real clips, and both normalisation variants accept fewer shifts than ArticSync. On the dev sets the differences are under one point.
- Removing any one loss moves Split-B1 real-clip rejections by less than seed noise; every paired interval against ArticSync includes zero. The frame loss costs timing: without it, ArticSync accepts 6.7 points fewer shifts [3.5, 9.9].
- Language gap on clean Split-B1 (most minus least rejected language): ArticSync 6.0 points, no normalisation 2.7, L2 5.4, no score loss 3.3.
- Reading: the normalisation that helped SyncNet in section 3 is not what makes ArticSync work. It buys timing sensitivity on one test set at the cost of real clips. Choosing a variant from these numbers would tune on the test set, so the reported model stays as it is, and the sealed Split-B2 decides.

### Same speaker, two languages

`bilingual_within_speaker.csv` compares each bilingual speaker's non-English clips with their own English clips (Split-B1, clean, 17 to 56 speakers per pair). For ArticSync the differences are -5.0 to +2.7 points (cost-volume variant -2.9 to +3.6). For SyncNet they are -2.6 to +5.9 points. Other judges reach 10 to 18 points in either direction, but only in the pairs with 17 to 19 speakers. Within the same face, camera and microphone, the language gap is much smaller than across speakers. Part of the cross-speaker gap in the first table may therefore come from who the speakers are and how they were filmed rather than from the language itself. The diagnosis in section 3 controls for this differently, by swapping the training language and keeping the test set fixed.

### Is the language gap beyond chance?

Per-language rates differ by chance alone, and more so at higher rejection rates. For each judge we fix its threshold, keep each clip's accept or reject decision, and shuffle language labels across speakers 10,000 times (each speaker keeps all its clips). Three statistics: the spread (highest minus lowest language), a chi-square across languages (divides by p(1-p), so it does not grow with the base rate), and the non-English to English rejection ratio. p is the share of shuffles at least as extreme as the real labels (`language_bias_test.csv`, per-language rates in `language_bias_rates.csv`; `scripts/language_bias_test.py`). ArticSync decisions are averaged over its 3 seeds.

![language spread vs shuffled labels](figures/language_bias.png)

Split-B1, clean:

| Judge | English | Non-English | Spread (shuffled 95%) | p, spread | p, chi-square | Ratio | p, ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SyncNet | 35.6% | 53.5% | 24.2 (13.4) | <0.001 | <0.001 | 1.50 | <0.001 |
| Synchformer (LRS3) | 26.8% | 40.0% | 18.6 (13.2) | 0.002 | 0.002 | 1.49 | 0.001 |
| Synchformer (AudioSet) | 27.5% | 28.8% | 13.0 (12.5) | 0.040 | 0.003 | 1.05 | 0.40 |
| AV-HuBERT | 13.5% | 18.4% | 8.9 (10.7) | 0.14 | 0.015 | 1.36 | 0.10 |
| CCA, same features | 9.4% | 19.0% | 15.3 (10.2) | 0.001 | <0.001 | 2.02 | 0.003 |
| **ArticSync** | 7.2% | 11.7% | 6.0 (7.7) | 0.19 | 0.32 | 1.63 | 0.044 |
| + cost-volume head | 8.5% | 11.2% | 4.0 (6.9) | 0.47 | 0.35 | 1.32 | 0.13 |

What holds and what does not:

- SyncNet and Synchformer (LRS3) treat languages differently far beyond chance, and against non-English on every statistic.
- Synchformer (AudioSet) and AV-HuBERT differ between languages more than chance on the chi-square, but not systematically against non-English (ratio p = 0.40 and 0.10).
- ArticSync's per-language differences are within what shuffling gives (spread p = 0.19, chi-square p = 0.32). Its English rate is still the lowest; the non-English to English ratio is borderline (1.63, p = 0.044; with 3 statistics for each of 7 judges this does not survive a Bonferroni correction). The supported statement is "no evidence of a language effect", not "proven equal".
- The untrained CCA on the same encoders has a clear gap (ratio 2.02, p = 0.003). Training the projection on three languages is what removes it.
- With the mouth 75% covered the gap comes back for ArticSync (spread 16.5 points, p = 0.003); the cost-volume variant stays within chance (p = 0.14).
- On the six unseen languages only SyncNet's clean differences exceed chance (spread p = 0.012); its per-language groups are small (37 to 267 clips), so this set has little power.

### Real video vs LatentSync dubs

`latentsync_detection.csv`: 120 real Split-B1 clips and 112 fakes in which LatentSync 1.6 regenerated the mouth of the same video to match another speaker's audio (`data/manifests/test_latentsync_b1.csv`; 8 fakes have no features and are skipped). AUROC for telling real from dubbed by the sync score:

| Judge | AUROC |
| --- | --- |
| Synchformer (LRS3) | 0.77 |
| ArticSync | 0.66 |
| cost-volume variant | 0.66 |
| AV-HuBERT | 0.53 |
| SyncNet | 0.36 |
| Synchformer (AudioSet) | 0.25 |

No judge separates good lip-sync dubs from real video well. SyncNet and Synchformer (AudioSet) score the dubs as *more* in sync than the real clips; LatentSync is trained with a SyncNet-style sync loss, so this is expected for SyncNet. A sync judge measures whether lips and audio agree, not whether a video is real.

### Cost

`results/heldout/compute_bench.csv`, measured on one MIG slice (1g.24gb) of an RTX PRO 6000 Blackwell, fp16 autocast as in our evaluation, median of 20 runs. Face detection, cropping and decoding are excluded for both models.

| | ArticSync | Synchformer (AudioSet) |
|---|---|---|
| Trained parameters | 856,579 | all (released checkpoint, not trained by us) |
| Parameters that run per clip | 301M (VTP front end, MultiVSR encoder, MMS-300M first 15 layers, head) | 232M |
| Parameters loaded | 608M (includes MultiVSR's unused decoder and the unused MMS layers) | 237M |
| Compute per 10 s clip | 1.87 TFLOPs | 11.4 TFLOPs (two 4.8 s windows) |
| Latency per 10 s clip | 119 ms | 475 ms |
| Peak GPU memory | 4.0 GB | 2.4 GB |
| Head only, features cached | 0.43 GFLOPs, 1.5 ms | n/a |

ArticSync needs about 6 times fewer FLOPs and is about 4 times faster per clip, mainly because its lip encoder sees a 96 x 96 mouth crop while Synchformer runs a video transformer on 224 x 224 frames. It runs and holds more parameters and uses more memory. Its features are computed once per clip; scoring many audio candidates against one video (as in our wrong-speaker tests) then costs only the head.

Training cost: one ArticSync seed trains in 2.5 to 3 minutes on one 1g.24gb slice from cached features (18 ablation runs: 49 slice-minutes in total). Feature extraction is the larger cost: about 0.12 s of slice time per 10 s clip for the encoders [estimate from the latency above], so under an hour of slice time for the roughly 10,000 clips in all sets and conditions [estimate]; decoding and face cropping took longer than the encoders. Scoring all judges' cached outputs for one held-out set takes 1.5 to 5.5 minutes on 8 to 16 CPU cores. We did not train Synchformer and do not quote its training cost.

## 7. Limits

- ArticSync is a better wrong-speaker detector than a timing detector. At the 1% wrong-speaker threshold it accepts more 5-frame shifts than Synchformer does. A system that must catch small offsets should use the offset output or a second threshold on shifts.
- The advantage is on clean video. On degraded Split-B1 video Synchformer is level or slightly better.
- ArticSync was presented as the main model after the held-out run; the preregistered flagship was the cost-volume variant. The two tie on clean held-out video, and both are reported. Split-B2 is sealed and unread and will confirm or refute the choice.
- We tested which lip encoder matters (section 6) but not which speech encoder matters: every ArticSync variant uses the multilingual MMS. The encoder-swap variants were trained and scored after the main held-out run.
- The cost-volume removal ablations were run on the two-encoder cost-volume model. The ArticSync loss and normalisation ablations were trained and scored after the main held-out run.
- The LatentSync set is small (232 clips) and has one generator.
- Bootstrap intervals are computed on one seed per model; seed-to-seed spread is in the `*_std` columns of the leaderboards.
- 8 fps, mouth covering and blur are close to training augmentations, so the degraded-video tests are not unseen conditions. Only H.264 compression is never applied in training.
- The six-language set has no compression condition and fewer than 100 clips for Portuguese, Russian, Arabic and French.
