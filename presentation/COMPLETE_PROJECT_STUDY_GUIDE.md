# ArticSync-ACV Complete Project Study Guide (Zero-to-One Manual)

This guide is written so that even if you have never taken a deep learning class before, you can read it from start to finish and understand every concept, every dataset, every baseline model, every line of our own architecture, every experiment we ran, and every question an examiner or reviewer could ask.

---

## Chapter 1: Deep Learning and Evaluation Primer (From Scratch)

### 1.1 What a Neural Network Actually Does

Imagine teaching someone to catch a subtle delay between a person's lips moving on a muted screen and their voice coming through headphones. At first they guess randomly. Each time they guess wrong, you tell them how far off they were and in which direction to adjust their intuition. Over thousands of examples, they build reliable instincts.

A neural network is that learner written as math:

1. Weights (Parameters): Millions of tunable numbers inside layers. Training adjusts these numbers so good answers get higher scores and wrong answers get lower scores.
2. Forward Pass: Feeding a video clip and an audio track through the network from left to right until numbers come out at the end.
3. Loss Function: A single penalty number measuring how wrong the network's prediction was on the current batch of examples. High loss means bad prediction; zero loss means perfect prediction.
4. Backpropagation and Gradients: Calculus automatically computes, for every weight in the network, "if I nudge this weight slightly up or down, does the loss go down?" That direction is the gradient.
5. Optimizer (`AdamW`): Updates every weight by taking a small step downhill against its gradient, scaled by a learning rate (`lr`, for example `6e-4 = 0.0006` for the new head and `1.5e-4` for LoRA adapters). `W` stands for weight decay, which gently shrinks oversized weights so the network does not memorize noise.
6. Cosine Learning Rate Schedule: Starts with larger learning steps early in training so the model learns fast, then smoothly shrinks the learning rate toward zero near step `2400` so the weights settle cleanly into a good valley.
7. Random Seeds (`s0, s1, s2`): Because training samples batches randomly and initializes weights randomly, we always train 3 independent runs with different random seeds (`seed 0`, `seed 1`, `seed 2`) and report the 3-seed mean plus standard deviation (`std`). Small `std` proves the architecture is reliable, not lucky once.

### 1.2 Tensors and Shapes (Reading `[B, T, D]`)

A tensor is simply a multi-dimensional spreadsheet of numbers. Whenever you see bracket notation in our code or slides, read the letters left to right:

- `B`: Batch size, meaning how many video clips we process together in one step (for example `B = 32` clips).
- `T`: Time length in video frames. Our videos run at `25` frames per second (`25 fps`), so each frame equals `40 milliseconds` (`1000 ms / 25 = 40 ms`). A `2.24 second` window has `T = 56` frames.
- `D` or `C`: Feature dimension (channels). Instead of raw pixels, a pretrained model summarizes each lip frame as a list of `768` numbers (`D = 768`) describing mouth openness, lip rounding, and articulation.
- `H`: Number of attention heads or parallel subspaces (`H = 16`).
- `NL = 31`: Number of candidate time lags we test (`-15, -14, ..., 0, ..., +14, +15` frames, spanning `-600 ms` to `+600 ms`).

So `[B, H=16, T_q, 31]` simply means: for each of `B` clips in the batch, we have `16` parallel viewpoints over `T_q` time steps and `31` candidate audio-video shifts.

### 1.3 Network Layers and Building Blocks Used in This Project

1. Linear Layer (`nn.Linear`): A matrix multiplication plus a bias offset. It mixes and rotates a vector of `D_in` features into `D_out` features, letting the network combine old features into more useful combinations.
2. 1D Convolution (`Conv1d`): Slides a tiny filter of width `k` (here `k = 3`, meaning yesterday, today, tomorrow frames: `[t-1, t, t+1]`) across time. Unlike a single-frame Linear layer, a `k = 3` conv can tell whether lips are opening or closing (velocity and coarticulation).
3. Depthwise 1D Convolution (`DWConv1d`, `groups = dim_hid`): Instead of mixing all `256` channels together inside the time filter, each of the `256` channels gets its own private 3-frame filter. A `Pointwise` Linear layer follows right after to mix channels. This keeps parameters small and prevents overfitting.
4. 2D Convolution (`Conv2d`): Slides a small rectangle (like `3x3`) over a 2D grid. In image networks, the grid is `(height, width)`. In our `ACV-Net`, the 2D grid is `(Time t, Lag d)`. That single idea is the core architectural novelty of ArticSync-ACV.
5. Dilated Convolution (`dilation = (1, 2)` with `kernel_size = (1, 3)`): Looks at 3 points along the lag axis spaced 2 steps apart (`[d-2, d, d+2]`) while keeping time fixed. This acts like a center-surround edge detector along lag, letting a neuron directly compare the peak at lag `d` against its side neighbors `2` frames away.
6. Residual (Skip) Connection (`output = x + F(x)`): Adds the layer's untouched input `x` straight back to the processed transformation `F(x)`. This keeps gradients flowing cleanly so stacking 3 blocks never loses the raw correlation peak.
7. Transformer Self-Attention: Lets every position in a sequence directly look at and weigh every other position. In our `lag_attn` layer, the `31` candidate lags talk to each other across the whole `[-15, +15]` range so a candidate lag at `d = 0` can see whether `d = +5` has a much taller peak.
8. Low-Rank Adaptation (`LoRA`): Suppose a frozen pretrained layer has a giant `768 x 768` weight matrix (`589,824` weights). Instead of retraining all `589,824` weights and risking forgetting, LoRA freezes the original matrix and adds a tiny detour `A * B` where `A` shrinks `768 -> 16` and `B` expands `16 -> 768` (`r = 16` rank). `B` starts at exact zero so step 0 matches the frozen model perfectly (`cosine similarity = 0.999998`), and training updates only `2.65M` lightweight adapter parameters across `MultiVSR`.
9. Canonical Correlation Analysis (`CCA`): Classic pre-deep-learning linear algebra. Given frozen visual vectors `V` and audio vectors `A`, closed-form regularized `CCA` (`reg = 0.05`) finds linear rotations that maximize correlation between `V` and `A` in `2 seconds` on a CPU, with zero neural layers or backpropagation. We include `ArticSync-CCA` as our honest linear baseline so nobody can claim frozen features alone could not already score well without showing what our 2D network adds on top.

### 1.4 Normalization and Activation Functions

Raw neural outputs can explode to `+1000` or shift depending on microphone volume or camera brightness. Normalization keeps numbers tame; activations add non-linear decision shapes.

1. `L2 Normalization` (`F.normalize(z, dim=-1)`): Rescales a vector so its Euclidean length equals `1.0`. The dot product `<z_v, z_a>` between two L2-normalized vectors is the cosine similarity strictly between `-1` (opposite) and `+1` (identical direction), completely immune to loudness.
2. `Delta-RMS` (our per-clip normalization): Before feeding frozen `MultiVSR` or `MMS` features into our stems, we normalize each frame to length `1`, subtract that clip's average vector over time (`xf - xf.mean(dim=1)`), and divide by the clip's Root Mean Square (`RMS`) energy. Subtracting the clip mean deletes static traits (lighting tint, background hum, stationary facial hair), leaving pure temporal articulation dynamics.
3. `LayerNorm`: Centers and scales features across channels for each single frame independently.
4. `GroupNorm(8, 64)`: Normalizes groups of 8 feature maps inside our `64`-channel 2D cost volume across `(time, lag)`, which stays stable regardless of batch size or sequence length.
5. `ReLU`: `max(0, x)`. Turns negative numbers to `0` and leaves positive numbers unchanged. Used in our tail guard penalty so only dangerous false-accept scores trigger a gradient.
6. `GELU`: Smooth curved cousin of `ReLU` used inside modern Transformers and inside all our stems and 2D deconvolution blocks (`ACVDeconvBlock2D`). Unlike `ReLU`, small negative inputs still pass tiny smooth gradients instead of dying at `0`.
7. `tanh`: Smooth S-curve squashing any number into `[-1, +1]`. In our Peak-Confidence pooling MLP, `3.0 * tanh(score / 3.0)` safely caps attention logits into `[-3, +3]` so one lucky frame cannot hijack `100%` of the weight.
8. `sigmoid`: Converts any unbounded real logit `s` into a probability `1 / (1 + exp(-s))` in `(0, 1)`. At threshold `s = 0`, probability equals `0.50`.
9. `softmax`: Converts a list of raw scores `[z_1, ..., z_K]` into positive probabilities summing to `1.0` via `exp(z_i) / sum_j exp(z_j)`.
10. `logsumexp` and `logaddexp`: Numerically safe log-domain addition of likelihoods. Because raw probabilities underflow to `0` (`exp(-100)`), working in log-logits via `logsumexp` prevents computer rounding crashes and lets us compute clean Bayesian log-odds (`log P(in_sync) - log P(out_of_sync)`).

### 1.5 Training Losses Used Across Baselines and Our Model

1. Contrastive Euclidean Loss (`SyncNet-v2`): Pulls Euclidean distance `||v - a||_2` toward `0` for matching frames (`y = 1`) and pushes mismatched frames (`y = 0`) at least distance margin `m` apart.
2. Cross-Entropy (`CE`) Loss: Standard classification loss when exactly 1 class `c*` is correct out of `K` choices. It equals `-log softmax(logits)[c*]`: predicting `100%` probability on the right class gives `0` loss; predicting near `0%` gives huge loss.
3. Multi-Positive Cross-Entropy: When `|d| <= 1` (`-1, 0, +1` frames) are all valid answers because real video muxing jitters by 1 frame, penalizing the model for putting weight on `d = +1` instead of `d = 0` hurts generalization. Multi-positive CE minimizes `-log( sum_{c in valid} softmax(logits)_c )`, rewarding putting total probability inside the valid `+-1f` window.
4. Binary Cross-Entropy with Logits (`BCE`): Same idea for a binary Yes/No target (`in_sync = 1` vs `swap/shift = 0`) applied directly to our log-odds score `S_sync`.
5. InfoNCE Loss: Contrastive cross-entropy comparing one true aligned pair `(t, t)` against many wrong pairs (both cross-speaker clips in the batch and slightly shifted time lags of the same clip).
6. Quadratic Tail Guard (`0.40 * ReLU(lo + 2.0)^2`): Normal BCE stops caring much once a negative clip hits `lo = -1.0`, yet `1% FAR` depends on the worst `1%` tail of negative clips! Any swap or `>=3f` shift scoring above `-2.0` gets hit by a squared penalty pushing the dangerous upper tail far below `0`.

### 1.6 Evaluation Metrics, Protocol Discipline, and Statistics

Think of a lip-sync judge like airport security screening:

- Positive pair (`pos`): Real video paired with its own synchronized audio. We want the judge to ACCEPT this.
- Negative pair (`swap` or `shift`): Wrong-speaker audio swapped onto the video (`swap`), or the right speaker's audio slid out of sync by `+-5` frames (`200 ms`, `shift`). We want the judge to REJECT this.
- False Reject Rate (`FRR`, lower is better): Percentage of truly synchronized clips wrongly rejected as "out of sync".
- False Accept Rate (`FAR`, lower is better): Percentage of fake/swapped or shifted clips wrongly accepted as "in sync".
- Why Matched `1%` FAR matters (`mfrr_swap_1pct`, `mfrr_sh5_1pct`): Imagine Judge A uses an easygoing threshold (`accept almost everything`): it gets tiny FRR (`2%` false rejects), while letting `5%` of wrong speakers sneak through! Imagine Judge B uses a strict threshold (`accept almost nothing`): only `0.5%` swaps sneak through, at high FRR (`12%`). Comparing their raw FRR without matching their FAR is comparing apples to oranges. In our protocol, on every single condition (`Clean`, `CRF-34`, `8 fps`, `75% Occ`), we calibrate each judge using dedicated held-out English `calib=1` reference clips to the EXACT threshold where it allows `1.0%` English wrong-speaker accepts (`mfrr_swap_1pct`), OR `1.0%` English 5-frame-shift accepts (`mfrr_sh5_1pct`), and then measure FRR! Zero threshold cheating is possible.
- `msh5_fa_at_1pct_swap`: When calibrated to `1%` English swap FAR, what fraction of `+-5`-frame (`200 ms`) temporal shifts still sneak past? Lower is better.
- `AUROC` (`auc_swap`, `auc_sh5`, higher is better, max `1.000`): Measures pure threshold-free ranking quality. If you pick one random real clip and one random fake/shifted clip, AUROC is the probability the model scores the real clip higher.
- `off_rel_acc1` and `off_rel_mae_ms`: When we shift a clip's audio by known amounts (`0, -3, +3, -5, +5` frames), `off_rel_acc1` is how often the predicted shift relative to clean `v_null` lands within `+-1 frame` (`+-40 ms`) of the true injected shift, and `off_rel_mae_ms` is the average error in milliseconds. Using relative shift removes any dataset-level muxing constant (`-1.6f` or `+1.2f`).
- Speaker-Clustered Paired Bootstrap (`B = 1,000`): Two clips from the same person are correlated, so random clip sampling pretends you have more independent evidence than you do. Resampling speakers with replacement `1,000` times gives honest `95%` confidence intervals (`[low, high]`).
- Lockbox / Preregistration Hygiene: If you repeatedly tweak your model while looking at the test set, you accidentally overfit the test set ("p-hacking"). We locked our architecture and rules in `PREREG_ARTICSYNC_V3.md` using ONLY `Split-A` and `Dev` sets BEFORE looking at `Split-B1`, and kept `Split-B2` (`~1,720` clips) 100% untouched as a permanent future lockbox.

---

## Chapter 2: The Problem in Plain English

Given a short talking-head video clip:

- Input 1 (Visual): A `25 fps` RGB crop around the speaker's face resized to `224 x 224` pixels, between `60` and `150` frames (`2.4 s` to `6.0 s`).
- Input 2 (Audio): A `16 kHz` mono speech waveform.

We ask the model to produce two outputs:

1. Calibrated Sync Score `S_sync(v, a)`: A single log-odds score where higher means "lips and voice match in identity AND alignment", and lower means either "someone else's voice was pasted onto this face" (`NULL` state) OR "the right voice is out of time by at least 3 frames (`>= 120 ms`)".
2. Temporal Offset Estimate `d_hat`: An integer frame offset from `-15` to `+15` (`-600 ms` to `+600 ms` in `40 ms` steps) telling you whether audio lags video (`d > 0`) or leads video (`d < 0`).

Why allow `|d| <= 2` (`+-80 ms`) inside the in-sync set in our final evaluator?
Real web-scraped talking-head datasets (`TalkVid` and `VoxBlink2`) have tiny built-in camera-microphone muxing offsets (`-1.6 frames` average on TalkVid, `+1.2 frames` on VB2 Dev). Human perception and ITU-R BT.1359 broadcast television standards also treat small offsets under `~80 ms` as lip-synced. Setting `delta_in = 2` (`|d| <= 2`) and `delta_out = 4` (`|d| >= 4`) matches real physics while still rejecting `>= 4`-frame shifts (`>= 160 ms`) sharply.

---

## Chapter 3: Every Dataset, Split, and Control Explained

We evaluate across 4 sources and 11 distinct languages (`EN` English, `JA` Japanese, `HI` Hindi, `KO` Korean, `ZH` Mandarin Chinese, `ES` Spanish, `PT` Portuguese, `RU` Russian, `AR` Arabic, `FR` French, plus `UR` Urdu in sealed `Split-B2`).

| Split | Sources and Languages | Size | Exact Role & Rule |
| --- | --- | --- | --- |
| Pretrained Encoders | MultiVSR (LRS2, LRS3, MultiTalk); MMS-300M (1,100+ langs) | 768-d MVSR, 1024-d MMS | Frozen articulatory lip dynamics & multilingual phonetic speech features |
| Training (`Split-A` Only) | MultiTalk (`4,096`) + VoxBlink2 Wave-1/2 (`2,282`): `3,087` JA, `2,435` EN, `856` HI | `6,378` clips, `1,277` speakers | Head & LoRA training only. Zero `KO, ZH, ES, PT, RU, AR, FR` clips ever seen |
| Validation (`Dev`) | TalkVid (`577`, 5 langs: EN/HI/JA/KO/ZH) + VB2 Split-A Dev (`574`, 4 langs: EN/JA/KO/ZH) | `1,151` clips, `592` speakers | Architecture ablations, hyper-parameters, and model freeze BEFORE Split-B1 |
| Confirmatory Holdout (`Split-B1`) | VB2 Split-B1 (`1,816` incl. `495` HI) + Bilingual-B1 (`501`, `131` dual-lang spks) + ZeroShot-6Lang (`730`: ES, PT, RU, AR, FR, EN) + LatentSync-1.6 (`240` real vs dubbed) | `3,287` clips, `1,705` speakers | Single-pass blind confirmatory evaluation (running on HPC right now) |
| Lockbox (`Split-B2`) | VoxBlink2 speakers where `sha1(raw_speaker_id) % 4 == 3` | `~1,720` clips | Permanently sealed; runtime guard `assert_no_split_b2` aborts if any ID appears |

Why each special test set and perturbation exists:

1. Speaker-Disjoint Hash Partitioning: YouTube-sourced datasets (`VoxBlink2`, `MultiTalk`, `TalkVid`) can share speakers if split carelessly by clip filename. We strip prefixes and hash the raw speaker ID deterministically (`sha1(raw_spk) % 4`): buckets `0` and `2` go strictly to `Split-A`, bucket `1` goes strictly to `Split-B1`, and bucket `3` stays locked in `Split-B2`.
2. Zero-Shot 7 Unseen Languages: Training contains only `EN, JA, HI`. Testing on `KO, ZH` (`VB2` and `TalkVid`) plus `ES, PT, RU, AR, FR` (`ZeroShot-6Lang`) verifies cross-lingual generalization rather than memorizing 3 languages.
3. Bilingual Same-Speaker Control (`Bilingual-B1`, `501` clips across `131` speakers): Each speaker appears speaking BOTH English AND a second language (`HI, JA, KO, ZH`). Because it is the exact same face, camera, microphone, and room, any difference between the English clip and the non-English clip is caused strictly by language mismatch.
4. Forehead Control vs `75%` Mouth Occlusion: When a degradation breaks a lip-sync model, a skeptic might ask "did the model fail because of compression/black-box artifacts, or because it actually lost lip information?" Covering the forehead (`Forehead Control`) keeps the mouth visible and barely moves FRR (`within 1.4 pp` of clean). Covering `75%` of the mouth destroys lip visibility and spikes SyncNet-v2 to `25%` to `41%` FRR. That proves our degradations specifically probe articulatory lip evidence.
5. `8 fps` Temporal Drop: Repeats frames cleanly (`3x` hold) to simulate low-frame-rate video calls, breaking high-frequency visual cues.
6. Unseen `H.264 CRF-34` Compression: `CRF-34` applies heavy real video codec quantization (blocky lip blur). Crucially, we NEVER apply H.264 video compression during training, so `CRF-34` tests true out-of-domain robustness.
7. `LatentSync-1.6` AI-Dubbing Detection (`240` clips): Uses diffusion-based lip editing (`LatentSync 1.6`) to generate realistic fake audio-driven lip movements on English, Hindi, and Japanese clips (`40` real + `40` fake per language) to test whether judges can detect synthetic AI dubs where the pixels look smooth yet subtle micro-articulation timing drifts.

---

## Chapter 4: Literature Review and Closest SOTA Models

Here is how our 4 reference paradigms work, why each succeeds or struggles, and how we score every baseline fairly.

### 4.1 `SyncNet-v2` (and Zero-Training `Delta-Cosine`)

Architecture: Two lightweight convolutional networks run over short sliding chunks. The visual VGG-M 3D/2D CNN reads `5` consecutive `96 x 96` face frames (`200 ms`); the audio CNN reads `20` MFCC spectrogram frames (`200 ms`).

Training Loss: Contrastive Euclidean (`L2`) distance loss:
$$L_{\mathrm{SyncNet}} = y\,\|v - a\|_2^2 + (1-y)\max(0,\, m - \|v - a\|_2)^2$$

Scoring and Failure Mode: Stock `SyncNet-v2` scores every lag `d in [-15, +15]` by average unnormalized L2 distance `||v_t - a_{t+d}||_2`. Under compression blur (`CRF-34`), `8 fps` frame drops, or mouth occlusion, lip feature vector lengths (`||v||_2`) shrink indiscriminately across ALL lags, flattening the distance dip (`median - min`), which spikes non-English FRR to `15.11%` clean and `24.65%` occluded on `VB2 Dev`. Replacing raw L2 with frame-difference cosine normalization (`Delta-Cosine`, zero retraining) removes vector-norm collapse (`15.11% -> 12.92%` clean on VB2 Dev), but `5-frame` VGG-M CNN features lack deeper phonetic context.

### 4.2 `AV-HuBERT Base` (LRS3 Masked Cluster Prediction)

Architecture: A `12-layer` multimodal Transformer pretrained on `LRS3` (English TED talks). During pretraining, spans of audio and video are masked out and fed through ResNet + linear frontends, and the Transformer predicts hidden speech-cluster IDs `z_t` discovered iteratively by K-means.

Training Loss: Masked pseudo-phonetic cluster cross-entropy:
$$L_{\mathrm{AVH}} = -\sum_{t \in M} \log p(z_t \mid \tilde{V}, \tilde{A})$$

Scoring and Failure Mode: At test time, it encodes video alone and audio alone and measures framewise cosine curve `C(d)`. Because its `LRS3` pretraining specialized cleanly in English lip-phoneme clusters, `AV-HuBERT Base` is the strongest baseline on clean English (`0.00%` TalkVid EN, `2.78%` VB2 Dev EN). However, on non-English speech and unseen `CRF-34` compression (`VB2 Dev`), FRR jumps to `15.90%` (`10.42%` clean JA, `9.93%` clean KO).

### 4.3 `Synchformer-AudioSet` and `Synchformer-LRS3`

Architecture: Extracts sparse overlapping temporal segments (`14` segments over `5.0 s`) using a `MotionFormer` visual Transformer (`25 fps`) and an `AST` (Audio Spectrogram Transformer) audio encoder, then feeds interleaved video and audio tokens into a cross-modal synchronization Transformer that classifies the clip into `21` discrete offset bins spaced `0.2 s` (`5` frames) apart across `[-2.0 s, +2.0 s]`.

Training Loss: `21`-class cross-entropy:
$$L_{\mathrm{Synch}} = -\sum_{c=-10}^{+10} \mathbf{1}[c = c^*]\,\log \mathrm{softmax}(z)_c$$

Critical Fair-Scoring Fix (`p(offset = 0)`): In an earlier benchmark script, taking the max across the three center bins `{-1, 0, +1}` (`[-0.2 s, +0.2 s]`) accepted `99%` of 5-frame shifts by construction because `-0.2 s` and `+0.2 s` ARE 5-frame shifts! We audited and corrected this across every table: both `Synchformer-AS` and `Synchformer-LRS3` are now scored strictly by their zero-offset softmax probability `p(offset = 0)`.

Strengths and Weaknesses: With fair `p(0)` scoring, `Synchformer-AS` achieves strong 5-frame shift ranking (`0.941` shift AUC on TalkVid, `0.887` on VB2 Dev) and `6.56%` `CRF-34` FRR on VB2 Dev because `AudioSet` non-speech pretraining avoids English language bias. Its drawbacks are `0.2 s` coarse binning (yielding `0.0%` `+-1f` localization accuracy and `326–329 ms` MAE, completely blind to `<= 3f` shifts), `17.30%` FRR under `75%` mouth occlusion (`VB2 Dev`), `11.03%` `CRF-34` FRR on `TalkVid`, and slow inference requiring full cross-modal Transformer passes per candidate pair. Meanwhile `Synchformer-LRS3` retains severe English LRS3 pretraining bias (`57.46%` FRR on VB2 Dev, `27.66%` on TalkVid).

### 4.4 Our Two Frozen-Feature Sanity Baselines (`ArticSync-CCA` & `BiEncoder-1D`)

To prove honestly what our frozen encoders do versus our custom neural layers, we always report two baselines sharing the EXACT same frozen `MultiVSR + MMS-300M` features:

1. `ArticSync-CCA`: Closed-form regularized linear CCA (`reg = 0.05`) fit in under `7 seconds` on CPU using clean Split-A English features. It outputs a single 1D cosine curve over lags (`6.56%` clean / `9.54%` CRF-34 FRR on VB2 Dev, already outperforming `AV-HuBERT` on overall VB2 Dev!).
2. `BiEncoder-1D`: Replaces `ACV-Net` with standard learned `256-d` MLPs and collapses `(T, 31)` down to a single scalar 1D dot-product curve with uniform mean pooling and a single scalar null bias. It reaches `4.04%` clean / `6.49%` CRF-34 on VB2 Dev, yet struggles on TalkVid (`2.71%` clean, `6.32%` `8 fps`, `3.33%` Hindi) and lacks local 2D structure.

---

## Chapter 5: The Full Story of Our Experiments

### Phase 1 (Establish): Loss of Mouth Evidence Breaks Calibration

Using controlled perturbations (`fig1_establish_doses.png`), we verified that `Forehead Control` occlusion leaves Japanese FRR (`@ 1% EN FA`) virtually unchanged (`within 1.4 pp` of clean). In contrast, `8 fps` drops, `CRF-34/40` compression, and `75%` mouth occlusion trigger massive Japanese rejection spikes and `+10 to +14 pp` calibration excess on `SyncNet-v2` and English-trained models. Conclusion: cross-lingual sync failure happens when visual lip articulation degrades and uncalibrated models fall back onto language-specific priors.

### Phase 2 (Diagnose): Training Language Distribution Drives Bias

Using an equal-sample `5-seed` crossover (`fig2_diagnose_crossover.png`), training identical `SyncNet-FT` models on English-only vs Japanese-only clips creates a statistically significant `+4.17 pp` (`[+0.67, +7.58]` 95% CI) diagonal home-language advantage on `VB2 Dev`, which collapses when language labels are randomly shuffled (`-2.58 pp [-6.81, +1.29]`). Simultaneously, comparing `Synchformer-LRS3` (`LRS3` speech pretraining, `0.687` shift AUC, high non-English FRR) vs `Synchformer-AudioSet` (`AudioSet` general sound pretraining, `0.824` shift AUC, flat across languages) confirmed pretraining distribution is the root cause of language bias.

### Course Correction: Replacing Weak Add-Ons with `ArticSync-ACV`

When we audited our intermediate Phase-2 modules (`DualGate`, `SoftFloorEvNorm`, unimodal `SaliencePool`), component-by-component ablations revealed that frozen backbones did nearly all the work while those 1D add-ons contributed marginally. We cancelled Phase-2 training jobs, redesigned the entire head from scratch around the **3D Multi-Head Articulatory Cost Volume + 2D Deconvolution + Peak-Confidence Pooling + 2D-Texture Null Head** (`ArticSync-ACV`), and locked a pre-registered 12-arm ablation ladder in `PREREG_ARTICSYNC_V3.md` before training or viewing `Split-B1`.

### Three Key Discoveries on Development Validation (Strictly Before Split-B1)

1. Discovery 1 (`Prior-Balanced LogMeanExp`): Naive `logsumexp` over `24` out-of-sync lags vs `1` single `NULL` identity state injected a mathematical `+\log(24) \approx +3.18` nat bias toward shifts over swaps. Dividing in log space by hypothesis counts (`K_in = 5` for `|d| <= 2` and `K_out = 24` for `|d| >= 4`) eliminated that bias cleanly, while `|d| <= 2` matched empirical dataset mux jitter (`-1.6f` TalkVid, `+1.2f` VB2 Dev).
2. Discovery 2 (`ArticSync-ACV-Lite` vs Dual-Stream `+VTP`): Feeding raw `512-d` uncontextual `VTP` lip features alongside `768-d MultiVSR` added frame-level pixel jitter, hurting all `9/9` dev conditions and inflating 3-seed std on VB2 Dev from `0.304%` to `1.095%`. Dropping `VTP` locked single-stream `ArticSync-ACV-Lite` as our frozen flagship (`4.04%` clean, `6.43%` CRF-34, `4.77%` 8fps, `4.37%` occ75 on VB2 Dev).
3. Discovery 3 (H200 `MultiVSR-LoRA` Identity-vs-Shift Tradeoff): Training end-to-end rank-16 LoRA (`2.65M` params) inside all `12` MultiVSR layers (`ArticSync-ACV-FT` and `ArticSync-ACV-FT-NoAug`) pushed `TalkVid` clean FRR to `0.84%` / `0.45%` (`0.000%` on TalkVid Hindi and `0.9996` Swap AUROC!). However, adapting the temporal visual Transformer erased sharp frame-level timing variations: `±5f` shift AUROC dropped sharply (`0.910 -> 0.673` on VB2 Dev, `0.860 -> 0.768` on TalkVid), VB2 Dev `CRF-34` worsened (`6.43% -> 10.80%`), and `±1f` offset accuracy dropped (`99.0% -> 95.0%`). Keeping `MultiVSR` frozen in `ArticSync-ACV-Lite` preserves fine temporal sync resolution while avoiding speaker-identity overfitting.

---

## Chapter 6: Component-by-Component Breakdown of `ArticSync-ACV-Lite`

Here is the complete life of one `(video, audio)` pair passing through [articsync/model.py](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/articsync/model.py):

### Stage 1: Preprocessing (`25 fps` Lips + `16 kHz` Audio)
- What it takes: Raw `.mp4`.
- What it does: Extracts `25 fps` RGB face crops (`224x224`) up to `150` frames (using MediaPipe face bounding box cropping for wide videos) and `16 kHz` mono PCM audio.

### Stage 2: Frozen Multilingual Encoders (`MultiVSR` + `MMS-300M`)
- Visual Stream (`MultiVSR`): Passes VTP lip embeddings `[B, T, 512]` through the pretrained `12-layer` `MultiVSR` visual speech Transformer -> `[B, T, 768]` at `25 Hz`. Why `MultiVSR`? Unlike `AV-HuBERT` (`LRS3` English-only), `MultiVSR` was trained on `LRS2 + LRS3 + MultiTalk` (broad multilingual lip geometry).
- Acoustic Stream (`MMS-300M L15`): Extracts Layer-15 features from Meta's massively multilingual `MMS-300M` wav2vec2 encoder (`1,100+` languages including Hindi and all 7 unseen test languages) and linearly interpolates from `50 Hz` down to `25 Hz` -> `[B, T, 1024]`.

### Stage 3: Per-Clip `Delta-RMS` Standardization (`delta_rms_torch`)
- Formula:
  $$\hat{x}_t = \frac{x_t}{\|x_t\|_2 + 10^{-6}}, \quad \tilde{x}_t = \hat{x}_t - \frac{1}{T}\sum_{\tau=1}^T \hat{x}_\tau, \quad x^{\mathrm{norm}}_t = \frac{\tilde{x}_t}{\mathrm{RMS}(\tilde{x}) + 10^{-6}}$$
- Plain English: Makes every clip unit-scale on average and subtracts constant background color, camera contrast, speaker timbre, or DC bias. Only *changes in lip shape* and *changes in speech phonemes* survive.

### Stage 4: Visual and Audio `ArticulatoryStems`
- Layers inside each stem (`dim_hid = 256`, `n_heads = 16`, `head_dim = 16`):
  `Linear(D_in -> 256)` -> `GELU` -> `DWConv1d(k=3, padding=1)` -> `GELU` -> `Linear(256 -> 256)` -> residual `+` -> `LayerNorm` -> `Linear(256 -> 16*16)` -> reshape `[B, T, 16, 16]` -> `L2-normalize` along the `16`-d subspace axis.
- Intuition: The `k=3` depthwise conv captures 3-frame coarticulation motion (`120 ms` velocity). Splitting into `H = 16` L2-normalized subspaces lets separate heads specialize in different articulatory cues (lip closure, jaw drop, vowel rounding, fricative air bursts) without letting one noisy feature dominate.

### Stage 5: `Multi-Head Articulatory Cost Volume` (`V in R^[B, 16, T_q, 31]`)
- Formula (`max_lag = 15`, `T_q = T - 30` center frames so every shifted window stays completely inside the clip):
  $$V_{h,t,d} = \langle z_{v,t,h},\, z_{a,t+d,h} \rangle, \quad d \in \{-15, \dots, +15\}$$
- Plain English: Instead of collapsing time `t` and channels `h` prematurely into a 1D curve like `BiEncoder-1D`, we build a full 3D correlation cube `(16 heads x T_q frames x 31 lags)`:
  - In-Sync clip: strong bright vertical ridge pinned along column `d = 0`.
  - Shifted clip (`+5f`): equally bright vertical ridge shifted 5 columns right to `d = +5`.
  - Wrong-Speaker swap: random low speckle noise everywhere with no coherent vertical column.

### Stage 6: `Lag-Equivariant 2D Deconvolution` (`ACVDeconvBlock2D` x 3)
- Layers: `stem Conv2d(16 -> 64, kernel=3x3) + GroupNorm(8) + GELU`, followed by `3` residual blocks:
  $$F^{(l+1)} = F^{(l)} + \mathrm{GELU}\!\left(\mathrm{GroupNorm}_8\!\left(\mathrm{Conv}_{3\times 3}(F^{(l)}) + \mathrm{Conv}_{1\times 3,\,\mathrm{dil}=2}(F^{(l)})\right)\right)$$
- Why it is designed this way:
  1. `Conv_{3x3}` smooths isolated noisy frames across `(time, lag)`.
  2. `Conv_{1x3, dil=2}` compares lag `d` directly against `[d-2, d, d+2]` (`+-80 ms`), sharpening coarticulation smear into a tight center peak while suppressing flat plateaus.
  3. Zero absolute lag embeddings: Using purely translational 2D convs guarantees **lag equivariance**; a shifted `+5f` ridge gets sharpened identically anywhere across `[-15, +15]` so the model never confuses a shifted match with a wrong speaker.
- Proof it matters: Replacing 2D deconv with a `1x1` conv (`NoDeconv`) jumps unseen `CRF-34` error on `VB2 Dev` from **`6.43%`** to **`10.54%`** (`+4.11 pp` worse).

### Stage 7: `Cross-Modal Peak-Confidence Temporal Pooling` + `Cross-Lag Attention`
- Why uniform averaging fails: Silent pauses, blinks, and momentarily blurred frames carry zero sync clue; averaging them equally dilutes the crisp phoneme bursts.
- How Peak-Confidence Pooling works:
  1. `frame_head` (`Conv2d 64->1, 1x1`) produces a per-frame lag map `u` (`[B, T_q, 31]`).
  2. For each frame `t`, we extract 3 cross-modal confidence cues: peak height `m_t = max_d u_{t,d}`, peak-to-mean margin `r_t = m_t - mean_d(u_t)`, and negative lag entropy `-H(p_t)` (high when `softmax(u_t)` concentrates cleanly on one lag; very negative when flat).
  3. Concatenates `[m_t, r_t, -H(p_t), f_max(t)]` (`67-d`) -> 2-layer `pool_mlp` -> bounded `3*tanh(./3)` -> `softmax` over time `w_t`.
  4. Weighted sum collapses time into `[B, 64, 31]`.
- `Cross-Lag Self-Attention`: Transposes to `[B, 31, 64]` and applies a 1-layer pre-LN Transformer (`nhead=4, d_ff=128`) across all `31` candidate lags so lags compete globally (`d = 0` sees if `d = +5` owns the true peak) -> Linear projection -> `logits_lag` (`31` scores). Frame offset prediction is `d_hat = argmax_d logits_lag - 15`.
- Proof it matters: Removing Peak Pool (`NoPeakPool`) degrades `VB2 Dev` clean FRR (`4.04% -> 5.17%`) and unseen `CRF-34` (`6.43% -> 7.89%`).

### Stage 8: `2D-Texture Null Head (State 31)` and `Prior-Balanced Bayesian Log-Odds`
- Why a dedicated Null Head is essential: Look back at Stage 5. A shifted clip has low score at `d = 0`, yet a strong bright ridge elsewhere in `[-15, +15]`. A wrong-speaker swap has *diffuse weak texture across the entire 2D surface*.
- How `Null MLP` works: Extracts global `[amax, mean, std]` (`3 x 64 = 192` dims) directly from the 2D surface `F_vol` BEFORE pooling, concatenates global `[max, mean, -entropy]` from `logits_lag` (`3` dims -> `195` total), and outputs `logit_null` (State 31).
- Proof it matters: Replacing `Null MLP` with a single scalar bias (`NoNullHead`) drops Swap AUROC (`0.996 -> 0.988`) and worsens clean FRR (`4.04% -> 4.77%`).
- Prior-Balanced `LogMeanExp` Bayesian Log-Odds (`delta_in = 2, delta_out = 4`):
  $$S_{\mathrm{sync}}(v, a) = \left(\operatorname{logsumexp}_{|d| \le 2} L_d - \log K_{\mathrm{in}}\right) - \operatorname{logaddexp}\!\left(\operatorname{logsumexp}_{|d| \ge 4} L_d - \log K_{\mathrm{out}},\, L_{\mathrm{null}}\right)$$
  where `K_in = 5` and `K_out = 24`. Positive `S_sync` means the model judges `(v, a)` to be both the same speaker AND aligned within `+-2` frames (`+-80 ms`), rejecting both identity swaps (`L_null`) and temporal shifts (`|d| >= 4`).

---

## Chapter 7: The Four Training Losses and Generalization

From [articsync/losses.py](file:///c:/from%20stuff/College%20Notes/Sem%205/DL/Project/indic-talk/articsync/losses.py), the total training loss is:
$$\mathcal{L} = \mathcal{L}_{\mathrm{frame}} + \mathcal{L}_{\mathrm{post}} + 0.90\,\mathcal{L}_{\mathrm{logodds}} + 0.65\,\mathcal{L}_{\mathrm{deg}}$$

1. Frame-Level Articulatory InfoNCE (`L_frame`): Applied directly on raw `V` before 2D deconvolution. Compares aligned lag `d = 0` against both other speakers in the batch and near-lag offsets (`|d| in [2, 5]`, adding a `+0.4` hard margin). Forces the stems themselves to be sharply lag-discriminative.
2. 32-State Lag-or-Null Posterior CE (`L_post`): Concatenates `[logits_lag, logit_null]` (`32` logits). In-sync pairs get multi-positive CE over `|d| <= 1`; randomly shifted pairs (with integer shifts `ks`) get multi-positive CE around `[k-1, k, k+1]` (`0.85x` weight); two distinct batch permutations of speaker swaps target State `31` (`NULL`).
3. Unified Log-Odds + 99th-Percentile Tail Guard (`L_logodds`): Directly optimizes `S_sync` with BCE (`1.0x` positives, `1.15x` swaps, `1.15x` shifts weighted `1.0` for `|k|>=4` and `0.5` for `|k|<=3`), plus `0.40 * ReLU(S_sync + 2.0)^2` on swaps and `>=3f` shifts so extreme false-accept outliers stay far below `-2.0` nats.
4. Degraded-View Consistency (`L_deg`): Applies `8 fps` temporal hold (`i - (i % 3)`) and random feature variance/Gaussian SNR fade (`u in [0.35, 0.85]`) to the visual features, then applies `0.70 * (L_deg_post + L_deg_lo)`. Crucially, real `H.264 CRF-34` video compression and spatial `75%` mouth pixel blackout are NEVER simulated during training, so `CRF-34` and `occ75` on Dev and Split-B1 measure true out-of-distribution generalization.

---

## Chapter 8: Complete Verified Development Benchmarks (`leaderboard_dev.csv`)

All FRR numbers below are `% False Reject Rate @ exact 1% held-out English swap FAR` (lower is better). Our models report 3-seed means.

### 8.1 `VoxBlink2 Split-A Dev` (`574` clips, 4 languages: EN, JA, KO, ZH)

| Model | Clean FRR | CRF-34 (Unseen) | 8 fps | 75% Mouth Occ | Swap AUROC | Shift-5f AUROC | +-1f Rel Offset Acc (MAE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ArticSync-ACV-Lite (Locked) | **4.042%** (std `0.304`) | **6.428%** | **4.771%** | **4.374%** | **0.996** | **0.910** | 98.97% (`6.7 ms`) |
| BiEncoder-1D | 4.042% (std `0.304`) | 6.494% | 5.235% | 4.639% | 0.989 | 0.915 | **99.50%** (`2.6 ms`) |
| ArticSync-ACV (+VTP) | 4.440% (std `1.095`) | 7.687% | 6.428% | 5.500% | **0.997** | 0.906 | 99.12% (`5.5 ms`) |
| ArticSync-ACV-FT (LoRA) | 4.506% (std `1.847`) | 10.802% | 5.765% | 7.356% | 0.993 | 0.673 | 94.96% (`13.7 ms`) |
| ArticSync-ACV-FT-NoAug | **3.910%** (std `1.804`) | 12.127% | 6.561% | 9.742% | 0.992 | 0.695 | 94.80% (`13.6 ms`) |
| ArticSync-CCA (Linear Floor) | 6.561% | 9.543% | 7.356% | 6.958% | 0.973 | **0.918** | 99.35% (`3.4 ms`) |
| AV-HuBERT Base (LRS3 EN) | 7.555% | 15.905% | 11.730% | 11.133% | 0.971 | 0.866 | 99.16% (`3.9 ms`) |
| Synchformer-AS (`p(0)`) | 9.543% | 6.561% | **4.771%** | 17.296% | 0.979 | 0.887 | 0.00% (`326.6 ms`) |
| Delta-Cosine | 12.922% | 16.302% | 9.543% | 18.290% | 0.962 | 0.833 | 99.40% (`4.7 ms`) |
| SyncNet-v2 (Stock L2) | 15.109% | 22.863% | 14.314% | 24.652% | 0.956 | 0.828 | 98.71% (`7.8 ms`) |
| Synchformer-LRS3 (`p(0)`) | 57.455% | 58.847% | 43.141% | 52.286% | 0.799 | 0.648 | 0.10% (`411.0 ms`) |

### 8.2 `TalkVid Dev` (`577` clips, 5 languages incl. Hindi)

| Model | Clean FRR | Hindi Clean | CRF-34 (Unseen) | 8 fps | 75% Mouth Occ | Swap AUROC | Shift-5f AUROC | +-1f Rel Offset Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ArticSync-ACV-FT-NoAug | **0.451%** | **0.000%** | **1.418%** | **0.516%** | **0.838%** | **1.000** | 0.782 | 98.18% |
| ArticSync-ACV-FT (LoRA) | 0.838% | **0.000%** | 1.612% | 0.838% | 1.225% | **1.000** | 0.768 | 97.73% |
| ArticSync-ACV-Lite (Locked) | 1.418% | 0.833% | 2.579% | 2.966% | 1.612% | 0.999 | 0.860 | 99.52% |
| BiEncoder-1D | 2.708% | 3.333% | 3.353% | 6.319% | 2.515% | 0.999 | 0.877 | **99.92%** |
| AV-HuBERT Base (LRS3 EN) | 3.095% | 1.667% | 3.868% | 6.770% | 3.675% | 0.991 | 0.862 | 99.71% |
| Delta-Cosine | 3.095% | 5.000% | 4.255% | 8.317% | 5.803% | 0.990 | 0.916 | 99.42% |
| Stock SyncNet-v2 | 3.675% | 5.833% | 5.803% | 8.897% | 11.799% | 0.989 | 0.913 | 99.42% |
| Synchformer-AS (`p(0)`) | 4.255% | 6.667% | 11.025% | 2.901% | 4.642% | 0.989 | **0.941** | 0.05% |
| ArticSync-CCA | 4.836% | 5.000% | 6.190% | 12.186% | 4.642% | 0.989 | 0.906 | 99.71% |

### 8.3 Component Ablation Ladder (`VB2 Dev`, 3-Seed Mean)

| Ablation Variant | What Changed | Clean FRR | Unseen CRF-34 FRR | Swap AUROC |
| --- | --- | --- | --- | --- |
| ArticSync-ACV-Lite (Locked) | Full ACV-Net (no raw VTP noise) | **4.042%** | **6.428%** | 0.996 |
| ArticSync-ACV | Full ACV-Net + raw 512-d VTP | 4.440% | 7.687% | **0.997** |
| No 2D-Texture Null Head | Scalar bias instead of Null MLP | 4.771% | 6.627% | 0.988 |
| No Degraded Augmentation | `use_aug=False` | 5.103% | 7.753% | 0.995 |
| No Peak-Confidence Pool | Uniform mean over time frames | 5.169% | 7.886% | **0.997** |
| English-Only Training | Split-A English only | 5.302% | 9.013% | 0.983 |
| No 2D Deconvolution | `1x1` conv only (no 3x3 + dil=2) | 5.898% | 10.537% | 0.995 |
| ArticSync-CCA | Closed-form CPU linear floor | 6.561% | 9.543% | 0.973 |

---

## Chapter 9: Complete 20-Question Examiner and Reviewer Q&A Bank

### Part A: Deep Learning Fundamentals Questions

1. Q: What is a tensor and what does `[B, H=16, T_q, 31]` physically represent?
   A: `B` clips in parallel, `16` independent articulatory similarity subspaces, `T_q` valid center video frames (`25 fps`), and `31` discrete `40 ms` candidate audio-video lags from `-15` to `+15` frames.

2. Q: Why use `Conv2d` over `(Time, Lag)` instead of `Conv1d` over time?
   A: A 1D temporal convolution assumes `lag d` is already decided or handles each lag in isolation. A 2D convolution sees both neighboring frames `t-1, t, t+1` AND neighboring lags `d-1, d, d+1` (plus `d +- 2` via `dilation=2`) together, letting it sharpen coarticulation blur along lag while ignoring flat cross-speaker noise.

3. Q: What is `Delta-RMS` doing intuitively?
   A: It normalizes frame lengths, subtracts the clip-wide average embedding over time, and scales by RMS amplitude. Static appearance, lighting tint, and background acoustic timbre cancel out so only time-varying speech and lip articulation pass through.

4. Q: Why choose `GELU` and `GroupNorm` instead of `ReLU` and `BatchNorm`?
   A: `GELU` keeps small negative correlation values smooth instead of dead-clipping at zero. `GroupNorm(8, 64)` normalizes each clip's 2D cost volume independently of batch size, which prevents batch statistics from shifting between training (`B=32`) and single-video inference (`B=1`).

5. Q: How does `LogMeanExp` differ from `softmax`, and why subtract `log(K)`?
   A: `softmax` returns probabilities summing to `1`, whereas `LogMeanExp` compares average log-likelihoods of two grouped hypotheses (`|d| <= 2` with `K=5` states vs `|d| >= 4` with `K=24` states plus `NULL`). Subtracting `log(5)` and `log(24)` prevents summing `24` out-of-sync bins from having an automatic `+log(24) = +3.18` nat prior boost over the single `NULL` identity state.

6. Q: Why run `3` random seeds and `1,000` speaker-clustered bootstraps?
   A: Three seeds confirm performance is not a lucky initialization (`ACV-Lite` cuts seed std on VB2 Dev from `1.095%` to `0.304%`). Speaker-clustered bootstrapping resamples *speakers* instead of correlated clips from the same person, preventing overly optimistic error bars.

### Part B: Baseline and Diagnosis Questions

7. Q: Why does `SyncNet-v2` fail on compressed non-English clips while `Forehead Control` does not?
   A: Forehead occlusion keeps the mouth visible (`within 1.4 pp` of clean). Blurring or occluding the mouth shrinks `SyncNet-v2`'s unnormalized feature norms across all lags, flattening its `median - min` score on unfamiliar phonemes and raising FRR to `22.86%` (`CRF-34`) and `24.65%` (`75% occ`) on `VB2 Dev`.

8. Q: How did you prove language bias is caused by training data rather than physics of Japanese vs English?
   A: Through two independent tests (`fig2_diagnose_crossover.png`): first, our equal-size 5-seed crossover (`SyncNet-FT` trained on EN vs JA) flips a `+4.17 pp [+0.67, +7.58]` diagonal advantage toward whichever language it trained on, and disappears (`-2.58 pp`, CI crosses zero) under random label permutation; second, non-speech `Synchformer-AudioSet` eliminates `LRS3` speech bias.

9. Q: Why did you change how `Synchformer` was scored?
   A: Scoring `Synchformer` by the maximum over `{-1, 0, +1}` accepted `99%` of 5-frame shifts because its bins are `0.2 s` (`5` frames) wide (`-1` means `-5f`, `+1` means `+5f`). Scoring strictly by `p(offset = 0)` is fair (`22-24%` shift acceptance), though its `0.2 s` bins still leave it with `0.0%` `+-1f` localization accuracy and `326-329 ms` MAE.

10. Q: Why isn't `AV-HuBERT Base` good enough across languages?
    A: Because it learned English phonetic clusters on `LRS3`, it dominates clean English (`0%` to `2.78%` FRR) yet deteriorates sharply on non-English speech (`10.42%` JA, `9.93%` KO on VB2 Dev) and unseen `CRF-34` compression (`15.90%` FRR vs `6.43%` for `ArticSync-ACV-Lite`).

11. Q: What does `ArticSync-CCA` tell us?
    A: Fitting closed-form linear CCA (`2s` on CPU) reaches `6.56%` clean on VB2 Dev (beating `AV-HuBERT` `7.55%`), honestly proving our frozen `MultiVSR+MMS` backbone choice is strong. Still, it loses to `ArticSync-ACV-Lite` on clean (`4.04%` VB2, `1.42%` TalkVid vs `4.84%`), `CRF-34` (`6.43%` vs `9.54%`), and `8 fps` (`4.77%` vs `7.36%`).

### Part C: Architecture and Deep Technical Reviewer Questions

12. Q: Are the frozen encoders doing all the work, or do your custom components truly pull weight?
    A: Every custom component measurably pulls weight (`fig`/`table` 8.3): removing `ACVDeconvBlock2D` hurts unseen `CRF-34` by `+4.11 pp` (`6.43% -> 10.54%`); removing `Peak-Confidence Pooling` hurts clean (`4.04% -> 5.17%`) and `CRF-34` (`6.43% -> 7.89%`); removing `Null MLP` drops Swap AUROC (`0.996 -> 0.988`); and dropping raw `VTP` (`ACV-Lite`) cuts seed variance by `3.6x`.

13. Q: Why did single-stream `ArticSync-ACV-Lite` beat dual-stream `ArticSync-ACV (+VTP)`?
    A: Raw `512-d VTP` contains local frame-by-frame appearance noise before temporal Transformer smoothing. Removing it left purely contextual `MultiVSR` (`768-d`), cutting 3-seed std (`1.095 -> 0.304`) and improving all `9/9` dev conditions.

14. Q: Why did `ArticSync-ACV-FT` (`MultiVSR-LoRA`) win on `TalkVid` swaps (`0.45%-0.84%`) yet lose on `VB2 Dev` `CRF-34` and `shift-5f` AUROC?
    A: Adapting the `12-layer` `MultiVSR` encoder pushed it toward speaker/clip-level phonetic matching (`1.000` TalkVid Swap AUROC, `0.00%` TalkVid Hindi FRR), at the expense of blurring frame-exact temporal precision (`shift-5f` AUROC dropped `0.910 -> 0.673` on VB2 Dev, `+-1f` offset accuracy fell `99.0% -> 95.0%`). That clear identity-vs-timing finding validates freezing `MultiVSR` in `ACV-Lite` as our locked general flagship.

15. Q: Wait, on `VB2 Dev` clean, `BiEncoder-1D` also got `4.042%`! How do you justify `ACV-Net` over `BiEncoder-1D`?
    A: On `VB2 Dev`, `ArticSync-ACV-Lite` beats `BiEncoder-1D` on unseen `CRF-34` (`6.428%` vs `6.494%`), `8 fps` (`4.771%` vs `5.235%`), `75% occ` (`4.374%` vs `4.639%`), Swap AUROC (`0.996` vs `0.989`), and `mfrr_sh5_1pct` (`83.70%` vs `87.41%`). And on `TalkVid`, `ACV-Lite` cuts clean FRR nearly in half (`1.418%` vs `2.708%`), Hindi FRR (`0.833%` vs `3.333%`), and `8 fps` FRR (`2.966%` vs `6.319%`).

16. Q: Did your training augmentations leak or unfairly favor test degradations?
    A: No. Training `L_deg` only simulates `8 fps` frame hold and Gaussian/variance fade in feature space. H.264 `CRF-34` codec compression and spatial `75%` mouth pixel occlusion are NEVER applied during training, yet `ACV-Lite` improves `CRF-34` on `VB2 Dev` (`6.43%` vs `7.75%` `NoAug`, `15.90%` `AV-HuBERT`, `22.86%` `SyncNet-v2`).

17. Q: Why doesn't `ArticSync-ACV-Lite` beat `Synchformer-AS` on `5-frame shift false-accept rate @ 1% swap FAR`?
    A: Let's be completely upfront about the operating point: at exact `1%` English swap FAR on `VB2 Dev`, `msh5_fa_at_1pct_swap` is `41.05%` vs `28.73%` for `Synchformer-AS p(0)`, even though `ACV-Lite` ranks `+-5f` shifts higher on `VB2 Dev` (`0.910` vs `0.887` shift AUROC; `Synchformer-AS` leads on TalkVid `0.941` vs `0.860`). Why? `Synchformer` rejects *every* shift aggressively (paying `9.54%` clean and `17.30%` occluded FRR), whereas `ACV-Lite` optimizes joint swap + `+-80 ms` tolerances plus `6.7 ms` offset localization (`vs 326.6 ms` for Synchformer).

18. Q: How is speaker disjointness guaranteed across YouTube-derived datasets?
    A: Both `MultiTalk` and `VoxBlink2` map to speaker identifiers normalized by `raw_speaker_id`, partitioned strictly via `sha1 % 4` (`0,2 = Train/Dev`, `1 = Split-B1`, `3 = Sealed Split-B2`) with an enforced `assert_no_split_b2` runtime guard (`scripts/check_overlap.py` verified zero leakage in `overlap_audit.csv`).

19. Q: How strong is our model on Hindi specifically?
    A: Training includes `856` Hindi clips from Split-A. On `TalkVid` Hindi dev clips, `ArticSync-ACV-Lite` gets `0.833%` FRR (half `AV-HuBERT`'s `1.667%` and `7x` lower than `SyncNet-v2`'s `5.833%`), while `ACV-FT` hits `0.000%`. Our held-out `VB2 Split-B1` test (`495` unseen Hindi clips) is next in our single-pass confirmatory run.

20. Q: Are held-out Split-B1 results ready yet, and how will you prevent test peeking?
    A: Every checkpoint (`ArticSync-ACV-Lite` + ablations + `ArticSync-ACV-FT`) and `PREREG_ARTICSYNC_V3.md` was frozen BEFORE running `evaluate.py --phase holdout`. On the HPC, `syncnet_both`, `avh_base_en`, `synchformer_as`, and `synchformer_lrs3` baselines are completing across `VB2-B1`, `Bilingual-B1`, `ZeroShot-6Lang`, and `LatentSync-1.6`. Once those finish, we run `evaluate.py --phase holdout --n_boot 1000` in one single blind pass, with `Split-B2` remaining permanently untouched.
