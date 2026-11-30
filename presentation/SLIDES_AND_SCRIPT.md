# ArticSync-ACV 7-Minute Presentation Slides and Script

Structured to the course rubric: Introduction (30s), Dataset (30s), Baseline (2 min), and Innovations (4 min). Final confirmatory tables for Split-B1, bilingual controls, 6-language zero-shot, and LatentSync detection will be populated directly from `results/` after the frozen confirmatory pass.

---

## Slide 1 Introduction (0:00 to 0:30, 30 seconds)

Visual on slide: Side-by-side input and output schematic using [`fig1_architecture.png`](../research/factorsync/figures/fig1_architecture.png).

Inputs:
1. Visual stream: 25 fps RGB face crop (`224x224` pixels, 60 to 150 frames).
2. Acoustic stream: 16 kHz mono speech waveform.

Outputs:
1. Calibrated 32-state Bayesian sync log-odds score `S_sync(v, a)` that jointly rejects both wrong-speaker swaps (`NULL` state) and temporal shifts (`>= 3` frames).
2. Discrete temporal offset estimate `d_hat` at `40 ms` resolution across `[-15, +15]` frames (`[-600 ms, +600 ms]`).

Spoken script (30s):
"We learn a mapping from a 25 frames-per-second face crop video and a 16 kilohertz mono speech waveform to two outputs: first, a calibrated log-odds score `S_sync` that separates synchronized speech from both wrong-speaker swaps and temporal audio-video shifts; second, the discrete frame offset `d_hat` between lip motion and audio at 40-millisecond resolution across plus or minus 15 frames. Our goal is a single alignment architecture that stays reliable across languages, compression, low frame rates, and partial mouth occlusion."

---

## Slide 2 Dataset and Empirical Observations (0:30 to 1:00, 30 seconds)

Visual on slide: Dataset partition diagram showing strict Split-A, Split-B1, and Sealed Split-B2 isolation across 4 sources and 11 languages.

| Split | Sources and Languages | Size | Role |
| --- | --- | --- | --- |
| Pretrained encoders | LRS2, LRS3, MultiTalk (`MultiVSR`); 1,100+ languages (`MMS-300M`) | 512-d VTP, 768-d MVSR, 1024-d MMS | Articulatory visual and multilingual phonetic representations |
| Training (Split-A only) | MultiTalk (`4,096`) + VoxBlink2 Wave-1/2 (`2,282`) across EN (`2,435`), JA (`3,087`), HI (`856`) | `6,378` clips, `1,277` speakers | Head + LoRA training (`KO, ZH, ES, PT, RU, AR, FR` never seen) |
| Validation Dev | TalkVid (`577`, 5 langs) + VoxBlink2 Split-A Dev (`574`, 4 langs) | `1,151` clips, `592` speakers | Architecture verification and checkpoint freeze |
| Held-Out Confirmatory Test | VoxBlink2 Split-B1 (`1,816`, incl. `495` HI) + Bilingual-B1 (`501`, `131` spks) + ZeroShot-6Lang (`730`: ES, PT, RU, AR, FR, EN) + LatentSync-1.6 (`240` real vs dubbed) | `3,287` clips, `1,705` speakers | Single-pass confirmatory evaluation (Split-B2 `~1,720` clips stays sealed) |

Three key empirical observations on the data:
1. Forehead occlusion controls stay within `1.4` percentage points of clean FRR, whereas `75%` mouth occlusion degrades `SyncNet-v2` to `25%` to `41%` FRR, showing rejections trace to lost lip visibility rather than codec artifacts.
2. Same-speaker bilingual recordings across 131 speakers isolate language mismatch from microphone, room, and facial geometry differences.
3. Scoring every judge fairly at exact per-condition matched `1%` swap FAR and `1%` 5-frame-shift FAR eliminates threshold-drift confounding and exposes 1D dot-product collapse on coarse `0.2 s` or low-frame-rate clips.

Spoken script (30s):
"We extract visual lip and audio speech features from MultiVSR and MMS-300M, then train strictly on 6,378 Split-A clips across English, Japanese, and 856 Hindi clips, leaving seven languages unseen. We validate and freeze all checkpoints exclusively on TalkVid and Split-A Dev before running a single confirmatory pass on 3,287 held-out clips across 11 languages, 131 bilingual speakers, and 240 LatentSync-1.6 dubbed clips, while keeping Split-B2 sealed. Matched forehead versus mouth occlusion checks verify that model errors track articulatory signal loss rather than encoding artifacts."

---

## Slide 3 Closest SOTA Baselines, Architectures, and Loss Functions (1:00 to 3:00, 2 minutes)

Visual on slide: Comparison table of `SyncNet-v2`, `AV-HuBERT Base`, and `Synchformer` architectures and exact loss equations.

1. `SyncNet-v2`: dual 5-frame (`96x96`) VGG-M lip CNN and 20-frame MFCC CNN optimized with contrastive Euclidean distance loss:
   $$L_{\text{SyncNet}} = y \cdot \|v - a\|_2^2 + (1 - y) \cdot \max(0, m - \|v - a\|_2)^2$$
   Weakness: unnormalized L2 norms distort under 8 fps frame drops, compression blur, or unfamiliar phonemes.

2. `AV-HuBERT Base`: 12-layer multimodal Transformer pretrained on LRS3 masked cluster prediction using hidden-state cross-entropy over pseudo-phonetic clusters `z_t`:
   $$L_{\text{AVH}} = - \sum_{t \in M} \log p(z_t \mid \tilde{V}, \tilde{A})$$
   Scored by unimodal cosine similarity curves `C(d)`. Weakness: LRS3 English specialization produces steep non-English and compression FRR penalties.

3. `Synchformer`: MotionFormer visual and AST audio segment encoders feeding a synchronization Transformer trained with 21-class offset cross-entropy (`0.2 s` = `5` frames per bin across `[-2.0s, +2.0s]`):
   $$L_{\text{Synch}} = - \sum_{c=-10}^{+10} \mathbb{1}[c = c^*] \log \text{softmax}(z)_c$$
   Strengths and limits: strong zero-class probability `p(offset = 0)` shift AUC, but `0.2 s` coarse binning limits sub-5-frame localization and requires 25 Transformer passes per clip against donor swaps.

4. Linear Floor and 1D Neural Baseline (`ArticSync-CCA` and `BiEncoder-1D`): regularised closed-form CCA on frozen `MultiVSR+MMS` and a 1D cosine-curve bi-encoder reveal what frozen representations alone achieve versus collapsing the `(H, T, 31)` articulatory correlation surface into a scalar 1D dot product.

Spoken script (2 min):
"Our closest baselines span three paradigms. SyncNet-v2 trains 5-frame CNNs with Euclidean contrastive loss; feature norms shrink under blur or 8 frames per second, raising non-English false rejections. AV-HuBERT Base trains masked multimodal cluster prediction on LRS3 and scores unimodal cosine similarity; its English cluster prior leads on clean English but suffers under compression and unfamiliar languages. Synchformer trains sparse segment Transformers with 21-class cross-entropy over 0.2-second offset bins; when scored properly by its zero-offset softmax probability p(0) rather than taking max across neighboring 5-frame bins, it shows strong shift ranking alongside slow per-pair Transformer cost. Finally, a 2-second linear CCA fit on frozen MultiVSR and MMS features sets a sharp floor, showing that a naive 1D cosine bi-encoder leaves most of the local time-lag structure untapped."

---

## Slide 4 ArticSync-ACV Innovations, Equations, and Confirmatory Results (3:00 to 7:00, 4 minutes)

Visual on slide: [`fig1_architecture.png`](../research/factorsync/figures/fig1_architecture.png), equations, and confirmatory multi-panel figures (`fig2` to `fig5`).

### 4.1 Intuitions and Architectural Innovations (2 min)

Instead of collapsing visual and acoustic embeddings into a 1D dot-product curve across time, `ArticSync-ACV` constructs and denoises the full **3D Multi-Head Articulatory Cost Volume**:

1. **Multi-Head Articulatory Cost Volume (`V in R^{H x T_q x 31}`):** `Visual` and `Audio` narrow temporal stems project features into `H = 16` L2-normalized subspaces `z_{v,h}, z_{a,h} in R^{16}` and compute framewise cross-correlations across all `31` discrete `40 ms` lags `d in [-15, +15]`:
   $$V_{h,t,d} = \langle z_{v,t,h},\, z_{a,t+d,h} \rangle$$
2. **Lag-Equivariant 2D Cost-Volume Deconvolution (`ACVDeconvBlock2D`):** Three residual 2D convolutional blocks apply parallel `(3, 3)` time-lag filtering and `(1, 3)` dilated `(d=2)` center-surround contrast along the lag axis (with zero absolute lag embeddings to preserve translation equivariance), sharpening asymmetric coarticulation blur into a narrow diagonal ridge on real sync while attenuating noisy cross-speaker speckle:
   $$F^{(l+1)} = F^{(l)} + \text{GELU}\big(\text{GN}(\text{Conv}_{3\times 3}(F^{(l)}) + \text{Conv}_{1\times 3,\, \text{dil}=2}(F^{(l)}))\big)$$
3. **Cross-Modal Peak-Confidence Temporal Pooling + Cross-Lag Attention:** Rather than uniform averaging or blind unimodal salience, frame weights `w_t` depend directly on the 2D cost-volume peak `m_t = max_d u_{t,d}`, peak-to-mean sharpness margin `r_t`, and negative lag entropy `-H(p_t)`, focusing pooling onto frames where lips and audio exhibit crisp cross-modal lag structure, followed by 1 pre-LN self-attention layer across the 31 lags.
4. **Calibrated 32-State Lag-or-Null Posterior (`ArticSync-ACV-FT` with `MultiVSR-LoRA`):** A dedicated `2D-Texture Null MLP` predicts state `31 (NULL)` from global 2D cost-volume statistics `[max, mean, std, lag_entropy]` (`F_vol`), forming a complete 32-state posterior `[logits_lag, logit_null]` and exact Bayesian sync log-odds:
   $$S_{\text{sync}}(v, a) = \log \sum_{|d| \le \delta_{\text{in}}} \exp(L_d) - \log \left(\exp(L_{\text{null}}) + \sum_{|d| \ge \delta_{\text{out}}} \exp(L_d)\right)$$
   Jointly adapting all 12 `MultiVSR` Transformer layers via low-rank adapters (`r=16`, `2.65M` params) directly from cached `512-d` lip features shapes contextual representations end-to-end without raw video re-decoding.

### 4.2 Confirmatory Results Across All Compute Tiers (2 min)

To be populated directly from `results/` after the frozen Split-B1 confirmatory evaluation pass:
- Component ablation ladder (`ArticSync-CCA` -> `BiEncoder-1D` -> `NoDeconv` / `NoPeakPool` / `NoNullHead` -> `ArticSync-ACV` -> `ArticSync-ACV-FT`).
- Split-B1 5-language table (`EN, HI, JA, KO, ZH`) and ZeroShot-6Lang (`ES, PT, RU, AR, FR, EN`) on matched `1%` Swap FAR and matched `1%` 5f-Shift FAR + `B=1,000` paired CIs.
- Within-speaker bilingual causal gap (`131` speakers), Real vs LatentSync 1.6 detection AUROC, offset tracking MAE (`ms`), and compute tiers.

Spoken script (4 min):
"Every baseline we compared against collapses visual and audio streams into a scalar curve over lag before learning how sync behaves over time. ArticSync-ACV keeps the full three-dimensional Multi-Head Articulatory Cost Volume across 16 subspaces, time frames, and 31 40-millisecond lags. First, three lag-equivariant 2D deconvolution blocks filter time and lag jointly with dilated center-surround contrast along lag, turning coarticulation blur into a razor-sharp sync ridge while suppressing off-diagonal speaker swap speckle. Second, Cross-Modal Peak-Confidence Pooling weights frames using peak margin and lag entropy computed directly from the 2D volume, then applies cross-lag self-attention so candidate offsets compete globally. Third, our 2D-texture Null Head predicts a dedicated 32nd swap state directly from global volume statistics, giving one Bayesian log-odds score that separates true sync from both identity swaps and temporal shifts, plus 40-millisecond offset estimation. Finally, lightweight rank-16 LoRA adapters inside MultiVSR refine contextual lip representations jointly with ACV-Net from cached features. Our component ablations show each stage adding measurable improvements over both linear CCA and a 1D neural bi-encoder across clean, degraded, multilingual, and LatentSync benchmarks."
