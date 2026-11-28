# Diagnostic Findings & Honest Ablations (28 Nov 2026)

Branch: `exp/phasesync-talkvid-vividhead`.
Designed to complement (zero overlap with) Tanmay's branches (`claude/swarm-2026-11-28`, `claude/project-thread-xksqrg`, `claude/project-thread-988974`).
All CIs are 95% speaker-clustered bootstrap (1,000 resamples). All trained arms saw English clips only.

## Executive Summary (5 Conclusive Findings for Monday + Interspeech 2027)

1. **Synchformer's "last layer" does NOT fix the Japanese gap; it doubles it in logit space and hides it behind softmax saturation (`experiments/synchformer_mech/`).**
   - On `synch_lrs3` (577 clean clips, parity `max_abs_diff = 0.012`), Block 2 (`B1_mlp`) has raw logit margin `2.86` (en) vs `2.05` (ja), gap `+0.83 SD`.
   - Block 3 (`B2_attn + B2_mlp`) inflates logit magnitudes **5.8x** to `16.77` (en) vs `12.54` (ja), **doubling** the raw logit gap to **`+1.78 SD [1.28, 2.50]`** (`ja FRR@10%en = 58.5%`, identical to SyncNet v2; clean Swap AUC `0.991` en vs `0.869` ja; **`ja FRR@1%FAR = 58.5%`**).
   - Because both `16.77` and `12.54` saturate `softmax` near `1.0`, probability space hides the gap (`gap(p_near) = +0.44 SD` at `T=1.0`). De-saturating the same frozen logits with temperature `T=4.0` immediately exposes **`+1.22 SD [0.79, 2.06]`** (`gap(p_peak) = +1.43 SD`).
   - Head-by-head ablation (`h = 0..7` in Block 3) leaves `gap(margin) = 1.69 to 1.79 SD`: there is no single "fairness head".
   - **Why this explains Tanmay's CRF-40 result:** Japanese sits `1.78 SD` closer to the softmax cliff. Mild compression drops margins enough to push Japanese off the cliff while English stays saturated.

2. **Non-speech AudioSet pretraining (`synch_audioset`) cuts Synchformer's Japanese `FRR@1%FAR` 14x (`58.5% -> 4.2%`) with zero Japanese training data (`experiments/synchformer_mech/`).**
   - `synch_audioset` (24-01-04T16-39-21, trained on non-speech AV events, parity `0.005`) cuts the raw logit gap from `+1.78 SD` -> **`+1.01 SD [0.71, 1.45]`**, lifts Japanese Swap AUC from `0.869` -> **`0.973`** (`en = 1.000`), and drops `ja FRR@1%FAR` from **`58.5%` -> `4.2%`**.
   - **Decomposition:** Removing English speech training removes `0.77 SD` of language familiarity bias and fixes swapped-audio discrimination. The remaining `+1.01 SD` in a completely non-speech model is the physical articulatory-energy floor.

3. **`Wav2Lip Expert` (0.2s) only looked "fair" because it barely discriminates real from swapped audio on wild video (`experiments/vividhead_diag/`).**
   - On 460 VividHead clips (7 languages: `en, ja, ko, zh, hi, fr, es`, including 60 Asian-English + 60 White-English ethnicity controls, zero TalkVid):
     - `Wav2Lip Expert [Clean]`: `ja FRR@10%en = 9.0%`, `gap = 0.24 SD` — looks fair, **but Swap AUC is only `0.685 / 0.702` (`ja FRR@1%FAR = 86.0%`)**, collapsing to **`0.601 / 0.548` (`98.0%` FAR1)** under CRF-38 compression.
     - `Stock SyncNet v2` on the same 460 VividHead clips: `ja FRR = 69.0%`, `gap = 1.54 SD [1.21, 1.98]`, while **Asian-English at White-English 10% bar is `8.3%`** (exact parity, ruling out Asian face geometry).
     - **Bonus win under compression:** On SyncNet under **CRF-38**, zero-training `Delta-Cosine` lifts `ja Swap AUC` from `0.954 -> 0.988` and cuts **`ja FRR@1%FAR` nearly 4x (`38.0% -> 10.0%`)** by removing compression-induced static bias.

4. **Honest negative: `Delta-Cosine` and `PhaseSync-Lite` fail on AV-HuBERT, proving two distinct bias mechanisms (`experiments/avhubert_phasesync/`).**
   - On PR #13's 577 clean TalkVid clips (5-fold speaker-disjoint CV x 3 seeds, English-only):
     - `avh_base_en`: Stock `95.8%` (`1.93 SD`) -> `Delta-Cosine` `87.3%` (`1.87 SD`) -> `PhaseSync-Lite` `74.6%` (`1.85 SD [1.42, 2.55]`). Same null result on `avh_base_vox` (`2.25 -> 1.92 SD`) and `avh_large_vsr` (`2.15 -> 2.05 SD`). Layer 8 is slightly less biased (`1.58 SD`), still far from fair.
   - **Mechanism:** Unlike SyncNet (where Audio DSR is normal `4.76` and only Visual DSR collapses `4.15 -> 3.12`), in AV-HuBERT **both Visual and Audio DSR collapse** in Japanese (`avh_base_en`: `v_dsr 3.95 -> 2.81`, `a_dsr 4.51 -> 2.89`; `avh_large_vsr`: `3.40 -> 1.07` and `3.51 -> 2.03`) and **both flip in `avh_base_ja`** (`1.99 -> 2.28`, `2.77 -> 3.30`). Amplitude normalization cannot fix a phonetic-unit familiarity prior.

5. **Three honest negatives on cheap shortcuts (ruling out dead ends cleanly):**
   - **Zero-ML physical `EK-Sync`** (speech-band Hilbert envelope vs mouth-ROI motion cross-correlation, `experiments/vividhead_diag/`): `Swap AUC = 0.500 / 0.526` (chance; raw pixel-diff is swamped by head motion/lighting).
   - **Post-hoc matched-filter `PSR` / `z_peak` / `kurtosis` on Synchformer logits:** Lowers `ja FRR@10%en` (`36.4% -> 23.7%`) **but blows up `ja FRR@1%FAR` from `4.2% -> 33.1%`** by amplifying noisy swapped-audio spikes.
   - **Soft-logit distillation (`AudioSet-KD` / `LRS3-KD`) onto frozen SyncNet features (`experiments/audioset_kd/`):** Neither beats hard-label `PhaseSync-Lite` (`FAR1 ja`: Hard `9.3%`, AudioSet-KD `13.6%`, LRS3-KD `21.2%`). `Synchformer-AudioSet`'s advantage lives in its **non-speech front-end representations**, not in soft offset labels on English speech.

## Implications for Next Step (VividHead + MultiTalk)
Because `Synchformer-AudioSet`'s 14x FAR1 advantage lives in **non-speech audio-visual front-end pretraining** (and cannot be faked by post-hoc PSR, Wav2Lip, zero-ML pixel envelopes, or frozen-SyncNet logit distillation), the genuine frontier fix to test next (on VividHead + MultiTalk once shared) is:
- **Lightweight Non-Speech / Onset-Pretrained Front-End (1% Synchformer cost):** Train a small SyncNet-speed 3D/2D encoder directly on **non-speech physical AV events (AudioSet / VGGSound)** or **feature-level distillation of `Synchformer-AudioSet`'s frozen `(V, A)` tokens** (not its 7-bin logits!), evaluated on VividHead (7 langs + ethnicity + CRF-38) and MultiTalk (20 langs).

## Artifact Index (For Team & Other Agents)
- `experiments/synchformer_mech/results/`: `SYNCH_MECH_REPORT.md`, `synch_mech_layers.csv`, `synch_mech_temps.csv`, `synch_mech_figures.png`
- `experiments/vividhead_diag/results/`: `VIVIDHEAD_DIAG_REPORT.md`, `vividhead_diag_results.csv`, `vividhead_w2l_dsr.csv`
- `experiments/avhubert_phasesync/results/`: `AVHUBERT_REPORT.md`, `avhubert_results_table.csv`, `avhubert_layer_dsr.csv`, `avhubert_figures.png`
- `experiments/audioset_kd/results/`: `AUDIOSET_KD_REPORT.md`, `audioset_kd_results.csv`
- Active background run (zero HPC quota): Kaggle GPU `anahadsingh3/indicsync-pitch-ampatten-scale` (1,000+ VividHead English clips, `AmpAtten + PitchAug`, `PhaseSync-XAttn`).
