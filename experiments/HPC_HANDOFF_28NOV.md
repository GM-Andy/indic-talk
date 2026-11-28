# HPC + Kaggle Parallel Handoff (28 Nov 2026)

This file transfers full context from the local Windows + Kaggle session (26 to 28 Nov 2026) to the Antigravity agent running directly on Plaksha HPC (`master1`, `anahad.singh.ug24@10.1.45.201`).

## 1. Read First
- Single source of truth for team state: `START_HERE.md` (branch `causal-study`).
- Plain-English walkthrough of our track: `docs/PHASESYNC_TEAM_EXPLAINER.md`.
- Full 20-slide visual deck: `docs/PHASESYNC_COMPLETE_20SLIDE_DECK.pdf`.

## 2. What Is Already Done (Do NOT Repeat)
We completed two independent Kaggle GPU experiments (strict English-only training, zero non-English training clips, 1,000 bootstrap resamples, Swap AUC + 1% FAR + 0.5x gentle-lip stress tests):

1. **TalkVid (5 languages, 397 held-out speaker-disjoint clips, 71 ja speakers):**
   - Notebook: `anahadsingh3/indicsync-diffnorm-syncnet-and-phasesync-lite` (v2, 125.2 min).
   - Results: `experiments/diffnorm_phasesync/results/REPORT.md` & `results_summary.json`.
   - **Visual DSR collapse:** `en 4.17` vs `ja 2.65` (-36.6%), Audio DSR normal (`4.92`).
   - **Zero-training `Delta-Cosine`:** `ja FRR 77.1% -> 61.0%`, `0.5x` amplitude drop `0.659 -> 0.252 SD` (-62%).
   - **`PhaseSync-Lite` (3 seeds, 0.45M params, +8 ms/clip):** `ja FRR 77.1% -> 38.1%` (CI `18.3 to 53.7`), `ko/zh 27.7%/24.6% -> 9.2%/9.2%`, `en-ja gap 1.755 -> 0.914 SD`, `en/ja Swap AUC 0.989/0.976`.
   - **Honest negative ablation:** `DiffNorm-Only` (without `AmpAtten`) gave 0% gain (`62.7%` vs `62.7%` Vanilla-E2E). `DiffNorm + AmpAtten` gave `56.8%` ja FRR and `0.987` ja AUC, still behind `PhaseSync-Lite` on fairness and speed.

2. **VividHead (`Soul-AILab/VividHead`, 7 languages, 569 held-out clips, streamed directly from HuggingFace):**
   - Notebook: `anahadsingh3/indicsync-vividhead-phasesync` (v1, 59.65 min).
   - Results: `experiments/vividhead_phasesync/results/VIVIDHEAD_REPORT.md` & `vividhead_summary.json`.
   - **Ethnicity vs Language proof:** Asian speaking English has Visual DSR **`4.54`** (> White English **`4.19`**), whereas Japanese drops to **`2.99`** (KO `3.05`, ZH `3.24`, HI `3.35`, ES/FR `4.35`). Collapse is language articulation, not Asian face geometry.
   - **`Stacked E2E-AmpAtten + PhaseSync-Lite` (2 seeds, 274 ms/clip):** `ja FRR 58.8% -> 30.3%` (CI `17.1 to 40.3`), `en-ja gap 1.427 -> 0.662 SD` (CI `0.39 to 1.00`, completely non-overlapping with Stock `1.09 to 1.94`), drops all 6 non-English languages (`ko 11.2%`, `zh 15.0%`, `hi 21.2%`, `fr 20.0%`, `es 20.0%`), `en/ja Swap AUC 0.994/0.997`, recovers `ja` timing (`70.6%`).
   - **`E2E-AmpAtten + Delta-Cos` (0 extra layers, 266 ms/clip):** `ja FRR 34.5%`, **Asian-English parity `26.0% -> 10.0%`**, `1.000` ja AUC, `4.2%` ja FRR@1%FAR.
   - **Honest negative ablation:** `PhaseSync-XAttn` (2-layer 1D Transformer + Salience Gate) got best `0.5x` invariance (`0.171 SD`) and `ja` timing (`75.6%`) but overfit the tail on 165 English clips (`ja FRR@1%FAR 15.1% to 21.8%`).

## 3. Team PRs Already Open on GitHub (Do NOT Duplicate)
- **PR #10:** Cohort Z-norm & 9-frame frozen heads (our `PhaseSync-Lite` beat PR #10's frozen-head ceiling).
- **PR #11:** MultiTalk 20-language replication (1,756 clips; SyncNet ja 57%, #1 of 20).
- **PR #12:** VoxBlink2 split A shards 3-5 (753 clips; Korean 37% ≈ Japanese 40%).
- **PR #13:** 6 extra judges on 577 TalkVid clips (AV-HuBERT English rejects 92 to 95% ja; AV-HuBERT Japanese shifts +1.04 SD; Wav2Lip and Synchformer AS show no penalty).

## 4. Highest-Value Next Experiments (Parallelize HPC RTX + Kaggle T4!)
**HPC rules (START_HERE.md Section 6):** Use `rtx` partition (`--gres=gpu:1g.24gb:1`, or `2g.48gb:1` only if needed), NEVER use `h200`. Match `--account` and `--qos` (`general` max 12 h preemptible -> checkpoint; `course` max 4 h, 30 GPU-h/mo). Always check `sreport` quota first and smoke-test on 3 clips!

1. **HPC Job 1 (Highest Impact: Closing the Remaining 30% Gap):**
   - **Audio-Pitch + Visual-`AmpAtten` Joint English-Only Training** (builds directly on the team's Slide 20 finding that lowering audio pitch by 4 semitones cuts SyncNet's Japanese gap by `-0.48 SD`!).
   - Scale English training from 165 clips -> **1,000+ VividHead/TalkVid English clips** (fast on RTX 6000 24 GB!), train `E2E-(AmpAtten + PitchAug) + PhaseSync-Lite` (3 seeds) and test whether combining visual gentle-lip + audio pitch augmentation pushes Japanese FRR below **20%** zero-shot!
2. **HPC Job 2 (Cross-Dataset Zero-Shot Generalization):**
   - Train `PhaseSync-Lite` / `Stacked E2E` on **VividHead English** and evaluate **zero-shot on TalkVid 577 clips AND MultiTalk (20 languages)** (and vice versa: train on TalkVid, test on VividHead) to prove domain-independent generalization for Interspeech 2027.
3. **HPC Job 3 (Re-test `PhaseSync-XAttn` at Scale):**
   - With 1,000+ English training clips on RTX 6000 (instead of 165 on T4), test whether `PhaseSync-XAttn` stops overfitting the 1%-FAR tail and beats `PhaseSync-Lite`.
4. **Kaggle Parallel Track (Zero HPC Quota Cost!):**
   - Use `~/.kaggle/kaggle.json` (`anahadsingh3`) to run lightweight 2x T4 ablations in parallel (e.g., applying `Delta-Cosine` and `PhaseSync-Lite` on **AV-HuBERT Base English** from PR #13 to see if our temporal normalization fix also rescues AV-HuBERT's 92% Japanese rejection!).

## 5. Strict Rules
- Never print, store, or commit passwords, tokens, keys, videos, audio, crops, or model weights.
- Report all numbers with 95% speaker-clustered bootstrap CIs, including negative/null results.
- Plain English, short sentences, no em dashes.
