# Pilot: SyncNet v2 internals on 175 TalkVid clips (exploratory, 27 Nov 2026)

Everything here is a pilot. It is not the preregistered confirmatory run (that is `PREREG_INTERNALS.md` on the HPC, 577 clips). Sample: `pilot/sample_175.csv`. 80 English clips (80 speakers), 57 Japanese clips (15 speakers), 38 Korean clips (11 speakers). TalkVid-Bench plus TornadoLabs clips, S3FD crops, cloud CPU. Japanese has few speakers, so every CI is wide. CIs are speaker bootstrap within language, 1,000 draws. Gap = (English mean minus other mean) / English SD. Files: `pilot/internals_summary.json` (main run), `pilot/internals_summary_run1_ncc_allclips.json` (first run, used only for the `ncc` rows, see below), `pilot/internals_gain.csv`, `pilot/internals_clips_syncnet.csv`.

A bug found and fixed on the way: the first run applied each intervention to English clips too, which shrinks the English SD and hides the effect in SD units. The main run applies interventions to the non-English clips only and measures against raw English. The `ncc` rows are a different readout, not an intervention, so they come from the first run, where every clip is scored the same way.

## 1. What the score is made of (descriptive)
SyncNet's confidence depends on three things: how big the visual embedding movement is (sv), how big the audio one is (sa), and how well the two agree at the true lag (kappa). Log scale, English minus Japanese: confidence 0.71 [0.44, 1.15], visual size 0.17 [0.10, 0.25], audio size 0.10 [0.06, 0.15], agreement 0.40 [0.22, 0.70], normaliser D 0.23 [0.14, 0.33]. Japanese and Korean embeddings are also further apart on average (cosine between the visual and audio means 0.40 and 0.40 vs 0.67 English; static offset S 12.1 and 12.6 vs 5.0).
Mouth motion (MediaPipe lip speed) is 0.028 for Japanese, 0.029 Korean, 0.043 English (Japanese 0.65 of English).

## 2. Causal test: set one factor to the English level for Japanese clips
Share of the Japanese confidence gap (1.85 SD [1.29, 2.83] here) removed:
| Intervention | Share removed |
|---|---|
| visual size to English median | 11% [7, 15] |
| audio size to English median | 4% [2, 6] |
| both sizes | **18% [12, 24]** |
| remove static offset (centre) | 2% [1, 4] |
| static means set to English | 2% [1, 4] |
| control: random English-like visual gain | -1% [-2, 1] (passes, must be under 15%) |
| `ncc` readout (agreement only, energy-free) | 10% [-28, 27] (wide, first run) |
Plain reading: in SyncNet, making Japanese signals as large as English removes about a fifth of the gap. Offsets do nothing. About four fifths is in how well the two streams agree, and that cannot be fixed by rescaling. (The descriptive log split above gives energy a larger share than the causal test does because it is a first-order approximation.)

## 3. Mouth-motion dose response, pixel level (audio and timing untouched)
Gain alpha scales the fast part of mouth motion in the lower face. Mean SyncNet confidence:
| alpha | en | ja | ko |
|---|---|---|---|
| 0 (fast motion frozen) | 2.31 | 1.17 | 1.27 |
| 0.5 | 6.26 | 2.86 | 3.64 |
| 1.0 | 7.27 | 3.82 | 4.75 |
| 1.5 | 7.24 | 4.05 | 4.99 |
Freezing motion cuts confidence by about two thirds in every language (the manipulation works). Above 1.0 the curve is flat. Elasticity d log conf / d log alpha (0.5 to 1.5): en 0.15 [0.13, 0.17], ja 0.38 [0.27, 0.47], ko 0.33 [0.21, 0.40]. The preregistered prediction (>= 0.5) failed. Japanese sits on the steep part of a saturating curve, English on the plateau. Even at alpha 1.5 (more than enough to match the English lip speed, 1/0.65 = 1.53) Japanese reaches 4.05 vs 7.27: about 7% of the gap. This agrees with the 577-clip run, where the mouth-only warp moves the score 0.12 SD per unit log and a 1.32x speed-up moves it 1.94 SD. Amplitude barely matters; temporal rate does.

## 4. Where the evidence is lost (layerwise CCA, exploratory, tiny n)
Linear audio-visual evidence kappa_CCA, fit on English, evaluated on held-out speakers (27 Japanese clips, about 7 speakers). Random-init SyncNet and raw pixels sit at the floor 0.07 to 0.10, so those layers cannot show a difference.
| Layer | en | ja | ja / en |
|---|---|---|---|
| pixels vs MFCC | 0.100 | 0.089 | 0.89 |
| conv1 vs MFCC | 0.097 | 0.088 | 0.91 |
| conv stack (512-d) | 0.516 | 0.347 | **0.67** |
| final (1024-d) | 0.625 | 0.490 | 0.78 |
| random-init conv / final (control) | 0.075 / 0.073 | 0.070 / 0.069 | |
The drop appears between conv1 and the conv stack output. A Japanese-fit projection recovers 0.42 for Japanese at the conv stack (0.82 of the English level, against 0.67 with the English projection), so part of the loss is projection mismatch. The preregistered rule (ja-fit >= 0.80 and en-fit < 0.65) is missed narrowly on the second condition (0.67), so I do not claim it.

## 5. Side result worth following up
Same-language swap AUC (true audio vs another speaker's audio), Japanese: raw 0.930, both sizes normalised 0.957, `ncc` readout 0.970; Korean 0.974, 0.990, 0.996; English unchanged at 0.976. A readout that ignores per-clip signal size separates Japanese in-sync from swapped audio better at no cost to English. No CI on the AUC yet, 15 Japanese speakers.

## What this does and does not show
Shows (pilot): SyncNet's Japanese deficit is mostly in the agreement between its two streams, not in signal size or offsets; amplitude of mouth motion saturates and cannot close the gap; the linear evidence is already weaker at the conv stack.
Does not show: anything about StableSyncNet, Synchformer or AV-HuBERT (HPC arms); the speed route (only r100 in the pilot); anything about why agreement is weaker (data, kernel, or true visual evidence), which is what I5 plus the HPC CCA test.
