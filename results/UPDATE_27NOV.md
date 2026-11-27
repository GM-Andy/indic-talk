# New results, 21 to 27 Nov 2026

One page on what landed since the 21 Nov handoff. All runs are merged into `causal-study`
(8 thread branches, 27 Nov). Numbers are copied from the source files named in each section,
or recomputed here where marked. CIs are 95%, speaker or video clustered bootstrap.
"Rejection" means: below the cutoff that rejects 10% of English in-sync clips.

## The short version

1. **The SyncNet Japanese penalty replicates on two more datasets**, but it is not unique to
   Japanese. MultiTalk: ja 57% rejected (zh 35%, hi 35%). VoxBlink2: ja 40% (ko 37%, zh 20%).
2. **Training language is a cause, shown by a clean swap.** AV-HuBERT trained on English rejects
   92% of Japanese. The same model trained on Japanese rejects 12%. The en minus ja gap flips
   from +1.87 SD to -0.68 SD. Discrimination (swap AUC) is the same for both, so this is
   calibration, not lost evidence.
3. **Mouth amplitude barely matters; speech rate does.** The fixed mouth warp raises scores, but
   it removes only 4% (SyncNet) to 7% (StableSyncNet) of the Japanese excess. Speeding up
   removes 45%.
4. **The StableSyncNet penalty is fragile.** Present on TalkVid (0.68 SD) and VoxBlink2
   (0.47 SD), absent on MultiTalk (-0.06 SD).
5. **"Timing is fine" holds on TalkVid but failed on MultiTalk** (offset accuracy ja 26% vs
   en 44%). The claim needs to be stated per dataset.
6. **Our fine-tune test is not finished.** ja-FT barely moves the gap. en-FT was trained but
   never scored, so outcome A, B or C cannot be called.

## 1. MultiTalk replication (preregistered, 1,756 clips, 20 languages)
Source: `results/RESULTS_LATEST.md`, `results/replication/summary.md`.

| | en | ja | zh | hi |
|---|---|---|---|---|
| SyncNet rejection | 10% | 57% (36 to 66) | 35% (20 to 51) | 35% (19 to 54) |

- R1 supported: ja exceeds max(zh, hi) by 22 points (Holm p = 0.020).
- R5: ja ranks 1 of 20 languages, but Ukrainian (50%), French (42%), Russian, Hindi and Chinese
  (35 to 36%) have overlapping CIs.
- R2: SyncNet gap 1.11 SD replicates. StableSyncNet -0.06 SD and Synchformer -0.44 SD do not.
- R3 failed: offset accuracy ja 26% vs en 44% (TOST p = 0.93).
- R4: swap AUC intact (SyncNet 0.98 to 1.00 in every language but hi, 0.94).
- R6: within each language, SyncNet z rises 0.95 SD per log unit of lip speed (p = 5e-53).
  Lip speed alone does not explain the language ranking (hi has en-like speed and 35% rejection).

## 2. Eleven judges on the same 577 TalkVid clips
Source: `hpc_next/results_hpc/JUDGES_EXTRA.md`. Version r100, shift 0.

| Judge | ja rejection | ja excess over en (points) | en minus ja gap (SD) |
|---|---|---|---|
| SyncNet v2 | 66% | +48 (34 to 60) | 1.48 |
| AV-HuBERT base, English | 92% | +34 (20 to 47) | 1.87 |
| AV-HuBERT base, VoxCeleb (multilingual) | 98% | +26 (15 to 43) | 2.04 |
| AV-HuBERT large, VSR | 95% | +24 (15 to 39) | 1.92 |
| AV-HuBERT base, **Japanese** | 12% | +6 (-1 to 13) | **-0.68** |
| StableSyncNet | 19% | +5 (-6 to 14) | 0.70 |
| Wav2Lip expert | 17% | +3 (-5 to 12) | 0.27 |
| Synchformer (LRS3) | 3% | -2 (-8 to 2) | 0.11 |
| Synchformer (AudioSet) | 13% | -1 (-9 to 9) | 0.28 |

- Training on Japanese moves d_ja (ja vs hi, ko, zh) by +1.04 SD (0.78 to 1.33) against the
  same English model. Multilingual VoxCeleb pretraining moves it by -0.03 SD (no help).
- All eleven judges pass the validity gate (they track a ±2 frame shift), so these are real
  scores, not broken runs.
- VoxBlink2 split A (exploratory, about 750 clips, 510 speakers;
  `research/backlog/results/vb2_splitA_shards345*/`) shows the same AV-HuBERT pattern
  (English-trained 91% ja rejection, Japanese-trained 8%), with equal swap AUC (0.987 vs 0.988).

## 3. Mouth-amplitude warp, H3 (triangle-free re-render, recomputed here)
Recomputed with `hpc_next/05_analyse.py` on the merged `results_hpc/` (41,538 rows, 577 clips).
Manipulation check from `results_hpc/manip_check.csv` (120 clips per version).

| | Nominal | Achieved lip opening | Achieved speed |
|---|---|---|---|
| k070 | 0.70x | 0.90x | |
| k140 | 1.40x | 1.13x | |
| r076 / r132 | | | 0.76x / 1.32x (exact, video and audio) |

- Scores rise with the warp: SyncNet +0.18 SD per log lip speed (0.14 to 0.22, p = 3e-23),
  StableSyncNet +0.19 (0.15 to 0.22). Synchformer does not move (-0.12, p = 0.25).
- Share of the Japanese excess removed by k140: SyncNet 4%, StableSyncNet 7%. Speed-up: 45%.
- The internals pilot agrees (`research/internals/PILOT.md`, 175 clips): confidence saturates
  in mouth-motion gain; even a 1.5x gain closes only about 7% of the ja gap.
- Caveat: the warp reaches only 1.13x, so a larger warp could do more. The flat pilot curve
  above 1.0x suggests it would not.

## 4. Synchformer checks
- The +0.2 s zero-point lean is in the official pipeline on its own LRS3 clip, not in our
  preprocessing (`hpc_next/results/synch_zero_point_lrs3.md`, one clip).
- Offset accuracy at true offset 0 on TalkVid (D0, `research/backlog/results/d0_full/`):
  en 75%, **ja 76%**, zh 66%, ko 62%, hi 57%. Japanese timing is as good as English.
- Its p(offset 0) score separates true from swapped audio poorly on TalkVid (swap AUC
  en 0.62, ja 0.68; `results/hpcq_collect6/swap-neg-tv/`). Do not use it as a filter score.

## 5. Ruled out or small
- **BGR vs RGB input** changes every gap by at most 0.06 SD (`research/backlog/results/bgr_full/`).
- **StableSyncNet discrimination** on TalkVid swapped audio: ja 0.965 vs en 0.978 AUC, CIs overlap.

## 6. Fixes (exploratory)
Source: `fix/RESULTS.md` (652-clip pilot) and HPC rerun `results/hpcq_collect6/zfix-d/` (485 clips).
- Cohort plus curve normalisation of SyncNet confidence cuts ja rejection from 39% to 12% and
  the en minus ja gap from 1.14 to 0.17 SD on the HPC rerun, at a small swap AUC cost
  (0.972 to 0.966). The pilot warns that curve normalisation partly works by accepting swapped
  audio. Check false accepts at a fixed rate before trusting it.
- Trained heads on frozen SyncNet features keep the full lip-motion slope (F4 fails).
- Note: LSE-C ja rejection is 39% in this extractor vs 66% in the main pipeline. Different crops.

## 7. Fine-tune test (incomplete)
Source: `research/repro/headline/REPORT.md`. StableSyncNet, 3,000 steps, one seed.
- ja-FT: ja gap 0.68 to 0.61 SD (CIs overlap); ja rejection 19% to 26%. No clear effect.
- en-FT: trained (job 15421) but its scoring job left no rows. **Rescore before calling A/B/C.**

## 8. Not usable yet
- **HPC MultiTalk arm** (`results/hpcq_collect6/rep-judges-mt/`, older 127-clip sample, checked
  here): swap AUCs are 0.40 to 0.70, against 0.98 to 1.00 in the Kaggle arm on the same dataset.
  Synchformer AUC is below 0.5. This points to a pairing or loading bug, not a finding. Debug
  before using its rejection rates (SyncNet ja 28%).

## What this changes
The story moves from "Japanese lips move slowly" to **"judges trained on English speech are
miscalibrated on languages that look different, and speech rate is one visible part of it"**.
The AV-HuBERT language swap is the cleanest causal evidence so far. Next steps, in order:
1. Score en-FT and add a second seed, so the StableSyncNet fine-tune can be read.
2. Debug the HPC MultiTalk arm.
3. Run the fix at matched false accepts on MultiTalk and VoxBlink2.
4. Confirmatory runs: VoxBlink2 split B and the internals prereg on all 577 clips.
