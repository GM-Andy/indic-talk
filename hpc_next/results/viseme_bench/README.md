# Viseme-matched window test: first pass (exploratory)

Run 26 Nov 2026. Prereg: `PREREG_VISEME.md` (see its section 9 for every change). **Exploratory only:** 27 public clips, 9 Japanese speakers, a different sample from the 577-clip HPC run.

## Data and compute
- Clips: TalkVid-Bench language split from Hugging Face (`FreedomIntelligence/TalkVid`), 15 English (14 speakers) and 12 Japanese (9 speakers), about 5 s each. Languages come from TalkVid labels. 27 of 27 tracked, 0 failures.
- Second set (`../viseme_pilot8/`): the 8 en and ja clips of the Kaggle pilot dataset `anahadsingh3/indicsync-pilot-clips` (4 per language, 8 s each). Pooled result in `../viseme_pooled/`.
- Kaggle kernel `iztanmaymohan/indicsync-viseme-bench` (1 x T4): prep 414 s, viseme script 100 s. A CPU run of the same code gave the same windows and offsets for every clip (window depth r = 1.00), so the result does not depend on the device.
- Code: `hpc_next/kaggle/` (env setup, prep, kernel body) and `17_viseme_windows.sbatch` (unchanged except a `DEV` switch).

## Result
| Set | Clips kept (en / ja) | G0 raw gap (SD) | G1 content-matched | G2 + lip motion | Positive control (en) |
|---|---|---|---|---|---|
| Bench, pre-registered | 11 / 8 | +1.10 (+0.92 to +1.29) | +1.12 (+0.91 to +1.34) | +1.10 (+0.84 to +1.30) | +0.10 (-0.20 to +0.44) |
| Bench, gaps < 0.15 s held (post hoc) | 14 / 12 | see `sens_gap015/` | ratio 0.97 | | +0.19 (-0.06 to +0.45) |
| Bench, gaps < 0.3 s held (post hoc) | 15 / 12 | see `sens_gap030/` | ratio 0.98 | | +0.22 (-0.03 to +0.46) |
| Bench + pilot 8, pooled | 15 / 12 | +0.95 (+0.72 to +1.19) | +0.89 (+0.63 to +1.16) | +0.92 (+0.60 to +1.18) | +0.10 (-0.17 to +0.40) |

95% CIs from a speaker bootstrap (2,000 draws). Exact numbers in each `viseme_match.md`.

**Pre-registered verdict: inconclusive.** The positive control failed. In English, windows with lip contact do not score higher than other windows (CI includes 0 in every variant). By the rule in section 5 of the prereg, the content labels cannot be trusted, so G1 and G2 are not evidence for or against HV1 or HV2.

## What it does show
1. The clip-level gap is large on these public clips too: mean LSE-C 7.39 (en) vs 3.68 (ja). This matches the October pilot on the same clips (7.51 vs 3.84).
2. Matching on the current labels moves the gap by almost nothing (ratios 0.94 to 1.02), and the rolled-label negative control behaves the same way. That is what labels carrying no information look like, so it is not yet a "not content" result.
3. The likely reason is the aligner. MMS_FA letter spans average about 40 ms (real phones are about 80 to 100 ms). Labels sit on acoustic bursts, not on the silent lip closure before /p b m/. No Japanese window reaches 50% lip contact, so the Japanese aperture validity check cannot even be computed in the pre-registered set.

## Next
1. Replace MMS_FA with a phone aligner that models duration (Montreal Forced Aligner has English and Japanese models). Then check the positive control on these same 27 clips before anything else. CPU only, minutes.
2. Then rerun on the full en and ja TalkVid set (433 en, 124 ja). This needs `anahadsingh3/indicsync-talkvid-clips` shared with `iztanmaymohan`. The kernel already runs on Kaggle.
