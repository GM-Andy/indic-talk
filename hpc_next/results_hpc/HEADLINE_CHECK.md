# Headline check on the recovered 577-clip run (26 Nov 2026)

Re-derived on CPU in the cloud from `results_hpc/judges.csv` as committed in PR #5 (commit 12280f6). Command:
`python hpc_next/05_analyse.py --results <copy of results_hpc> --table team_per_clip_hpc.csv` (about 2 min). Nothing was rescored.

## Verdict
**The headlines hold.** The undocumented "filter" is just the pre-registered exclusions in `analysis_core.prep()`. The "20,766 rows" in START_HERE counts one half of the scored rows: the rate (T1) arm only.

## What is in judges.csv
- 59,805 rows. 604 clips (11 of the 615 sampled clips are missing, see below), 8 versions, 3 audio shifts, 3 judges. That gives 43,488 distinct keys `(uid, version, audio_shift, judge)`.
- 43,197 rows have a score. No scored key appears twice.
- 16,608 rows have no score:
  - 15,993 SyncNet v2 rows: `ModuleNotFoundError: SyncNetInstance`. **Every one of these keys was rescored later** and has a scored row in the same file. They are stale first-attempt rows.
  - 510 Synchformer rows (240 keys): `AssertionError`, audio shorter than the 5.0 s Synchformer needs.
  - 105 StableSyncNet rows (51 keys): "no score".

## The filter, exactly (`analysis_core.prep`)
1. Keep rows with a numeric `score`. 43,197 rows.
2. Drop clips that TalkNet-ASD labels `not_talking` in `asd.csv`. That is 21 clips.
3. Drop clips with `face_rate < 0.6` in `preprocess.csv`. That is 11 clips.
4. Steps 2 and 3 together drop 27 clips. 604 - 27 = **577 clips, 419 speakers, 41,538 rows.**

Of those rows, 20,766 are T1 (rate versions r076, r100, r132, r1null) and 20,772 are T2 (amplitude versions k*). **20,766 is the T1 count.** No step selects it, and no headline uses only T1 except where the item says so. START_HERE should say "41,538 scored judge rows (20,766 rate, 20,772 amplitude)".

Each headline also takes its own slice, as the code does it:
- Rejection table: version `r100`, `audio_shift == 0`, one row per clip. Threshold = 10th percentile of English.
- AF (H2) and the gap order (H5): version `r1null`, **all three shifts pooled**. `z` is standardised per judge over all rows.

## Headlines, quoted vs re-derived
| Headline (START_HERE) | Quoted | Re-derived | Holds |
|---|---|---|---|
| SyncNet v2 ja rejection at 10% en cutoff | 66% (cutoff LSE-C 4.57) | 66.1% (cutoff 4.57); hi 15%, ko 20%, zh 19% | yes |
| StableSyncNet ja rejection, same rule | 19% | 18.6%; hi 20% | yes |
| H2 AF, ja sped up 1.32x (SyncNet) | 0.45 (19% to 79%) | 0.450 (0.193 to 0.786), mirror control 0.027 (-0.065 to 0.059) | yes |
| H5 gap, SyncNet / Stable / Synchformer | 1.47 / 0.70 / 0.19 SD | 1.440 / 0.682 / 0.188 SD, ordering bootstrap p = 0 | yes, the quoted numbers are slightly off |

The quoted H5 numbers are 0.01 to 0.03 SD higher. That is probably an earlier, partly written judges.csv [estimate]. Use the re-derived numbers.

## Sensitivity (for the paper, not a correction)
- Rejection on `r1null` instead of `r100` (shift 0): SyncNet ja 62.7%, StableSyncNet ja 16.9%. Same picture.
- **The Synchformer gap depends on pooling the shifts.** On `r1null` at shift 0 it is 0.111 SD (0.104 on `r100`), not 0.188. SyncNet (1.441) and StableSyncNet (0.680) do not change. H5 claims about Synchformer should state which slice they use.

## What needs rescoring
`rescore_needed.csv` lists every gap in the analysed set:
- **Nothing needs rescoring on the HPC.** All failed SyncNet rows already have a rescored row.
- 6 Synchformer keys (2 clips, `en_00531` and `en_00575`, version `r132`, 3 shifts) cannot be scored. Speeding them up leaves under 5.0 s of audio. This is a design limit, not a failure. Report it as missing.
- The 240 other Synchformer keys and all 51 StableSyncNet keys belong to the 27 excluded clips.
- 11 sampled clips were never judged, because their YouTube download failed (`logs/01_download_retry.log`). They are en_00981; hi_00006, hi_00186, hi_00228, hi_00287; ja_01347, ja_01401, ja_01407; ko_01440, ko_01462, ko_01517. The HPC cannot fix this. It needs a re-download from a network YouTube does not block, then preprocessing, interventions and judges.
