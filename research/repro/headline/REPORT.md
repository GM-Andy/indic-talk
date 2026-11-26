# Reproduction: 577-clip headline (26 Nov 2026)

Independent re-analysis of `hpc_next/results_hpc/` (recovered in PR #5) with `repro_headline.py`, written from scratch (does not import `analysis_core`). Exclusions as in the study: ASD `not_talking` and face rate < 0.6 (27 clips). 577 clips kept: en 120, hi 120, zh 119, ja 118, ko 100. Cutoff = 10th percentile of English at the same version. CIs: 2,000 speaker bootstrap draws within language, seed 0. Full table: `headline.csv`.

## Rejection at the 10%-English cutoff, r100 (shift 0)

| Judge | ja | hi | ko | zh | ja gap (English SD) |
|---|---|---|---|---|---|
| SyncNet v2 | **66.1%** (47 to 87) | 15.0% | 20.0% | 19.3% | 1.69 (1.31 to 2.19) |
| StableSyncNet (public) | **18.6%** (9 to 32) | 20.0% | 8.0% | 12.6% | 0.68 (0.43 to 0.97) |
| StableSyncNet ja-fine-tuned | 26.3% (14 to 37) | 14.2% | 7.0% | 11.8% | 0.61 (0.31 to 0.96) |
| Synchformer (no zero-point fix) | 3.4% | 10.0% | 3.0% | 3.4% | 0.12 (-0.14 to 0.34) |

## Verdict
- **Reproduced:** SyncNet 66% and StableSyncNet 19% for Japanese. StableSyncNet gap 0.68 SD matches the reported 0.70.
- **Not matched exactly:** SyncNet gap is 1.69 SD here vs 1.47 in START_HERE; Synchformer 0.12 vs 0.19. Likely a different SD definition (pooled vs English-only) or version (r1null gives 1.60 / 0.14). Report the definition with every number.
- **New, important:** SyncNet's penalty is not only Japanese. Korean (0.86 SD) and Chinese (0.75 SD) are also well below English; Hindi least (0.38). Japanese is the extreme of a broader non-English effect.
- **Fine-tune test (one seed):** fine-tuning StableSyncNet on Japanese MultiTalk barely moves the Japanese gap (0.68 to 0.61, CIs overlap) and Japanese rejection does not fall. The English fine-tune control was trained (job 15421, checkpoint-3000) but its TalkVid scoring (job 15428) left no rows, so outcome A/B/C cannot be called yet. Provisional reading: training-language exposure is not the main cause.
- **Synchformer:** without the +0.2 s fix, Hindi scores above English (gap -0.56 SD). Its score is the probability of the target offset class, so it is dominated by the zero-point error. No Synchformer claim until the corrected rerun.

## Design flaw found in the shift rows
The ±2-frame `audio_shift` rows cannot test discrimination for SyncNet or StableSyncNet: LSE-C takes the best offset over ±15 frames, so a 2-frame shift moves the valley and leaves the score unchanged (mean contrast 0.000 to 0.009 in every language; the in-sync version scores highest only 19 to 38% of the time, at or below chance). "It is calibration, not timing" therefore rests only on offset accuracy. It needs swapped-audio negatives (audio from another clip of the same language), which no run has scored.

## Filter yield (Viva 2 SyncNet port, `team_per_clip.csv`, N/U clips removed; `filter_yield.txt`)
| Rule | en | ja | hi | ko | zh |
|---|---|---|---|---|---|
| LatentSync: drop LSE-C < 3 or abs(offset) > 6 | 12.8% | 21.3% | 5.8% | 6.4% | 8.0% |
| Confidence >= 4 (PVSync-style) | 18.8% | 51.2% | 8.3% | 11.9% | 12.8% |
Japanese is dropped 1.7x (LatentSync rule) to 2.7x (conf >= 4) as often as English. No CIs yet; ja has 73 speakers.
