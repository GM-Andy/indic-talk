# MultiTalk replication: results

Valid clips per language: en 150, ar 50, ca 50, hi 150, hr 43, ja 150, zh 150
Excluded or failed rows (track/error): 0

## R1 (primary): SyncNet FRR(ja) - max(FRR(zh), FRR(hi))
Point +0.220; one-sided 95% lower bound +0.060; bootstrap P(diff <= 0) = 0.0070.
Supported: yes. Japanese rank on SyncNet FRR among 7 languages: 1 (R5 predicts top 3).

## FRR at the 10%-English cutoff (95% CI)

| judge | en | ar | ca | hi | hr | ja | zh |
|---|---|---|---|---|---|---|---|
| syncnet_v2 | 10% (5% to 18%) | 14% (2% to 28%) | 10% (2% to 24%) | 35% (19% to 55%) | 30% (14% to 58%) | 57% (37% to 67%) | 35% (20% to 52%) |
| stable_syncnet | 10% (4% to 18%) | 4% (0% to 12%) | 4% (0% to 10%) | 15% (9% to 25%) | 14% (5% to 28%) | 6% (1% to 10%) | 3% (1% to 7%) |
| synchformer | 10% (4% to 17%) | 0% (0% to 0%) | 0% (0% to 0%) | 4% (1% to 7%) | 0% (0% to 0%) | 0% (0% to 0%) | 3% (1% to 9%) |
| synchformer_full | 10% (4% to 18%) | 0% (0% to 6%) | 0% (0% to 0%) | 7% (1% to 14%) | 0% (0% to 0%) | 1% (0% to 2%) | 1% (0% to 16%) |
| synchformer_p01 | 10% (4% to 18%) | 4% (0% to 22%) | 0% (0% to 10%) | 25% (9% to 48%) | 9% (2% to 21%) | 18% (11% to 41%) | 21% (8% to 52%) |
| synchformer_pmax | 10% (5% to 17%) | 6% (0% to 20%) | 4% (0% to 10%) | 31% (11% to 48%) | 9% (0% to 19%) | 24% (9% to 40%) | 30% (9% to 54%) |
| synchformer_full_pmax | 10% (4% to 18%) | 8% (2% to 16%) | 4% (0% to 10%) | 21% (14% to 32%) | 7% (2% to 19%) | 23% (14% to 34%) | 27% (19% to 37%) |

## R2: en minus ja gap in pooled z (95% CI)
- syncnet_v2: 1.07 SD (0.84 to 1.28)
- stable_syncnet: -0.07 SD (-0.27 to 0.15)
- synchformer: -0.42 SD (-0.63 to -0.22)
- synchformer_full: -0.50 SD (-0.71 to -0.29)
- synchformer_p01: 0.37 SD (0.15 to 0.60)
- synchformer_pmax: 0.40 SD (0.17 to 0.63)
- synchformer_full_pmax: 0.40 SD (0.19 to 0.61)
- SyncNet minus StableSyncNet: 1.13, one-sided lower bound 0.87
- StableSyncNet minus Synchformer: 0.36, one-sided lower bound 0.12
- Ordering supported: yes

## R3: SyncNet offset accuracy (|offset| <= 1 frame), ja minus en
ja 26.0%, en 44.0%; difference -18.0%, 90% CI -26.7% to -8.8%; equivalent within 10 points: no

## R4: AUC true vs swapped audio

| judge | en | ar | ca | hi | hr | ja | zh |
|---|---|---|---|---|---|---|---|
| syncnet_v2 | 1.00 | 1.00 | 1.00 | 0.94 | 1.00 | 1.00 | 0.98 |
| stable_syncnet | 0.80 | 0.90 | 0.85 | 0.77 | 0.82 | 0.85 | 0.92 |
| synchformer | 0.91 | 0.99 | 1.00 | 0.96 | 1.00 | 0.99 | 0.83 |
| synchformer_full | 0.90 | 0.99 | 1.00 | 0.93 | 1.00 | 0.99 | 0.85 |
| synchformer_p01 | 0.99 | 0.99 | 1.00 | 0.99 | 1.00 | 0.99 | 0.99 |
| synchformer_pmax | 0.87 | 0.97 | 0.95 | 0.78 | 0.89 | 0.85 | 0.84 |
| synchformer_full_pmax | 0.89 | 0.92 | 0.95 | 0.81 | 0.91 | 0.84 | 0.83 |

## R6: SyncNet z on within-language log lip speed (MediaPipe)
slope 0.86 SD per log unit (SE 0.08, p = 2.8e-26), n = 743 clips.
Median lip speed: en 0.90, ar 0.96, ca 0.86, hi 0.89, hr 0.68, ja 0.70, zh 0.69
