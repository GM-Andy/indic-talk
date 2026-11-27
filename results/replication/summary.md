# MultiTalk replication: results

Valid clips per language: en 150, ar 50, ca 50, cs 50, de 50, el 50, es 50, fr 50, hi 150, hr 50, it 50, ja 150, nl 50, pl 50, pt 42, ru 50, th 50, tr 50, uk 50, zh 150
Excluded or failed rows (track/error): 0

## R1 (primary): SyncNet FRR(ja) - max(FRR(zh), FRR(hi))
Point +0.220; one-sided 95% lower bound +0.057; bootstrap P(diff <= 0) = 0.0065.
Supported: yes. Japanese rank on SyncNet FRR among 20 languages: 1 (R5 predicts top 3).

## FRR at the 10%-English cutoff (95% CI)

| judge | en | ar | ca | cs | de | el | es | fr | hi | hr | it | ja | nl | pl | pt | ru | th | tr | uk | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| syncnet_v2 | 10% (4% to 18%) | 14% (2% to 28%) | 10% (2% to 22%) | 10% (2% to 28%) | 16% (2% to 26%) | 12% (2% to 32%) | 22% (10% to 44%) | 42% (24% to 60%) | 35% (19% to 54%) | 26% (12% to 54%) | 20% (4% to 32%) | 57% (36% to 66%) | 12% (4% to 30%) | 34% (8% to 50%) | 7% (0% to 19%) | 36% (20% to 52%) | 16% (6% to 30%) | 14% (4% to 28%) | 50% (32% to 76%) | 35% (20% to 51%) |
| stable_syncnet | 10% (4% to 17%) | 4% (0% to 12%) | 4% (0% to 10%) | 2% (0% to 6%) | 14% (4% to 24%) | 10% (2% to 24%) | 8% (0% to 20%) | 12% (4% to 28%) | 15% (9% to 24%) | 12% (4% to 24%) | 2% (0% to 6%) | 6% (2% to 10%) | 2% (0% to 10%) | 12% (2% to 22%) | 0% (0% to 5%) | 8% (0% to 16%) | 0% (0% to 0%) | 8% (2% to 18%) | 8% (2% to 20%) | 3% (1% to 7%) |
| synchformer | 10% (4% to 18%) | 0% (0% to 0%) | 0% (0% to 0%) | 0% (0% to 0%) | 0% (0% to 2%) | 2% (0% to 10%) | 2% (0% to 6%) | 4% (0% to 14%) | 4% (1% to 7%) | 0% (0% to 0%) | 6% (0% to 14%) | 0% (0% to 0%) | 0% (0% to 0%) | 0% (0% to 0%) | 2% (0% to 12%) | 2% (0% to 6%) | 0% (0% to 6%) | 2% (0% to 10%) | 10% (2% to 18%) | 3% (1% to 11%) |
| synchformer_full | 10% (5% to 18%) | 0% (0% to 8%) | 0% (0% to 0%) | 2% (0% to 6%) | 0% (0% to 0%) | 4% (0% to 14%) | 2% (0% to 6%) | 8% (0% to 16%) | 7% (1% to 15%) | 0% (0% to 0%) | 6% (0% to 14%) | 1% (0% to 2%) | 0% (0% to 0%) | 2% (0% to 6%) | 2% (0% to 14%) | 4% (0% to 10%) | 2% (0% to 6%) | 6% (0% to 14%) | 6% (0% to 18%) | 1% (0% to 17%) |
| synchformer_p01 | 10% (4% to 17%) | 4% (0% to 22%) | 0% (0% to 10%) | 10% (0% to 24%) | 10% (0% to 26%) | 8% (0% to 22%) | 12% (4% to 31%) | 14% (4% to 44%) | 25% (9% to 48%) | 10% (2% to 20%) | 6% (0% to 30%) | 18% (10% to 41%) | 6% (0% to 18%) | 10% (2% to 31%) | 19% (5% to 48%) | 6% (0% to 32%) | 10% (0% to 32%) | 10% (2% to 26%) | 20% (4% to 62%) | 21% (8% to 53%) |
| synchformer_pmax | 10% (4% to 17%) | 6% (0% to 20%) | 4% (0% to 12%) | 12% (2% to 24%) | 14% (2% to 26%) | 10% (0% to 24%) | 16% (4% to 31%) | 18% (4% to 44%) | 31% (11% to 48%) | 10% (2% to 18%) | 6% (0% to 32%) | 24% (9% to 41%) | 6% (0% to 19%) | 14% (4% to 33%) | 26% (7% to 50%) | 10% (0% to 34%) | 16% (2% to 36%) | 12% (2% to 26%) | 22% (6% to 60%) | 30% (10% to 53%) |
| synchformer_full_pmax | 10% (4% to 18%) | 8% (2% to 16%) | 4% (0% to 12%) | 4% (0% to 12%) | 8% (2% to 18%) | 4% (0% to 12%) | 16% (6% to 32%) | 14% (4% to 26%) | 21% (15% to 31%) | 8% (2% to 20%) | 6% (0% to 14%) | 23% (14% to 33%) | 8% (2% to 16%) | 10% (4% to 22%) | 17% (7% to 29%) | 14% (4% to 24%) | 10% (2% to 20%) | 8% (2% to 16%) | 14% (6% to 28%) | 27% (19% to 37%) |

## R2: en minus ja gap in pooled z (95% CI)
- syncnet_v2: 1.11 SD (0.88 to 1.34)
- stable_syncnet: -0.06 SD (-0.28 to 0.15)
- synchformer: -0.44 SD (-0.65 to -0.22)
- synchformer_full: -0.52 SD (-0.73 to -0.31)
- synchformer_p01: 0.40 SD (0.17 to 0.64)
- synchformer_pmax: 0.44 SD (0.19 to 0.67)
- synchformer_full_pmax: 0.44 SD (0.21 to 0.67)
- SyncNet minus StableSyncNet: 1.18, one-sided lower bound 0.91
- StableSyncNet minus Synchformer: 0.38, one-sided lower bound 0.11
- Ordering supported: yes

## R3: SyncNet offset accuracy (|offset| <= 1 frame), ja minus en
ja 26.0%, en 44.0%; difference -18.0%, 90% CI -26.8% to -9.1%; equivalent within 10 points: no

## R4: AUC true vs swapped audio

| judge | en | ar | ca | cs | de | el | es | fr | hi | hr | it | ja | nl | pl | pt | ru | th | tr | uk | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| syncnet_v2 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.99 | 0.94 | 1.00 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.98 |
| stable_syncnet | 0.80 | 0.90 | 0.85 | 0.94 | 0.85 | 0.82 | 0.80 | 0.75 | 0.77 | 0.82 | 0.92 | 0.85 | 0.87 | 0.80 | 0.89 | 0.80 | 0.92 | 0.85 | 0.83 | 0.92 |
| synchformer | 0.91 | 0.99 | 1.00 | 0.99 | 0.99 | 0.94 | 0.98 | 0.93 | 0.96 | 1.00 | 0.93 | 0.99 | 0.99 | 1.00 | 0.93 | 0.96 | 0.97 | 0.94 | 0.86 | 0.83 |
| synchformer_full | 0.90 | 0.99 | 1.00 | 0.99 | 0.98 | 0.93 | 0.98 | 0.90 | 0.93 | 1.00 | 0.94 | 0.99 | 0.99 | 0.99 | 0.94 | 0.95 | 0.98 | 0.94 | 0.85 | 0.85 |
| synchformer_p01 | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.99 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.98 | 0.99 | 0.99 |
| synchformer_pmax | 0.87 | 0.97 | 0.95 | 0.87 | 0.90 | 0.91 | 0.91 | 0.81 | 0.78 | 0.89 | 0.90 | 0.85 | 0.91 | 0.90 | 0.83 | 0.87 | 0.89 | 0.92 | 0.87 | 0.84 |
| synchformer_full_pmax | 0.89 | 0.92 | 0.95 | 0.94 | 0.91 | 0.94 | 0.88 | 0.91 | 0.81 | 0.92 | 0.92 | 0.84 | 0.92 | 0.91 | 0.80 | 0.85 | 0.92 | 0.92 | 0.89 | 0.83 |

## Holm across R1 to R3 (bootstrap p values; the smallest possible is 1/B)
- R1: p = 0.0065, Holm-adjusted 0.0195, reject at 0.05
- R2: p = 0.0120, Holm-adjusted 0.0240, reject at 0.05
- R3 (TOST): p = 0.9290, Holm-adjusted 0.9290, not rejected at 0.05

## R6: SyncNet z on within-language log lip speed (MediaPipe)
slope 0.95 SD per log unit (SE 0.06, p = 5.4e-53), n = 1391 clips.
Median lip speed: en 0.90, ar 0.96, ca 0.86, cs 0.72, de 0.74, el 0.87, es 0.99, fr 0.92, hi 0.89, hr 0.66, it 0.70, ja 0.70, nl 0.81, pl 0.65, pt 0.79, ru 0.75, th 0.92, tr 0.79, uk 0.56, zh 0.69
