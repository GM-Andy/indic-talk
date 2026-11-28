# 1,000+ Clip Scale-Up: AmpAtten + PitchAug, PhaseSync-XAttn, and Cross-Dataset

- Combined English training pool: 955 clips (VividHead 955 + TalkVid 0). Zero non-English training clips.
- Runtime: 188.31 min. CIs: 95% speaker-clustered bootstrap (1,000 resamples).

| Eval | Method | ja FRR@10%en (95% CI) | en-ja Gap SD | en/ja Swap AUC | ja FRR@1%FAR | 0.5x Drop |
|---|---|---:|---:|---:|---:|---:|
| VividHead | Stock SyncNet v2 (LSE-C) | 82.5% (57.9 to 93.6) | 1.87 (1.41 to 2.48) | 0.996/1.0 | 0.0% | 0.756 |
| VividHead | Delta-Cosine (Zero-Train) | 72.5% (50.0 to 88.4) | 1.67 (1.13 to 2.49) | 0.996/1.0 | 0.0% | 0.254 |
| VividHead | PhaseSync-Lite (VH 900+ en, 3s) | 57.5% (40.5 to 76.9) | 1.48 (1.04 to 2.03) | 0.999/0.999 | 10.0% | 0.226 |
| VividHead | PhaseSync-XAttn (VH 900+ en, 3s) | 70.0% (38.9 to 83.0) | 1.52 (1.11 to 2.07) | 0.999/0.993 | 20.0% | 0.136 |
| VividHead | E2E-AmpAtten (1000+ en) + Delta-Cos | 70.0% (45.4 to 86.2) | 1.61 (1.14 to 2.25) | 0.999/0.999 | 5.0% | 0.249 |
| VividHead | E2E-AmpAtten (1000+ en) + PhaseSync-Lite | 62.5% (42.9 to 83.3) | 1.67 (1.23 to 2.27) | 1.0/0.999 | 10.0% | 0.24 |
| VividHead | E2E-AmpAtten (1000+ en) + PhaseSync-XAttn | 65.0% (48.3 to 85.4) | 1.63 (1.27 to 2.06) | 1.0/0.997 | 30.0% | 0.165 |
| VividHead | E2E-AmpAtten+PitchAug (1000+ en) + Delta-Cos | 72.5% (50.0 to 89.7) | 1.71 (1.19 to 2.46) | 0.998/0.999 | 2.5% | 0.269 |
| VividHead | E2E-AmpAtten+PitchAug (1000+ en) + PhaseSync-Lite | 50.0% (35.5 to 75.6) | 1.58 (1.14 to 2.18) | 0.999/1.0 | 12.5% | 0.251 |
| VividHead | E2E-AmpAtten+PitchAug (1000+ en) + PhaseSync-XAttn | 57.5% (41.6 to 86.0) | 1.55 (1.13 to 2.09) | 0.999/0.999 | 10.0% | 0.225 |
