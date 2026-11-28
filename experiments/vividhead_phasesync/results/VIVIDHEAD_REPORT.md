# VividHead 7-Language Experiment: PhaseSync-XAttn & Stacked E2E

- Runtime: 59.65 min
- Train (English only): 165 | Val (English): 30
- Held-out Test: {'ja': 119, 'en': 105, 'zh': 80, 'hi': 80, 'ko': 80, 'es': 75, 'fr': 30}
- Test English Ethnicity counts: {'White': 55, 'Asian': 50}

## 1. Visual DSR Across 7 Languages (Median)
| lang | v_static_norm | v_dyn_rms | v_dsr | a_dsr | roi_motion |
|---|---:|---:|---:|---:|---:|
| en | 2.5622 | 11.0051 | 4.3251 | 5.5035 | 0.0729 |
| es | 2.5037 | 10.7714 | 4.3540 | 5.1785 | 0.0997 |
| fr | 2.4522 | 10.5789 | 4.3497 | 4.7943 | 0.0476 |
| hi | 3.1781 | 10.5719 | 3.3540 | 4.5397 | 0.0673 |
| ja | 3.3444 | 9.8808 | 2.9938 | 5.0088 | 0.0780 |
| ko | 3.4938 | 10.6231 | 3.0491 | 4.9820 | 0.0621 |
| zh | 3.2090 | 10.5625 | 3.2380 | 4.5823 | 0.0617 |

## 2. Held-Out Results (All Trained Models Saw English Only)
| Method | ja FRR@10%en (95% CI) | en-ja Gap SD | ko/zh/hi/fr/es FRR | Asian-En FRR@W10 | en/ja Swap AUC | en/ja Offset ±1f | 0.5x Drop | ms/clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock SyncNet v2 (LSE-C) | 58.8% (40.3 to 78.6) | 1.427 | 18.8/31.2/31.2/26.7/28.0 | 26.0% | 0.994 / 1.0 | 67.6% / 72.3% | 0.658 | 318.42 |
| Delta-Cosine (Zero-Train) | 53.8% (24.2 to 66.4) | 1.047 | 11.2/27.5/26.2/23.3/20.0 | 22.0% | 0.987 / 1.0 | 68.6% / 73.1% | 0.23 | 318.92 |
| PhaseSync-Lite (3-seed) | 30.3% (17.0 to 49.0) | 0.689 | 15.0/17.5/18.8/26.7/20.0 | 16.0% | 0.997 / 0.998 | 74.3% / 57.1% | 0.21 | 325.87 |
| PhaseSync-XAttn (3-seed) | 37.8% (23.7 to 52.7) | 0.866 | 20.0/16.2/26.2/36.7/24.0 | 18.0% | 0.996 / 0.992 | 74.3% / 74.8% | 0.171 | 328.36 |
| E2E-AmpAtten + Delta-Cos (2-seed) | 34.5% (18.5 to 48.2) | 0.822 | 12.5/26.2/26.2/20.0/16.0 | 10.0% | 0.989 / 1.0 | 70.5% / 71.4% | 0.289 | 266.46 |
| Stacked E2E + PhaseSync-Lite (2-seed) | 30.3% (17.1 to 40.3) | 0.662 | 11.2/15.0/21.2/20.0/20.0 | 20.0% | 0.994 / 0.997 | 72.4% / 70.6% | 0.242 | 273.92 |
| Stacked E2E + PhaseSync-XAttn (2-seed) | 32.8% (20.7 to 51.3) | 0.876 | 10.0/18.8/22.5/23.3/24.0 | 24.0% | 0.997 / 0.992 | 70.5% / 75.6% | 0.219 | 276.4 |
