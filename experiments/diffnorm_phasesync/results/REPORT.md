# DiffNorm-SyncNet & PhaseSync-Lite Results (Kaggle GPU Run)

- Total runtime: 125.2 min
- Train (English only): 170 clips | Val (English): 29 clips
- Held-out Test (speaker-disjoint): {'ja': 118, 'en': 84, 'hi': 65, 'ko': 65, 'zh': 65}

## 1. Dynamic-to-Static Embedding Collapse (Visual DSR, Median by Language)
| lang | v_static_norm | v_dyn_rms | v_dsr | a_dsr | roi_motion |
|---|---:|---:|---:|---:|---:|
| en | 2.6025 | 10.7314 | 4.1704 | 5.7242 | 0.0804 |
| hi | 2.7949 | 10.4582 | 3.7752 | 4.1845 | 0.0943 |
| ja | 3.5373 | 9.3238 | 2.6453 | 4.9227 | 0.0754 |
| ko | 3.0087 | 10.2908 | 3.5009 | 4.8616 | 0.0592 |
| zh | 2.4895 | 10.2293 | 4.0688 | 4.9779 | 0.0752 |

## 2. Held-Out Evaluation Table (All Trained Models Saw English Only)
| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | ja FRR@1%FAR | en/ja Swap AUC | en/ja Offset ±1f | Motion Slope | 0.5x Amp Drop | ms/clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock SyncNet v2 (LSE-C) | 77.1% (45.8 to 90.3) | 1.755 (1.285 to 2.371) | 6.8% | 0.988 / 0.974 | 56.0% / 81.4% | 0.249 | 0.659 | 468.99 |
| Delta-Cosine (Zero-Train) | 61.0% (29.7 to 82.3) | 1.435 (0.917 to 2.194) | 5.1% | 0.988 / 0.975 | 54.8% / 80.5% | 0.282 | 0.252 | 469.49 |
| PhaseSync-Lite (3-seed) | 38.1% (18.3 to 53.7) | 0.914 (0.538 to 1.428) | 6.8% | 0.989 / 0.976 | 54.8% / 78.8% | 0.176 | 0.226 | 477.23 |
| Vanilla-E2E (InfoNCE) | 62.7% (35.9 to 74.2) | 1.281 (0.963 to 1.698) | 11.9% | 0.995 / 0.988 | 63.1% / 89.0% | 0.17 | 0.525 | 441.55 |
| DiffNorm-Only (no Aug) | 62.7% (35.7 to 74.0) | 1.28 (0.962 to 1.695) | 11.0% | 0.995 / 0.988 | 63.1% / 89.0% | 0.17 | 0.522 | 891.18 |
| DiffNorm + AmpAtten (Ours) | 56.8% (33.7 to 74.4) | 1.251 (0.934 to 1.644) | 6.8% | 0.996 / 0.987 | 59.5% / 83.1% | 0.163 | 0.342 | 889.42 |
