# AV-HuBERT Rescue Experiment: Delta-Cosine & PhaseSync-Lite

- Dataset: 577 clean TalkVid clips (PR #13 exact set, 423 speakers).
- Counts: {'hi': 124, 'en': 121, 'ja': 121, 'zh': 119, 'ko': 103}. Runtime: 17.06 min.
- Training: English-only, 5-fold speaker-disjoint CV (3 seeds/fold). Zero non-English training clips.
- CIs: 95% speaker-clustered bootstrap (1,000 resamples).

## Results
| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | hi/ko/zh FRR | en/ja Swap AUC | ja FRR@1%FAR | en/ja Off ±1f |
|---|---:|---:|---:|---:|---:|---:|
| avh_base_en Stock (Cosine) | 95.8 (74.5 to 100.0) | 1.93 (1.65 to 2.29) | 38.3/92.0/68.1 | 1.000/0.985 | 2.5% | 47.5/55.9% |
| avh_base_en + Delta-Cosine (0-train) | 87.3 (69.3 to 99.1) | 1.87 (1.58 to 2.23) | 26.7/82.0/44.5 | 0.999/0.985 | 2.5% | 47.5/54.2% |
| avh_base_en + PhaseSync-Lite (5f CV) | 74.6 (48.1 to 95.1) | 1.85 (1.42 to 2.55) | 22.5/79.0/47.1 | 0.994/0.977 | 6.8% | 64.2/78.0% |
| avh_base_vox Stock (Cosine) | 96.6 (72.9 to 100.0) | 2.25 (1.92 to 2.71) | 28.3/97.0/91.6 | 1.000/0.981 | 4.2% | 51.7/39.0% |
| avh_base_vox + Delta-Cosine (0-train) | 77.1 (57.7 to 93.9) | 1.93 (1.61 to 2.36) | 16.7/70.0/59.7 | 1.000/0.972 | 5.9% | 51.7/37.3% |
| avh_base_vox + PhaseSync-Lite (5f CV) | 77.1 (62.3 to 91.0) | 1.92 (1.56 to 2.43) | 16.7/69.0/47.1 | 0.998/0.976 | 7.6% | 62.5/64.4% |
| avh_large_vsr Stock (Cosine) | 96.6 (79.2 to 100.0) | 2.15 (1.81 to 2.59) | 34.2/96.0/91.6 | 1.000/0.971 | 4.2% | 49.2/56.8% |
| avh_large_vsr + Delta-Cosine (0-train) | 80.5 (48.5 to 93.1) | 1.82 (1.50 to 2.24) | 23.3/66.0/54.6 | 1.000/0.973 | 5.1% | 49.2/55.9% |
| avh_large_vsr + PhaseSync-Lite (5f CV) | 83.1 (64.2 to 99.2) | 2.05 (1.68 to 2.53) | 34.2/86.0/67.2 | 0.995/0.978 | 8.5% | 72.5/66.1% |
| avh_base_ja Stock (Cosine) | 11.0 (5.3 to 20.0) | -1.02 (-1.56 to -0.53) | 7.5/5.0/5.0 | 0.992/0.977 | 5.1% | 20.0/11.0% |
| avh_base_ja + Delta-Cosine (0-train) | 12.7 (6.1 to 20.7) | -0.83 (-1.34 to -0.38) | 5.8/7.0/5.9 | 0.991/0.981 | 5.1% | 19.2/10.2% |
| avh_base_en (L8) Stock | 84.7 (44.0 to 93.6) | 1.83 (1.46 to 2.28) | 19.2/60.0/34.5 | 1.000/0.984 | 2.5% | 51.7/58.5% |
| avh_base_en (L8) + Delta-Cosine | 81.4 (38.9 to 93.2) | 1.78 (1.40 to 2.27) | 20.8/59.0/32.8 | 0.999/0.988 | 2.5% | 50.8/55.9% |
| avh_base_en (L8) + PhaseSync-Lite | 66.1 (40.0 to 84.5) | 1.58 (1.17 to 2.20) | 16.7/46.0/28.6 | 0.994/0.986 | 5.9% | 67.5/79.7% |
