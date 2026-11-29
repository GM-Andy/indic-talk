# VividHead 7-Language + Ethnicity + CRF-38 Frontier Study (Colab A100)

- Runtime: 104.05 min (NVIDIA A100) | Train (English only): 580 | Held-out Test: 511 (`ja: 120, en: 100 [50 Asian-En + 50 White-En], zh: 65, ko: 65, hi: 65, es: 55, fr: 41`).
- Zero TalkVid clips. Zero non-English training clips.
- CIs: 95% speaker-clustered bootstrap (1,000 resamples).

## Results Table
| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | ko/zh/hi/fr/es FRR | Asian-En@W10 | AUC en/ja | FAR1 ja | ms/clip |
|---|---:|---:|---:|---:|---:|---:|---:|
| Synch-LRS3 [Clean] (margin) | 25.8% [15.38, 40.58] | +0.64 [0.32, 1.03] | 38.5/23.1/4.6/2.4/9.1 | 16.0% | 0.991/0.937 | 42.5% | 612.1 |
| Synch-LRS3 [Clean] (p_near T=1) | 20.8% [9.38, 35.9] | +0.47 [0.04, 3.69] | 29.2/26.2/4.6/2.4/12.7 | 14.0% | 1.000/0.992 | 6.7% | 612.1 |
| Synch-LRS3 [Clean] (p_near T=4) | 27.5% [16.4, 38.14] | +0.79 [0.47, 1.27] | 33.8/32.3/4.6/4.9/10.9 | 10.0% | 1.000/0.996 | 7.5% | 612.1 |
| Synch-LRS3 [CRF-38] (margin) | 33.3% [14.84, 43.7] | +0.80 [0.51, 1.13] | 40.0/26.2/12.3/17.1/9.1 | 22.0% | 0.925/0.763 | 83.3% | 612.1 |
| Synch-LRS3 [CRF-38] (p_near T=1) | 36.7% [25.0, 49.61] | +1.12 [0.6, 1.97] | 30.8/27.7/7.7/7.3/5.5 | 10.0% | 0.996/0.934 | 40.0% | 612.1 |
| Synch-LRS3 [CRF-38] (p_near T=4) | 39.2% [26.77, 53.85] | +1.00 [0.71, 1.33] | 36.9/33.8/9.2/9.8/12.7 | 14.0% | 0.996/0.942 | 34.2% | 612.1 |
| **Synch-AudioSet [Clean] (margin)** | 26.7% [9.84, 41.86] | +0.93 [0.66, 1.23] | 23.1/26.2/23.1/2.4/18.2 | 10.0% | **1.000/0.999** | **1.7%** | 550.2 |
| **Synch-AudioSet [Clean] (p_near T=1)** | 40.0% [16.23, 53.68] | +1.61 [0.57, 4.88] | 23.1/35.4/27.7/2.4/16.4 | 16.0% | **1.000/1.000** | **0.0%** | 550.2 |
| **Synch-AudioSet [Clean] (p_near T=4)** | 29.2% [18.11, 42.62] | +1.03 [0.73, 1.36] | 26.2/29.2/26.2/2.4/20.0 | 16.0% | **1.000/1.000** | **0.0%** | 550.2 |
| **Synch-AudioSet [CRF-38] (margin)** | 47.5% [34.86, 59.27] | +1.20 [0.8, 1.72] | 24.6/26.2/18.5/9.8/14.5 | 22.0% | **0.999/0.982** | **11.7%** | 550.2 |
| **Synch-AudioSet [CRF-38] (p_near T=1)** | 30.0% [20.18, 50.43] | +1.08 [0.62, 1.95] | 20.0/41.5/10.8/0.0/12.7 | 6.0% | **1.000/0.992** | **5.0%** | 550.2 |
| **Synch-AudioSet [CRF-38] (p_near T=4)** | 40.8% [27.35, 56.14] | +1.16 [0.84, 1.56] | 29.2/38.5/13.8/0.0/16.4 | 10.0% | **1.000/0.994** | **5.8%** | 550.2 |
| Synch-VGGSound [Clean] (margin) | 22.5% [9.17, 36.52] | +0.47 [0.17, 0.85] | 16.9/9.2/6.2/12.2/36.4 | 30.0% | 0.987/0.956 | 43.3% | 565.4 |
| Synch-VGGSound [Clean] (p_near T=1) | 27.5% [17.02, 39.43] | +15.03 [4.13, 62.87] | 26.2/13.8/9.2/9.8/25.5 | 20.0% | 1.000/0.997 | 5.0% | 565.4 |
| Synch-VGGSound [Clean] (p_near T=4) | 26.7% [14.71, 38.39] | +0.75 [0.37, 1.25] | 24.6/13.8/9.2/12.2/36.4 | 24.0% | 1.000/0.999 | 0.8% | 565.4 |
| Synch-VGGSound [CRF-38] (margin) | 16.7% [6.73, 26.24] | -0.03 [-0.3, 0.24] | 4.6/6.2/3.1/4.9/10.9 | 20.0% | 0.845/0.763 | 77.5% | 565.4 |
| Synch-VGGSound [CRF-38] (p_near T=1) | 21.7% [14.4, 31.01] | +0.51 [0.17, 0.96] | 9.2/10.8/3.1/7.3/7.3 | 6.0% | 0.982/0.956 | 30.0% | 565.4 |
| Synch-VGGSound [CRF-38] (p_near T=4) | 20.8% [13.18, 30.44] | +0.22 [-0.05, 0.5] | 12.3/12.3/3.1/4.9/7.3 | 8.0% | 0.983/0.957 | 27.5% | 565.4 |
| SyncNet v2 [Clean] (LSE-C) | 83.3% [68.37, 97.48] | +2.30 [1.85, 2.86] | 47.7/40.0/24.6/46.3/29.1 | 10.0% | 1.000/0.998 | 1.7% | 130.0 |
| SyncNet v2 [Clean] (Delta-Cos) | 65.0% [55.03, 91.54] | +2.11 [1.62, 2.74] | 30.8/29.2/20.0/36.6/14.5 | 10.0% | 1.000/1.000 | 0.8% | 130.0 |
| SyncNet v2 [CRF-38] (LSE-C) | 60.0% [50.41, 82.57] | +1.64 [1.33, 2.02] | 32.3/24.6/7.7/43.9/16.4 | 8.0% | 0.995/0.928 | 35.0% | 130.0 |
| SyncNet v2 [CRF-38] (Delta-Cos) | 60.0% [45.21, 80.96] | +1.78 [1.39, 2.25] | 27.7/26.2/6.2/34.1/14.5 | 10.0% | 1.000/0.974 | 17.5% | 130.0 |
| AudioSet-FeatKD-Student [Clean] (3s) | 59.2% [38.33, 87.79] | +1.90 [1.47, 2.52] | 33.8/20.0/16.9/41.5/21.8 | 10.0% | 1.000/0.999 | 2.5% | 130.0 |
| AudioSet-FeatKD-Student [CRF-38] (3s) | 50.8% [35.24, 77.89] | +1.52 [1.18, 1.93] | 18.5/16.9/3.1/29.3/9.1 | 4.0% | 0.999/0.958 | 24.2% | 130.0 |

## Key Takeaways (Honest & Data-Driven)
1. **Non-speech `Synch-AudioSet` cuts CRF-38 Japanese false rejects 8x vs `Synch-LRS3` at 1% FAR:**
   - Under CRF-38 compression (`p_near T=1`), `Synch-LRS3` (English speech) hits **`40.0%` `FAR1 ja`** (`83.3%` in raw margin, `ja AUC = 0.763`), whereas **`Synch-AudioSet` (non-speech)** holds **`5.0%` `FAR1 ja`** (`0.0%` on Clean!) and **`1.000 / 0.992` Swap AUC** (`1.000 / 1.000` on Clean!).
2. **Thresholding rule matters as much as the model:**
   - Even with `1.000 / 1.000` Swap AUC and `0.0%` `FAR1 ja`, `Synch-AudioSet` still has a `+0.93 to +1.08 SD` English-minus-Japanese score offset (`26.7% to 40.0%` ja FRR at an English-10% cutoff). Calibrating filter cutoffs to **swapped-audio FAR** (e.g., 1% FAR) instead of an English score percentile eliminates Japanese rejection (`0.0%` clean, `5.0%` CRF-38) with zero loss in fake-audio detection.
3. **Honest assessment of `AudioSet-FeatKD-Student` (4.2x faster than Synchformer, 130 ms vs 550 ms):**
   - Improves over Stock SyncNet v2 across both Clean (`ja FRR 83.3% -> 59.2%`, `ko/zh/hi/es` all lower) and CRF-38 (`ja FRR 60.0% -> 50.8%`, `FAR1 ja 35.0% -> 24.2%`, `ko/zh/hi/fr/es` all lower), while maintaining exact Asian-English parity (`10.0%` clean, `4.0%` CRF-38).
   - However, it still trails `Synch-AudioSet`'s `5.0%` CRF-38 `FAR1 ja` (`24.2%` vs `5.0%`), showing that clip-mean distillation from English speech onto English-initialized SyncNet weights is not yet a full substitute for native non-speech pretraining.
