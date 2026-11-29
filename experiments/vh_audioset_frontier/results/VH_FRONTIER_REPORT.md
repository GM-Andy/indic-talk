# VividHead 7-Language + CRF-38 Frontier Study: Synchformer-LRS3 vs Synchformer-AudioSet vs AudioSet-FeatKD Student

- Test clips: 460 ({'en': 120, 'ja': 100, 'ko': 50, 'zh': 50, 'hi': 50, 'es': 50, 'fr': 40}). English train clips: 600. Zero non-English training.
- CIs: 95% speaker-clustered bootstrap (1,000 resamples).

| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | ko/zh/hi/fr/es FRR | Asian-En@W10 | AUC en/ja | FAR1 ja |
|---|---:|---:|---:|---:|---:|---:|
| synch_lrs3 [Clean] (margin) | 33.0 (21.4 to 49.5) | 0.95 (0.60 to 1.35) | 58.0/22.0/26.0/5.0/24.0 | 15.0% | 0.974/0.929 | 52.0% |
| synch_lrs3 [Clean] (p_near T=1) | 28.0 (16.5 to 51.4) | 0.17 (-0.07 to 6.40) | 42.0/18.0/20.0/2.5/20.0 | 6.7% | 0.997/0.999 | 3.0% |
| synch_lrs3 [Clean] (p_near T=4) | 28.0 (18.3 to 49.5) | 1.02 (0.66 to 1.54) | 46.0/22.0/18.0/5.0/22.0 | 8.3% | 1.000/0.998 | 5.0% |
| synch_lrs3 [CRF-38] (margin) | 47.0 (34.0 to 60.4) | 1.20 (0.88 to 1.59) | 52.0/38.0/30.0/27.5/18.0 | 16.7% | 0.906/0.719 | 84.0% |
| synch_lrs3 [CRF-38] (p_near T=1) | 51.0 (33.3 to 64.1) | 1.46 (0.92 to 2.79) | 50.0/50.0/30.0/22.5/22.0 | 11.7% | 0.997/0.948 | 41.0% |
| synch_lrs3 [CRF-38] (p_near T=4) | 48.0 (33.3 to 61.3) | 1.24 (0.95 to 1.60) | 54.0/46.0/28.0/25.0/24.0 | 16.7% | 0.997/0.948 | 45.0% |
| synch_audioset [Clean] (margin) | 41.0 (27.9 to 53.8) | 0.89 (0.61 to 1.19) | 36.0/20.0/44.0/7.5/30.0 | 21.7% | 1.000/0.999 | 0.0% |
| synch_audioset [Clean] (p_near T=1) | 40.0 (21.9 to 51.8) | 0.49 (0.11 to 2.28) | 32.0/34.0/42.0/2.5/28.0 | 11.7% | 1.000/1.000 | 0.0% |
| synch_audioset [Clean] (p_near T=4) | 32.0 (22.1 to 48.1) | 0.96 (0.67 to 1.28) | 30.0/24.0/42.0/2.5/20.0 | 8.3% | 1.000/1.000 | 0.0% |
| synch_audioset [CRF-38] (margin) | 34.0 (18.3 to 58.5) | 1.03 (0.70 to 1.44) | 12.0/14.0/14.0/2.5/4.0 | 20.0% | 0.999/0.969 | 20.0% |
| synch_audioset [CRF-38] (p_near T=1) | 30.0 (16.7 to 47.2) | 1.04 (0.61 to 1.64) | 26.0/30.0/20.0/0.0/12.0 | 13.3% | 1.000/0.999 | 1.0% |
| synch_audioset [CRF-38] (p_near T=4) | 32.0 (21.3 to 55.4) | 1.02 (0.70 to 1.41) | 16.0/26.0/10.0/0.0/2.0 | 11.7% | 1.000/0.999 | 2.0% |
| AudioSet-FeatKD-Student [Clean] (3s) | 45.0 (26.3 to 63.4) | 1.20 (0.85 to 1.64) | 20.0/28.0/22.0/22.5/22.0 | 8.3% | 0.997/1.000 | 0.0% |
| AudioSet-FeatKD-Student [CRF-38] (3s) | 47.0 (33.3 to 62.0) | 1.22 (0.94 to 1.59) | 16.0/30.0/18.0/20.0/12.0 | 8.3% | 0.993/0.986 | 28.0% |
