# Controlled 3-Way Distillation Ablation: Hard Labels vs LRS3-Teacher vs AudioSet-Teacher

- Matched clips: 577 ({'en': 120, 'hi': 120, 'zh': 119, 'ja': 118, 'ko': 100}). Runtime: 10.62 min.
- English-only training (5-fold speaker-disjoint CV x 3 seeds). 95% speaker-clustered bootstrap CIs.

| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | hi/ko/zh FRR | AUC en/ja | FAR1 ja |
|---|---:|---:|---:|---:|---:|
| Stock SyncNet v2 (LSE-C) | 26.3 (13.5 to 48.0) | 1.13 (0.85 to 1.46) | 6.7/9.0/8.4 | 0.992/0.974 | 11.0% |
| Delta-Cosine (0-train) | 16.1 (8.3 to 24.6) | 0.79 (0.49 to 1.12) | 5.0/5.0/8.4 | 0.991/0.977 | 7.6% |
| PhaseSync-Lite (Hard Labels only) | 30.5 (19.0 to 50.0) | 0.94 (0.63 to 1.30) | 9.2/8.0/10.1 | 0.996/0.968 | 9.3% |
| PhaseSync-Lite + LRS3-Teacher KD | 34.7 (20.3 to 57.6) | 0.95 (0.63 to 1.28) | 15.0/14.0/11.8 | 0.993/0.967 | 21.2% |
| PhaseSync-Lite + AudioSet-Teacher KD | 36.4 (20.3 to 58.4) | 0.99 (0.67 to 1.36) | 13.3/13.0/12.6 | 0.995/0.968 | 13.6% |
