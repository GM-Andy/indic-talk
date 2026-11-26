# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 1521, 'ja': 1210}. Clips: {'en': 15, 'ja': 12}. Speakers: {'en': 14, 'ja': 9}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +0.95 | +0.72 to +1.18 | 1.00 | 1.00 |
| G1 matched on content | +0.90 | +0.66 to +1.14 | 0.95 | 0.98 |
| G2 content + lip motion | +0.79 | +0.55 to +1.00 | 0.83 | 0.76 |
| Neg. control (labels rolled) | +0.97 | +0.72 to +1.22 | 1.02 | 0.98 |
| Regression, content | +0.88 | +0.60 to +1.14 | | |
| Regression, content + motion | +0.79 | +0.54 to +1.04 | | |

Sensitivity sens_u_as_rounded: G1 +0.90 (+0.69 to +1.17), share 0.96.
Sensitivity sens_f_as_rounded: G1 +0.90 (+0.66 to +1.13), share 0.95.
Positive control (English, lip-contact minus other windows): +0.36 SD (+0.10 to +0.62).
Aperture validity (lip contact minus open vowel, should be negative): en -0.113 (-0.148 to -0.082); ja -0.081 (-0.121 to -0.042).

**Verdict (pre-registered rule): not content: gap survives content and motion matching (judge-side)**
