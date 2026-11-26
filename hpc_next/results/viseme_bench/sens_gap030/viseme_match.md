# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 1455, 'ja': 1149}. Clips: {'en': 15, 'ja': 12}. Speakers: {'en': 14, 'ja': 9}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +0.98 | +0.74 to +1.23 | 1.00 | 1.00 |
| G1 matched on content | +0.96 | +0.72 to +1.22 | 0.98 | 0.98 |
| G2 content + lip motion | +0.88 | +0.60 to +1.08 | 0.90 | 0.83 |
| Neg. control (labels rolled) | +0.99 | +0.76 to +1.24 | 1.01 | 0.98 |
| Regression, content | +0.95 | +0.69 to +1.22 | | |
| Regression, content + motion | +0.88 | +0.64 to +1.15 | | |

Sensitivity sens_u_as_rounded: G1 +1.00 (+0.75 to +1.23), share 1.05.
Sensitivity sens_f_as_rounded: G1 +0.96 (+0.71 to +1.18), share 1.01.
Positive control (English, lip-contact minus other windows): +0.22 SD (-0.03 to +0.46).
Aperture validity (lip contact minus open vowel, should be negative): en -0.055 (-0.085 to -0.026); ja -0.016 (-0.121 to +0.052).

**Verdict (pre-registered rule): inconclusive: positive control failed (labels do not track what the judge sees)**
