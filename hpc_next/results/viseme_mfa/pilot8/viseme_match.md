# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 573, 'ja': 596}. Clips: {'en': 4, 'ja': 4}. Speakers: {'en': 4, 'ja': 4}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +0.22 | -0.52 to +0.71 | 1.00 | 1.00 |
| G1 matched on content | +0.24 | -0.20 to +0.72 | 1.07 | 0.96 |
| G2 content + lip motion | +0.32 | -0.11 to +0.69 | 1.44 | 0.61 |
| Neg. control (labels rolled) | +0.22 | -0.21 to +0.68 | 0.99 | 0.96 |
| Regression, content | +0.24 | -0.75 to +0.73 | | |
| Regression, content + motion | +0.25 | -0.63 to +0.74 | | |

Sensitivity sens_u_as_rounded: G1 +0.27 (-0.23 to +0.78), share 1.19.
Sensitivity sens_f_as_rounded: G1 +0.23 (-0.26 to +0.78), share 1.05.
Positive control (English, lip-contact minus other windows): +0.27 SD (-0.22 to +1.26).
Aperture validity (lip contact minus open vowel, should be negative): en -0.012 (-0.054 to +0.043); ja -0.042 (-0.065 to -0.032).

**Verdict (pre-registered rule): inconclusive: positive control failed (labels do not track what the judge sees)**
