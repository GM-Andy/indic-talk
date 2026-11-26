# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 1307, 'ja': 1077}. Clips: {'en': 14, 'ja': 12}. Speakers: {'en': 13, 'ja': 9}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +1.03 | +0.79 to +1.26 | 1.00 | 1.00 |
| G1 matched on content | +1.00 | +0.77 to +1.26 | 0.97 | 0.99 |
| G2 content + lip motion | +0.95 | +0.63 to +1.16 | 0.92 | 0.82 |
| Neg. control (labels rolled) | +1.05 | +0.83 to +1.28 | 1.02 | 0.99 |
| Regression, content | +1.02 | +0.75 to +1.30 | | |
| Regression, content + motion | +0.94 | +0.69 to +1.21 | | |

Sensitivity sens_u_as_rounded: G1 +1.06 (+0.82 to +1.30), share 1.05.
Sensitivity sens_f_as_rounded: G1 +1.02 (+0.78 to +1.24), share 1.01.
Positive control (English, lip-contact minus other windows): +0.19 SD (-0.06 to +0.45).
Aperture validity (lip contact minus open vowel, should be negative): en -0.054 (-0.080 to -0.029); ja -0.016 (-0.117 to +0.047).

**Verdict (pre-registered rule): inconclusive: positive control failed (labels do not track what the judge sees)**
