# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 1093, 'ja': 952}. Clips: {'en': 15, 'ja': 12}. Speakers: {'en': 14, 'ja': 11}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +0.95 | +0.72 to +1.19 | 1.00 | 1.00 |
| G1 matched on content | +0.89 | +0.63 to +1.16 | 0.94 | 1.00 |
| G2 content + lip motion | +0.92 | +0.60 to +1.18 | 0.97 | 0.82 |
| Neg. control (labels rolled) | +0.94 | +0.67 to +1.18 | 0.99 | 1.00 |
| Regression, content | +0.90 | +0.61 to +1.17 | | |
| Regression, content + motion | +0.82 | +0.56 to +1.06 | | |

Sensitivity sens_u_as_rounded: G1 +0.90 (+0.62 to +1.19), share 0.95.
Sensitivity sens_f_as_rounded: G1 +0.89 (+0.61 to +1.17), share 0.94.
Positive control (English, lip-contact minus other windows): +0.10 SD (-0.17 to +0.40).
Aperture validity (lip contact minus open vowel, should be negative): en -0.112 (-0.157 to -0.076); ja +nan (+nan to +nan).

**Verdict (pre-registered rule): inconclusive: positive control failed (labels do not track what the judge sees)**
