# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 252, 'ja': 307}. Clips: {'en': 3, 'ja': 4}. Speakers: {'en': 3, 'ja': 4}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +0.57 | +0.18 to +1.11 | 1.00 | 1.00 |
| G1 matched on content | +0.41 | -0.00 to +1.10 | 0.72 | 0.95 |
| G2 content + lip motion | +0.32 | -0.30 to +0.97 | 0.56 | 0.42 |
| Neg. control (labels rolled) | +0.53 | +0.04 to +1.19 | 0.94 | 0.95 |
| Regression, content | +0.47 | -0.13 to +1.11 | | |
| Regression, content + motion | +0.51 | +0.01 to +1.10 | | |

Sensitivity sens_u_as_rounded: G1 +0.42 (+0.02 to +1.16), share 0.74.
Sensitivity sens_f_as_rounded: G1 +0.39 (-0.08 to +1.12), share 0.69.
Positive control (English, lip-contact minus other windows): +0.06 SD (-0.95 to +0.81).
Aperture validity (lip contact minus open vowel, should be negative): en +nan (+nan to +nan); ja +nan (+nan to +nan).

**Verdict (pre-registered rule): inconclusive: positive control failed (labels do not track what the judge sees)**
