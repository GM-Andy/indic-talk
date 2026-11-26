# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 841, 'ja': 645}. Clips: {'en': 12, 'ja': 8}. Speakers: {'en': 11, 'ja': 7}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +1.10 | +0.92 to +1.29 | 1.00 | 1.00 |
| G1 matched on content | +1.12 | +0.91 to +1.34 | 1.02 | 1.00 |
| G2 content + lip motion | +1.10 | +0.84 to +1.30 | 1.00 | 0.81 |
| Neg. control (labels rolled) | +1.11 | +0.89 to +1.32 | 1.01 | 1.00 |
| Regression, content | +1.05 | +0.86 to +1.27 | | |
| Regression, content + motion | +0.99 | +0.79 to +1.20 | | |

Sensitivity sens_u_as_rounded: G1 +1.16 (+0.92 to +1.40), share 1.06.
Sensitivity sens_f_as_rounded: G1 +1.12 (+0.90 to +1.35), share 1.02.
Positive control (English, lip-contact minus other windows): +0.10 SD (-0.20 to +0.44).
Aperture validity (lip contact minus open vowel, should be negative): en -0.111 (-0.167 to -0.072); ja +nan (+nan to +nan).

**Verdict (pre-registered rule): inconclusive: positive control failed (labels do not track what the judge sees)**
