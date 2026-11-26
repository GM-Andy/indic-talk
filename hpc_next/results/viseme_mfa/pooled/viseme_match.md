# Viseme-matched window test

Windows (speech share >= 0.5): {'en': 2094, 'ja': 1806}. Clips: {'en': 19, 'ja': 16}. Speakers: {'en': 18, 'ja': 13}.

| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |
|---|---|---|---|---|
| G0 raw | +0.71 | +0.46 to +0.95 | 1.00 | 1.00 |
| G1 matched on content | +0.67 | +0.45 to +0.90 | 0.94 | 0.99 |
| G2 content + lip motion | +0.60 | +0.39 to +0.83 | 0.85 | 0.84 |
| Neg. control (labels rolled) | +0.73 | +0.50 to +0.98 | 1.03 | 0.99 |
| Regression, content | +0.69 | +0.45 to +0.92 | | |
| Regression, content + motion | +0.60 | +0.36 to +0.83 | | |

Sensitivity sens_u_as_rounded: G1 +0.66 (+0.43 to +0.91), share 0.93.
Sensitivity sens_f_as_rounded: G1 +0.67 (+0.44 to +0.92), share 0.94.
Positive control (English, lip-contact minus other windows): +0.40 SD (+0.14 to +0.72).
Aperture validity (lip contact minus open vowel, should be negative): en -0.092 (-0.124 to -0.059); ja -0.066 (-0.102 to -0.036).

**Verdict (pre-registered rule): not content: gap survives content and motion matching (judge-side)**
