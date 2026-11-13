# Deeper checks on the slow-lips result

n clips = 236, speakers = 192

## 1. Japanese score gap vs English under different controls (OLS, speaker-clustered SE)
A. language only: Japanese gap -0.77 (95% CI -1.62 to +0.09, p=0.080)  [n=236]
B. + lip speed: Japanese gap -0.37 (95% CI -1.21 to +0.46, p=0.379) | lip speed b=+0.51 per SD (p=0.0005)  [n=236]
C. + lip speed + opening size + width: Japanese gap -0.36 (95% CI -1.18 to +0.46, p=0.388) | lip speed b=+0.95 per SD (p=0.0000)  [n=236]
D. C + video quality, face size, speech share, fps, gender: Japanese gap -0.37 (95% CI -1.22 to +0.48, p=0.391) | lip speed b=+1.11 per SD (p=0.0000)  [n=236]
E. quality controls only (no lip measures): Japanese gap -0.85 (95% CI -1.78 to +0.08, p=0.074)  [n=236]

## 2. Share of the Japanese gap explained by lip speed alone (speaker bootstrap, 2000 reps)
gap without lip speed: -0.74 (95% -1.61 to 0.07)
gap with lip speed:    -0.37 (95% -1.21 to 0.41)
share explained:       0.47 (95% 0.15 to 1.59)  (from 1802 reps with a real gap)

## 3. Is the lip-speed slope the same in every language? (interaction test)
lang[T.ja]:z_ap_speed            +0.46 (p=0.236)
lang[T.ko]:z_ap_speed            +0.03 (p=0.943)
lang[T.hi]:z_ap_speed            +0.63 (p=0.227)
lang[T.zh]:z_ap_speed            +0.33 (p=0.430)
Read: no significant interaction means one shared rule: slower lips, lower score, whatever the language.

## 4. Within-language slope of score on lip speed (raw units: LSE-C per 0.1 lip-speed)
en: +0.11  (n=60, r=+0.12)
hi: +0.38  (n=43, r=+0.31)
ja: +0.31  (n=44, r=+0.38)
ko: +0.13  (n=44, r=+0.17)
zh: +0.25  (n=45, r=+0.31)

## 5. Kept clips only (not over-sampled for rejection)
language only: Japanese gap -2.30 (95% CI -3.23 to -1.38, p=0.000)
+ lip speed:   Japanese gap -2.07 (95% CI -2.93 to -1.22, p=0.000)
lip speed by language (kept only): {'en': 0.623, 'hi': 0.683, 'ja': 0.489, 'ko': 0.538, 'zh': 0.541}

## 6. Lip 'rhythm' (speed / opening size) by language
       mean  median
group              
en     3.07    3.13
hi     3.27    3.15
ja     2.92    3.03
ko     3.65    3.62
zh     3.33    3.07
with rhythm + size instead of speed: Japanese gap -0.39 (95% CI -1.23 to +0.45, p=0.366) | rhythm b=+0.62 p=0.0000

## 7. Japanese share of each lip-speed fifth
     n  mean_score  ja_share
q5                          
1   48        3.47      0.35
2   47        4.51      0.26
3   47        4.38      0.15
4   47        4.77      0.09
5   47        5.03      0.09

## 8. Population-weighted estimates (inverse sampling probability per language x kept/rejected)
weights: {('en', False): 19.85, ('en', True): 1.0, ('hi', False): 15.19, ('hi', True): 1.0, ('ja', False): 5.0, ('ja', True): 1.12, ('ko', False): 2.76, ('ko', True): 1.0, ('zh', False): 3.29, ('zh', True): 1.0}
language only: Japanese gap -2.51 (95% CI -3.38 to -1.64, p=0.000)
+ lip speed: Japanese gap -2.14 (95% CI -2.97 to -1.31, p=0.000)
+ lip speed + size + width: Japanese gap -2.08 (95% CI -2.89 to -1.27, p=0.000)
weighted mean lip speed: {'en': 0.623, 'hi': 0.679, 'ja': 0.469, 'ko': 0.529, 'zh': 0.536}
population mean LSE-C (talking clips): {'en': 6.39, 'hi': 6.35, 'ja': 4.03, 'ko': 5.5, 'zh': 5.71}
population verified-ish rejection rate: {'en': 0.092, 'hi': 0.041, 'ja': 0.213, 'ko': 0.064, 'zh': 0.08}
weighted gap without lip speed: -2.50 (95% -3.31 to -1.62)
weighted gap with lip speed:    -2.13 (95% -2.93 to -1.29)
weighted share explained:       0.15 (95% 0.02 to 0.33)  (1000 reps)