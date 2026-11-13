## Clips measured per language (rejected / total)
        n  rejected  speakers
group                        
en     60        40        58
hi     43        17        27
ja     44        24        35
ko     44         7        28
zh     45        10        44

## Mean articulation per language (talking clips)
       ap_range  ap_std  ap_speed  width_std  LSE-C
group                                              
en        0.206   0.066     0.623      0.022  4.053
hi        0.203   0.064     0.644      0.023  4.967
ja        0.160   0.051     0.439      0.019  3.287
ko        0.145   0.046     0.516      0.015  4.987
zh        0.161   0.051     0.528      0.020  4.993

## Articulation, rejected vs kept (all languages)
     ap_range  ap_std  ap_speed  width_std
rej                                       
0       0.174   0.056     0.571       0.02
1       0.181   0.057     0.530       0.02

## Spearman correlation with LSE-C (all languages)
ap_range 0.048
ap_std 0.048
ap_speed 0.207
width_std 0.059

## GEE logistic, rejected ~ language (+ articulation), speaker clusters, ref = English

### language only
lang[T.ja]                   OR 0.60 (0.25-1.44) p=0.253
lang[T.ko]                   OR 0.09 (0.03-0.27) p=0.000
lang[T.hi]                   OR 0.33 (0.10-1.04) p=0.059
lang[T.zh]                   OR 0.14 (0.06-0.35) p=0.000

### + aperture range
lang[T.ja]                   OR 0.55 (0.23-1.33) p=0.187
lang[T.ko]                   OR 0.08 (0.03-0.24) p=0.000
lang[T.hi]                   OR 0.32 (0.10-1.03) p=0.057
lang[T.zh]                   OR 0.13 (0.05-0.33) p=0.000
z_ap_range                   OR 0.88 (0.65-1.17) p=0.374

### + all articulation
lang[T.ja]                   OR 0.44 (0.18-1.12) p=0.087
lang[T.ko]                   OR 0.08 (0.03-0.24) p=0.000
lang[T.hi]                   OR 0.34 (0.11-1.11) p=0.073
lang[T.zh]                   OR 0.13 (0.05-0.34) p=0.000
z_ap_range                   OR 1.62 (0.96-2.74) p=0.070
z_ap_speed                   OR 0.52 (0.31-0.84) p=0.008
z_width_std                  OR 0.83 (0.59-1.17) p=0.291

## OLS LSE-C ~ language (+ articulation), cluster-robust SE

### language only
lang[T.ja]                   b -0.77 (p=0.080)
lang[T.ko]                   b +0.93 (p=0.034)
lang[T.hi]                   b +0.91 (p=0.181)
lang[T.zh]                   b +0.94 (p=0.030)

### + articulation
lang[T.ja]                   b -0.36 (p=0.388)
lang[T.ko]                   b +0.99 (p=0.027)
lang[T.hi]                   b +0.79 (p=0.236)
lang[T.zh]                   b +0.97 (p=0.027)
z_ap_range                   b -0.63 (p=0.006)
z_ap_speed                   b +0.95 (p=0.000)
z_width_std                  b +0.18 (p=0.267)

## Rejection share by aperture-range tertile (pooled cut points)
tert    low   mid  high
group                  
en     0.64  0.69  0.67
hi     0.67  0.35  0.35
ja     0.53  0.64  0.45
ko     0.21  0.00  0.22
zh     0.12  0.41  0.08