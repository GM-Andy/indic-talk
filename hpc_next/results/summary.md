# IndicSync causal study: results

Clips: 48, speakers: 48, scored rows: 3456.

## Headline answers

- **H1 (score rises with r):** SyncNet v2 mixed-model log lip-speed p = 3.15e-37.
- **H2 (AF for Japanese > 0):** SyncNet v2 AF 0.588 (95% CI 0.000 to 1.385, p = 0.152).
- **H3 (score rises with k):** SyncNet v2 mixed-model p = 6.53e-09.
- **H4 (interventional = observational slope):** equal-slope interaction p = 0.363.
- **H5 (gap order SyncNet >= Stable >= Synchformer):** gaps syncnet_v2 +1.322, stable_syncnet +0.781, synchformer -0.087; ordering bootstrap p = 0.107.

## 1. Baseline replication

Clip table, LatentSync rule (LSE-C >= 3 and |offset| <= 6):

| language   |   n |   rejected_column |   latentsync_rule |   LSE_C_table |
|:-----------|----:|------------------:|------------------:|--------------:|
| en         | 452 |            0.115  |            0.15   |          6.25 |
| ja         | 145 |            0.297  |            0.297  |          3.74 |
| ko         | 113 |            0.0973 |            0.0973 |          5.37 |
| zh         | 126 |            0.0873 |            0.0873 |          5.68 |
| hi         | 442 |            0.0928 |            0.111  |          6.03 |

Judges at r = 1.0, shift 0. Threshold = 10th percentile of English null clips (so 90% of English passes); below the threshold counts as rejected:

| judge          | language   |   n |   mean_score |   reject_rate |   threshold_90pct_en |
|:---------------|:-----------|----:|-------------:|--------------:|---------------------:|
| syncnet_v2     | en         |  10 |       6.54   |         0.1   |             5.56     |
| syncnet_v2     | ja         |   9 |       4.38   |         0.667 |             5.56     |
| syncnet_v2     | ko         |  10 |       5.02   |         0.8   |             5.56     |
| syncnet_v2     | zh         |   9 |       5.47   |         0.556 |             5.56     |
| syncnet_v2     | hi         |  10 |       6.49   |         0.3   |             5.56     |
| stable_syncnet | en         |  10 |       0.409  |         0.1   |             0.228    |
| stable_syncnet | ja         |   9 |       0.3    |         0.222 |             0.228    |
| stable_syncnet | ko         |  10 |       0.347  |         0.1   |             0.228    |
| stable_syncnet | zh         |   9 |       0.3    |         0.333 |             0.228    |
| stable_syncnet | hi         |  10 |       0.31   |         0.4   |             0.228    |
| synchformer    | en         |  10 |       0.0925 |         0.1   |             1.82e-06 |
| synchformer    | ja         |   9 |       0.231  |         0.111 |             1.82e-06 |
| synchformer    | ko         |  10 |       0.429  |         0     |             1.82e-06 |
| synchformer    | zh         |   9 |       0.204  |         0.222 |             1.82e-06 |
| synchformer    | hi         |  10 |       0.182  |         0.3   |             1.82e-06 |

## 2. T1 dose-response (H1)

| judge          | language   |   n_clips |   n_speakers |   share_positive |   mean_spearman |   mean_slope_per_log |
|:---------------|:-----------|----------:|-------------:|-----------------:|----------------:|---------------------:|
| syncnet_v2     | en         |        10 |           10 |            1     |          0.738  |               2.27   |
| syncnet_v2     | ja         |         9 |            9 |            1     |          0.832  |               2.12   |
| syncnet_v2     | ko         |        10 |           10 |            1     |          0.764  |               2.14   |
| syncnet_v2     | zh         |         9 |            9 |            0.889 |          0.673  |               1.9    |
| syncnet_v2     | hi         |        10 |           10 |            0.9   |          0.522  |               1.77   |
| stable_syncnet | en         |        10 |           10 |            0.6   |          0.0422 |               0.0112 |
| stable_syncnet | ja         |         9 |            9 |            0.889 |          0.644  |               0.122  |
| stable_syncnet | ko         |        10 |           10 |            0.6   |          0.264  |               0.0689 |
| stable_syncnet | zh         |         9 |            9 |            0.333 |         -0.199  |              -0.0405 |
| stable_syncnet | hi         |        10 |           10 |            0.5   |         -0.0474 |               0.0141 |
| synchformer    | en         |        10 |           10 |            0.9   |          0.248  |               0.225  |
| synchformer    | ja         |         9 |            9 |            0.556 |          0.144  |               0.12   |
| synchformer    | ko         |        10 |           10 |            0.9   |          0.232  |               0.415  |
| synchformer    | zh         |         9 |            9 |            0.778 |          0.152  |               0.363  |
| synchformer    | hi         |        10 |           10 |            0.7   |          0.258  |               0.511  |

Mixed model: z(score) ~ log_lip * language, (1|speaker) + (1|clip). A positive log_lip coefficient means faster lips score higher:

| judge          |   coef |     lo |    hi |        p |
|:---------------|-------:|-------:|------:|---------:|
| syncnet_v2     | 1.57   |  1.32  | 1.81  | 3.15e-37 |
| stable_syncnet | 0.0998 | -0.125 | 0.325 | 0.385    |
| synchformer    | 0.439  | -0.506 | 1.38  | 0.363    |

## 3. Attributable fraction (H2)

AF = (FRR_lang,null - FRR_lang,fast) / (FRR_ja,null - FRR_en,null). Speaker-cluster bootstrap, 2,000 reps. The second row is the mirror control: slowing English should give a negative AF:

| judge          | contrast          |   threshold |     AF |   boot_median |   CI_low |   CI_high |     p |
|:---------------|:------------------|------------:|-------:|--------------:|---------:|----------:|------:|
| syncnet_v2     | ja sped up r=1.32 |    4.24     |  0.588 |         0.588 |    0     |     1.38  | 0.152 |
| syncnet_v2     | en slowed r=0.76  |    4.24     |  0     |         0     |   -0.739 |     0.778 | 1     |
| stable_syncnet | ja sped up r=1.32 |    0.191    |  0.645 |         0.645 |    0     |     1.6   | 0.775 |
| stable_syncnet | en slowed r=0.76  |    0.191    |  0     |         0     |   -1     |     2.94  | 1     |
| synchformer    | ja sped up r=1.32 |    2.26e-07 | -0.588 |        -0.588 |   -6     |     5     | 1     |
| synchformer    | en slowed r=0.76  |    2.26e-07 |  0.529 |         0.529 |   -8     |     8.05  | 0.799 |

SyncNet v2 under the deployed LatentSync rule (LSE-C >= 3 and |offset| <= 6): AF = 0.500 (FRR ja null 0.222, ja r=1.32 0.111, en null 0.000). Point estimate only, no CI.

## 4. Offset accuracy (|predicted - true| <= 1 frame)

| judge          | language   | version   |   n |   accuracy |
|:---------------|:-----------|:----------|----:|-----------:|
| syncnet_v2     | en         | r1null    |  30 |     0.6    |
| syncnet_v2     | en         | r132      |  30 |     0.8    |
| syncnet_v2     | en         | r076      |  30 |     0.5    |
| syncnet_v2     | ja         | r1null    |  27 |     0.667  |
| syncnet_v2     | ja         | r132      |  27 |     0.889  |
| syncnet_v2     | ja         | r076      |  27 |     0.444  |
| syncnet_v2     | ko         | r1null    |  30 |     0.333  |
| syncnet_v2     | ko         | r132      |  30 |     0.7    |
| syncnet_v2     | ko         | r076      |  30 |     0.3    |
| syncnet_v2     | zh         | r1null    |  27 |     0.667  |
| syncnet_v2     | zh         | r132      |  27 |     0.778  |
| syncnet_v2     | zh         | r076      |  27 |     0.556  |
| syncnet_v2     | hi         | r1null    |  30 |     0.3    |
| syncnet_v2     | hi         | r132      |  30 |     0.8    |
| syncnet_v2     | hi         | r076      |  30 |     0.1    |
| stable_syncnet | en         | r1null    |  30 |     0.6    |
| stable_syncnet | en         | r132      |  30 |     0.8    |
| stable_syncnet | en         | r076      |  30 |     0.6    |
| stable_syncnet | ja         | r1null    |  27 |     0.556  |
| stable_syncnet | ja         | r132      |  27 |     0.667  |
| stable_syncnet | ja         | r076      |  27 |     0.333  |
| stable_syncnet | ko         | r1null    |  30 |     0.3    |
| stable_syncnet | ko         | r132      |  30 |     0.7    |
| stable_syncnet | ko         | r076      |  30 |     0.3    |
| stable_syncnet | zh         | r1null    |  27 |     0.667  |
| stable_syncnet | zh         | r132      |  27 |     0.778  |
| stable_syncnet | zh         | r076      |  27 |     0.37   |
| stable_syncnet | hi         | r1null    |  30 |     0.267  |
| stable_syncnet | hi         | r132      |  30 |     0.7    |
| stable_syncnet | hi         | r076      |  30 |     0.2    |
| synchformer    | en         | r1null    |  30 |     0      |
| synchformer    | en         | r132      |  30 |     0.0333 |
| synchformer    | en         | r076      |  30 |     0      |
| synchformer    | ja         | r1null    |  27 |     0.0741 |
| synchformer    | ja         | r132      |  27 |     0.0741 |
| synchformer    | ja         | r076      |  27 |     0.111  |
| synchformer    | ko         | r1null    |  30 |     0.0333 |
| synchformer    | ko         | r132      |  30 |     0.167  |
| synchformer    | ko         | r076      |  30 |     0.1    |
| synchformer    | zh         | r1null    |  27 |     0.037  |
| synchformer    | zh         | r132      |  27 |     0.111  |
| synchformer    | zh         | r076      |  27 |     0.037  |
| synchformer    | hi         | r1null    |  30 |     0.0333 |
| synchformer    | hi         | r132      |  30 |     0.0333 |
| synchformer    | hi         | r076      |  30 |     0.0333 |

## 5. T2 visual motion scaling (H3)

| judge          | language   |   n_clips |   n_speakers |   share_positive |   mean_spearman |   mean_slope_per_log |
|:---------------|:-----------|----------:|-------------:|-----------------:|----------------:|---------------------:|
| syncnet_v2     | en         |        10 |           10 |            0.9   |          0.654  |               0.897  |
| syncnet_v2     | ja         |         9 |            9 |            0.778 |          0.463  |               0.46   |
| syncnet_v2     | ko         |        10 |           10 |            1     |          0.632  |               0.921  |
| syncnet_v2     | zh         |         9 |            9 |            0.889 |          0.662  |               1.4    |
| syncnet_v2     | hi         |        10 |           10 |            0.9   |          0.617  |               1.19   |
| stable_syncnet | en         |        10 |           10 |            0.9   |          0.717  |               0.0919 |
| stable_syncnet | ja         |         9 |            9 |            0.778 |          0.545  |               0.154  |
| stable_syncnet | ko         |        10 |           10 |            1     |          0.88   |               0.16   |
| stable_syncnet | zh         |         9 |            9 |            1     |          0.843  |               0.21   |
| stable_syncnet | hi         |        10 |           10 |            0.6   |          0.242  |               0.0362 |
| synchformer    | en         |        10 |           10 |            0.4   |          0.0158 |              -0.0298 |
| synchformer    | ja         |         9 |            9 |            0.333 |         -0.0966 |              -0.168  |
| synchformer    | ko         |        10 |           10 |            0.3   |         -0.0105 |               0.0262 |
| synchformer    | zh         |         9 |            9 |            0.222 |         -0.123  |              -0.144  |
| synchformer    | hi         |        10 |           10 |            0.5   |         -0.0105 |               0.0635 |

Mixed model on the k versions, same form as item 2:

| judge          |   coef |     lo |    hi |        p |
|:---------------|-------:|-------:|------:|---------:|
| syncnet_v2     |  0.625 |  0.414 | 0.836 | 6.53e-09 |
| stable_syncnet |  0.65  |  0.435 | 0.865 | 3.2e-09  |
| synchformer    | -0.102 | -2.72  | 2.52  | 0.939    |

Attributable fraction for k = 1.4 (audio untouched):

| judge          |   threshold |   AF_k140 |
|:---------------|------------:|----------:|
| syncnet_v2     |    5.01     |         0 |
| stable_syncnet |    0.116    |         0 |
| synchformer    |    2.31e-07 |        -0 |

## 6. H4: interventional vs observational slope

Slopes per SD of log lip speed, with 95% CIs (plain OLS, not clustered):

| judge          |   iv_slope |   iv_lo |   iv_hi |   obs_slope |   obs_lo |   obs_hi |   n_intervention |   n_cross_section |
|:---------------|-----------:|--------:|--------:|------------:|---------:|---------:|-----------------:|------------------:|
| syncnet_v2     |      0.502 |  0.417  |   0.586 |       0.604 |   0.423  |    0.786 |              432 |               144 |
| stable_syncnet |      0.113 |  0.0191 |   0.207 |       0.133 |  -0.0674 |    0.333 |              432 |               144 |
| synchformer    |      0.126 |  0.0328 |   0.219 |       0.101 |  -0.0971 |    0.299 |              432 |               144 |

Direct test of equal slopes (z ~ log_lip * source, speaker-clustered): interaction p = 0.363.

## 7. H5: Japanese minus English gap by judge

| judge          |   en_ja_gap |    se |   slope_en |   slope_ja |
|:---------------|------------:|------:|-----------:|-----------:|
| syncnet_v2     |      1.32   | 0.198 |     -0.421 |      2.03  |
| stable_syncnet |      0.781  | 0.256 |     -1.43  |     -0.105 |
| synchformer    |     -0.0869 | 0.257 |     -0.357 |      0.765 |

Ordering test (bootstrap p that SyncNet >= Stable >= Synchformer): 0.107.

## 8. T4 observational model and mediation (MP)

Mixed model at r = 1.0: z ~ language + lip speed + coupling + DOVER + face size + bitrate + fps + speech rate + viseme mix + gender:

| term           |   coef |     lo |    hi |       p |
|:---------------|-------:|-------:|------:|--------:|
| C(group)[T.hi] |  0.307 | -0.68  | 1.29  | 0.542   |
| C(group)[T.ja] | -0.303 | -1.96  | 1.36  | 0.721   |
| C(group)[T.ko] | -0.321 | -1.21  | 0.572 | 0.481   |
| C(group)[T.zh] |  0.295 | -0.629 | 1.22  | 0.531   |
| lip_speed_mp_z |  0.471 |  0.232 | 0.709 | 0.00011 |
| coupling_mp_z  |  0.134 | -0.118 | 0.385 | 0.297   |

Mediation via lip_speed_mp_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)             -1.8492         -3.4800         -0.0952   0.0400
ACME (treated)             -1.8492         -3.4800         -0.0952   0.0400
ADE (control)              -0.6171         -2.0831          1.2642   0.4467
ADE (treated)              -0.6171         -2.0831          1.2642   0.4467
Total effect               -2.4663         -4.0407         -0.9151   0.0067
Prop. mediated (control)    0.7159          0.0268          1.9496   0.0467
Prop. mediated (treated)    0.7159          0.0268          1.9496   0.0467
ACME (average)             -1.8492         -3.4800         -0.0952   0.0400
ADE (average)              -0.6171         -2.0831          1.2642   0.4467
Prop. mediated (average)    0.7159          0.0268          1.9496   0.0467
```

Mediation via coupling_mp_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)              0.1415         -0.3001          0.9442   0.5333
ACME (treated)              0.1415         -0.3001          0.9442   0.5333
ADE (control)              -2.7144         -4.1511         -1.4135   0.0000
ADE (treated)              -2.7144         -4.1511         -1.4135   0.0000
Total effect               -2.5729         -4.0901         -1.2194   0.0000
Prop. mediated (control)   -0.0406         -0.4745          0.1164   0.5333
Prop. mediated (treated)   -0.0406         -0.4745          0.1164   0.5333
ACME (average)              0.1415         -0.3001          0.9442   0.5333
ADE (average)              -2.7144         -4.1511         -1.4135   0.0000
Prop. mediated (average)   -0.0406         -0.4745          0.1164   0.5333
```

Sensitivity: indirect effect with a simulated mediator-outcome residual correlation rho. This is our simple simulation, not the exact Imai medsens algorithm:

|   rho |   indirect_effect |
|------:|------------------:|
|   0   |             -1.8  |
|   0.1 |             -1.86 |
|   0.2 |             -2.03 |
|   0.3 |             -2.27 |

## 9. Measurement check: MediaPipe vs FAN

Pearson correlation of the two lip-speed series at r = 1.0:

| language   |   n |   pearson_r |        p |
|:-----------|----:|------------:|---------:|
| en         |  90 |       0.113 | 0.287    |
| ja         |  81 |       0.353 | 0.00125  |
| ko         |  90 |       0.549 | 2.06e-08 |
| zh         |  81 |       0.177 | 0.114    |
| hi         |  90 |       0.792 | 1.46e-20 |

### 8b. T4 model with FAN measures (FAN)

Mixed model at r = 1.0: z ~ language + lip speed + coupling + DOVER + face size + bitrate + fps + speech rate + viseme mix + gender:

| term            |    coef |      lo |    hi |      p |
|:----------------|--------:|--------:|------:|-------:|
| C(group)[T.hi]  | -0.0867 | -1.14   | 0.966 | 0.872  |
| C(group)[T.ja]  | -1.54   | -3.23   | 0.152 | 0.0744 |
| C(group)[T.ko]  | -0.593  | -1.61   | 0.423 | 0.253  |
| C(group)[T.zh]  | -0.279  | -1.32   | 0.765 | 0.6    |
| lip_speed_fan_z |  0.0868 | -0.213  | 0.387 | 0.57   |
| coupling_fan_z  |  0.317  |  0.0698 | 0.564 | 0.012  |

Mediation via lip_speed_fan_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)              1.1558          0.4522          2.0899      0.0
ACME (treated)              1.1558          0.4522          2.0899      0.0
ADE (control)              -3.6258         -4.8885         -2.5944      0.0
ADE (treated)              -3.6258         -4.8885         -2.5944      0.0
Total effect               -2.4700         -3.6757         -1.1132      0.0
Prop. mediated (control)   -0.4492         -1.4891         -0.1441      0.0
Prop. mediated (treated)   -0.4492         -1.4891         -0.1441      0.0
ACME (average)              1.1558          0.4522          2.0899      0.0
ADE (average)              -3.6258         -4.8885         -2.5944      0.0
Prop. mediated (average)   -0.4492         -1.4891         -0.1441      0.0
```

Mediation via coupling_fan_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)             -0.0352         -0.4537          0.2866     0.84
ACME (treated)             -0.0352         -0.4537          0.2866     0.84
ADE (control)              -2.5559         -3.8988         -1.2875     0.00
ADE (treated)              -2.5559         -3.8988         -1.2875     0.00
Total effect               -2.5910         -3.9915         -1.3705     0.00
Prop. mediated (control)    0.0034         -0.1104          0.1715     0.84
Prop. mediated (treated)    0.0034         -0.1104          0.1715     0.84
ACME (average)             -0.0352         -0.4537          0.2866     0.84
ADE (average)              -2.5559         -3.8988         -1.2875     0.00
Prop. mediated (average)    0.0034         -0.1104          0.1715     0.84
```

Sensitivity: indirect effect with a simulated mediator-outcome residual correlation rho. This is our simple simulation, not the exact Imai medsens algorithm:

|   rho |   indirect_effect |
|------:|------------------:|
|   0   |             1.13  |
|   0.1 |             1.05  |
|   0.2 |             0.817 |
|   0.3 |             0.502 |

## 10. Replication on MultiTalk

_not available (no MultiTalk runs)_

## 11. Holm correction across H1 to H5

| H   |        p |   p_holm |
|:----|---------:|---------:|
| H1  | 3.15e-37 | 1.57e-36 |
| H2  | 0.152    | 0.321    |
| H3  | 6.53e-09 | 2.61e-08 |
| H4  | 0.363    | 0.363    |
| H5  | 0.107    | 0.321    |

Primary judge for H1 to H3 is SyncNet v2, so H2 uses the SyncNet v2 AF p-value. H4 is the equal-slope interaction. H5 is the bootstrap ordering test from item 7.

