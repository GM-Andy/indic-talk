# IndicSync causal study: results

Clips: 577, speakers: 419, scored rows: 20766.

## Headline answers

- **H1 (score rises with r):** SyncNet v2 mixed-model log lip-speed p = 4.38e-256.
- **H2 (AF for Japanese > 0):** SyncNet v2 AF 0.450 (95% CI 0.193 to 0.786, p = 0).
- **H3 (score rises with k):** SyncNet v2 mixed-model p = nan.
- **H4 (interventional = observational slope):** equal-slope interaction p = 0.709.
- **H5 (gap order SyncNet >= Stable >= Synchformer):** gaps syncnet_v2 +1.474, stable_syncnet +0.697, synchformer +0.191; ordering bootstrap p = 0.

## 1. Baseline replication

Clip table, LatentSync rule (LSE-C >= 3 and |offset| <= 6):

| language   |   n |   rejected_column |   latentsync_rule |   LSE_C_table |
|:-----------|----:|------------------:|------------------:|--------------:|
| en         | 127 |            0.0787 |            0.126  |          6.36 |
| ja         | 127 |            0.213  |            0.213  |          4.03 |
| ko         | 109 |            0.0642 |            0.0642 |          5.5  |
| zh         | 125 |            0.08   |            0.08   |          5.71 |
| hi         | 127 |            0.0472 |            0.0709 |          6.21 |

Judges at r = 1.0, shift 0. Threshold = 10th percentile of English null clips (so 90% of English passes); below the threshold counts as rejected:

| judge          | language   |   n |   mean_score |   reject_rate |   threshold_90pct_en |
|:---------------|:-----------|----:|-------------:|--------------:|---------------------:|
| syncnet_v2     | en         | 120 |        6.77  |        0.1    |             4.57     |
| syncnet_v2     | ja         | 118 |        3.95  |        0.661  |             4.57     |
| syncnet_v2     | ko         | 100 |        5.34  |        0.2    |             4.57     |
| syncnet_v2     | zh         | 119 |        5.52  |        0.193  |             4.57     |
| syncnet_v2     | hi         | 120 |        6.13  |        0.15   |             4.57     |
| stable_syncnet | en         | 120 |        0.4   |        0.1    |             0.189    |
| stable_syncnet | ja         | 118 |        0.301 |        0.186  |             0.189    |
| stable_syncnet | ko         | 100 |        0.386 |        0.08   |             0.189    |
| stable_syncnet | zh         | 119 |        0.36  |        0.126  |             0.189    |
| stable_syncnet | hi         | 120 |        0.323 |        0.2    |             0.189    |
| synchformer    | en         | 120 |        0.197 |        0.1    |             6.19e-07 |
| synchformer    | ja         | 118 |        0.152 |        0.0339 |             6.19e-07 |
| synchformer    | ko         | 100 |        0.326 |        0.03   |             6.19e-07 |
| synchformer    | zh         | 119 |        0.3   |        0.0336 |             6.19e-07 |
| synchformer    | hi         | 120 |        0.406 |        0.1    |             6.19e-07 |

## 2. T1 dose-response (H1)

| judge          | language   |   n_clips |   n_speakers |   share_positive |   mean_spearman |   mean_slope_per_log |
|:---------------|:-----------|----------:|-------------:|-----------------:|----------------:|---------------------:|
| syncnet_v2     | en         |       120 |          118 |            0.875 |          0.561  |               2.2    |
| syncnet_v2     | ja         |       118 |           71 |            0.898 |          0.649  |               1.9    |
| syncnet_v2     | ko         |       100 |           42 |            0.88  |          0.57   |               1.81   |
| syncnet_v2     | zh         |       119 |          114 |            0.832 |          0.531  |               1.88   |
| syncnet_v2     | hi         |       120 |           74 |            0.95  |          0.641  |               2.18   |
| stable_syncnet | en         |       120 |          118 |            0.592 |          0.133  |               0.0442 |
| stable_syncnet | ja         |       118 |           71 |            0.703 |          0.312  |               0.0863 |
| stable_syncnet | ko         |       100 |           42 |            0.58  |          0.158  |               0.0544 |
| stable_syncnet | zh         |       119 |          114 |            0.496 |          0.0487 |               0.0162 |
| stable_syncnet | hi         |       120 |           74 |            0.542 |          0.0966 |               0.0401 |
| synchformer    | en         |       120 |          118 |            0.78  |          0.186  |               0.167  |
| synchformer    | ja         |       118 |           71 |            0.661 |          0.139  |               0.225  |
| synchformer    | ko         |       100 |           42 |            0.7   |          0.157  |               0.228  |
| synchformer    | zh         |       119 |          114 |            0.697 |          0.159  |               0.187  |
| synchformer    | hi         |       120 |           74 |            0.675 |          0.117  |               0.239  |

Mixed model: z(score) ~ log_lip * language, (1|speaker) + (1|clip). A positive log_lip coefficient means faster lips score higher:

| judge          |   coef |     lo |    hi |         p |
|:---------------|-------:|-------:|------:|----------:|
| syncnet_v2     |  1.23  | 1.16   | 1.3   | 4.38e-256 |
| stable_syncnet |  0.269 | 0.189  | 0.35  | 5.55e-11  |
| synchformer    |  0.334 | 0.0441 | 0.624 | 0.0239    |

## 3. Attributable fraction (H2)

AF = (FRR_lang,null - FRR_lang,fast) / (FRR_ja,null - FRR_en,null). Speaker-cluster bootstrap, 2,000 reps. The second row is the mirror control: slowing English should give a negative AF:

| judge          | contrast          |   threshold |      AF |   boot_median |   CI_low |   CI_high |     p |
|:---------------|:------------------|------------:|--------:|--------------:|---------:|----------:|------:|
| syncnet_v2     | ja sped up r=1.32 |    3.68     |  0.45   |        0.45   |   0.193  |    0.786  | 0     |
| syncnet_v2     | en slowed r=0.76  |    3.68     |  0.0266 |        0.0266 |  -0.0648 |    0.0588 | 0.932 |
| stable_syncnet | ja sped up r=1.32 |    0.161    |  0.273  |        0.273  |  -0.741  |    2.99   | 0.235 |
| stable_syncnet | en slowed r=0.76  |    0.161    |  0.307  |        0.307  |  -1.18   |    3.65   | 0.599 |
| synchformer    | ja sped up r=1.32 |    1.85e-07 | -0.326  |       -0.326  |  -1.36   |    0.0687 | 0.162 |
| synchformer    | en slowed r=0.76  |    1.85e-07 |  1.07   |        1.07   |   0.189  |    2.89   | 0.014 |

SyncNet v2 under the deployed LatentSync rule (LSE-C >= 3 and |offset| <= 6): AF = 0.673 (FRR ja null 0.412, ja r=1.32 0.184, en null 0.072). Point estimate only, no CI.

## 4. Offset accuracy (|predicted - true| <= 1 frame)

| judge          | language   | version   |   n |   accuracy |
|:---------------|:-----------|:----------|----:|-----------:|
| syncnet_v2     | en         | r1null    | 360 |     0.567  |
| syncnet_v2     | en         | r132      | 360 |     0.767  |
| syncnet_v2     | en         | r076      | 360 |     0.433  |
| syncnet_v2     | ja         | r1null    | 354 |     0.59   |
| syncnet_v2     | ja         | r132      | 354 |     0.836  |
| syncnet_v2     | ja         | r076      | 354 |     0.523  |
| syncnet_v2     | ko         | r1null    | 300 |     0.453  |
| syncnet_v2     | ko         | r132      | 300 |     0.74   |
| syncnet_v2     | ko         | r076      | 300 |     0.37   |
| syncnet_v2     | zh         | r1null    | 357 |     0.515  |
| syncnet_v2     | zh         | r132      | 357 |     0.714  |
| syncnet_v2     | zh         | r076      | 357 |     0.429  |
| syncnet_v2     | hi         | r1null    | 360 |     0.486  |
| syncnet_v2     | hi         | r132      | 360 |     0.658  |
| syncnet_v2     | hi         | r076      | 360 |     0.4    |
| stable_syncnet | en         | r1null    | 360 |     0.547  |
| stable_syncnet | en         | r132      | 360 |     0.744  |
| stable_syncnet | en         | r076      | 360 |     0.458  |
| stable_syncnet | ja         | r1null    | 354 |     0.593  |
| stable_syncnet | ja         | r132      | 354 |     0.833  |
| stable_syncnet | ja         | r076      | 354 |     0.517  |
| stable_syncnet | ko         | r1null    | 300 |     0.493  |
| stable_syncnet | ko         | r132      | 300 |     0.713  |
| stable_syncnet | ko         | r076      | 300 |     0.37   |
| stable_syncnet | zh         | r1null    | 357 |     0.543  |
| stable_syncnet | zh         | r132      | 357 |     0.686  |
| stable_syncnet | zh         | r076      | 357 |     0.384  |
| stable_syncnet | hi         | r1null    | 360 |     0.469  |
| stable_syncnet | hi         | r132      | 360 |     0.642  |
| stable_syncnet | hi         | r076      | 360 |     0.367  |
| synchformer    | en         | r1null    | 360 |     0.05   |
| synchformer    | en         | r132      | 354 |     0.0706 |
| synchformer    | en         | r076      | 360 |     0.0639 |
| synchformer    | ja         | r1null    | 354 |     0.0367 |
| synchformer    | ja         | r132      | 354 |     0.0763 |
| synchformer    | ja         | r076      | 354 |     0.0565 |
| synchformer    | ko         | r1null    | 300 |     0.09   |
| synchformer    | ko         | r132      | 300 |     0.12   |
| synchformer    | ko         | r076      | 300 |     0.0967 |
| synchformer    | zh         | r1null    | 357 |     0.0812 |
| synchformer    | zh         | r132      | 357 |     0.112  |
| synchformer    | zh         | r076      | 357 |     0.0924 |
| synchformer    | hi         | r1null    | 360 |     0.117  |
| synchformer    | hi         | r132      | 360 |     0.164  |
| synchformer    | hi         | r076      | 360 |     0.125  |

## 5. T2 visual motion scaling (H3)

| judge          | language   |   n_clips |   n_speakers |   share_positive |   mean_spearman |   mean_slope_per_log |
|:---------------|:-----------|----------:|-------------:|-----------------:|----------------:|---------------------:|
| syncnet_v2     | en         |         0 |            0 |              nan |             nan |                  nan |
| syncnet_v2     | ja         |         0 |            0 |              nan |             nan |                  nan |
| syncnet_v2     | ko         |         0 |            0 |              nan |             nan |                  nan |
| syncnet_v2     | zh         |         0 |            0 |              nan |             nan |                  nan |
| syncnet_v2     | hi         |         0 |            0 |              nan |             nan |                  nan |
| stable_syncnet | en         |         0 |            0 |              nan |             nan |                  nan |
| stable_syncnet | ja         |         0 |            0 |              nan |             nan |                  nan |
| stable_syncnet | ko         |         0 |            0 |              nan |             nan |                  nan |
| stable_syncnet | zh         |         0 |            0 |              nan |             nan |                  nan |
| stable_syncnet | hi         |         0 |            0 |              nan |             nan |                  nan |
| synchformer    | en         |         0 |            0 |              nan |             nan |                  nan |
| synchformer    | ja         |         0 |            0 |              nan |             nan |                  nan |
| synchformer    | ko         |         0 |            0 |              nan |             nan |                  nan |
| synchformer    | zh         |         0 |            0 |              nan |             nan |                  nan |
| synchformer    | hi         |         0 |            0 |              nan |             nan |                  nan |

Mixed model on the k versions, same form as item 2:

_not available_

Attributable fraction for k = 1.4 (audio untouched):

_not available_

## 6. H4: interventional vs observational slope

Slopes per SD of log lip speed, with 95% CIs (plain OLS, not clustered):

| judge          |   iv_slope |   iv_lo |   iv_hi |   obs_slope |    obs_lo |   obs_hi |   n_intervention |   n_cross_section |
|:---------------|-----------:|--------:|--------:|------------:|----------:|---------:|-----------------:|------------------:|
| syncnet_v2     |     0.507  |  0.484  |  0.531  |      0.521  |  0.477    |    0.566 |             5193 |              1731 |
| stable_syncnet |     0.166  |  0.139  |  0.193  |      0.178  |  0.128    |    0.229 |             5193 |              1731 |
| synchformer    |     0.0686 |  0.0411 |  0.0961 |      0.0498 | -0.000907 |    0.101 |             5187 |              1731 |

Direct test of equal slopes (z ~ log_lip * source, speaker-clustered): interaction p = 0.709.

## 7. H5: Japanese minus English gap by judge

| judge          |   en_ja_gap |     se |   slope_en |   slope_ja |
|:---------------|------------:|-------:|-----------:|-----------:|
| syncnet_v2     |       1.47  | 0.0622 |     0.82   |      0.632 |
| stable_syncnet |       0.697 | 0.0653 |     0.356  |      0.125 |
| synchformer    |       0.191 | 0.0661 |    -0.0271 |      0.233 |

Ordering test (bootstrap p that SyncNet >= Stable >= Synchformer): 0.

## 8. T4 observational model and mediation (MP)

Mixed model at r = 1.0: z ~ language + lip speed + coupling + DOVER + face size + bitrate + fps + speech rate + viseme mix + gender:

| term           |    coef |      lo |     hi |        p |
|:---------------|--------:|--------:|-------:|---------:|
| C(group)[T.hi] | -0.502  | -0.757  | -0.247 | 0.000116 |
| C(group)[T.ja] | -1.34   | -1.55   | -1.12  | 4.64e-34 |
| C(group)[T.ko] | -0.744  | -0.988  | -0.501 | 2e-09    |
| C(group)[T.zh] | -0.528  | -0.741  | -0.316 | 1.11e-06 |
| lip_speed_mp_z |  0.334  |  0.266  |  0.403 | 1e-21    |
| coupling_mp_z  |  0.0953 |  0.0311 |  0.159 | 0.00361  |

Mediation via lip_speed_mp_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)             -0.3414         -0.4524         -0.2433      0.0
ACME (treated)             -0.3414         -0.4524         -0.2433      0.0
ADE (control)              -1.3145         -1.4850         -1.1724      0.0
ADE (treated)              -1.3145         -1.4850         -1.1724      0.0
Total effect               -1.6559         -1.8263         -1.5032      0.0
Prop. mediated (control)    0.2060          0.1476          0.2635      0.0
Prop. mediated (treated)    0.2060          0.1476          0.2635      0.0
ACME (average)             -0.3414         -0.4524         -0.2433      0.0
ADE (average)              -1.3145         -1.4850         -1.1724      0.0
Prop. mediated (average)    0.2060          0.1476          0.2635      0.0
```

Mediation via coupling_mp_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)             -0.0664         -0.1104         -0.0244      0.0
ACME (treated)             -0.0664         -0.1104         -0.0244      0.0
ADE (control)              -1.5855         -1.7583         -1.4110      0.0
ADE (treated)              -1.5855         -1.7583         -1.4110      0.0
Total effect               -1.6519         -1.8135         -1.4956      0.0
Prop. mediated (control)    0.0392          0.0152          0.0659      0.0
Prop. mediated (treated)    0.0392          0.0152          0.0659      0.0
ACME (average)             -0.0664         -0.1104         -0.0244      0.0
ADE (average)              -1.5855         -1.7583         -1.4110      0.0
Prop. mediated (average)    0.0392          0.0152          0.0659      0.0
```

Sensitivity: indirect effect with a simulated mediator-outcome residual correlation rho. This is our simple simulation, not the exact Imai medsens algorithm:

|   rho |   indirect_effect |
|------:|------------------:|
|   0   |            -0.345 |
|   0.1 |            -0.351 |
|   0.2 |            -0.37  |
|   0.3 |            -0.4   |

## 9. Measurement check: MediaPipe vs FAN

Pearson correlation of the two lip-speed series at r = 1.0:

| language   |    n |   pearson_r |        p |
|:-----------|-----:|------------:|---------:|
| en         | 1080 |       0.5   | 2.89e-69 |
| ja         | 1062 |       0.42  | 1.61e-46 |
| ko         |  900 |       0.368 | 3.54e-30 |
| zh         | 1071 |       0.41  | 1.38e-44 |
| hi         | 1080 |       0.34  | 1.19e-30 |

### 8b. T4 model with FAN measures (FAN)

Mixed model at r = 1.0: z ~ language + lip speed + coupling + DOVER + face size + bitrate + fps + speech rate + viseme mix + gender:

| term            |   coef |      lo |     hi |        p |
|:----------------|-------:|--------:|-------:|---------:|
| C(group)[T.hi]  | -0.542 | -0.813  | -0.271 | 8.91e-05 |
| C(group)[T.ja]  | -1.57  | -1.79   | -1.34  | 1.86e-43 |
| C(group)[T.ko]  | -0.958 | -1.21   | -0.704 | 1.48e-13 |
| C(group)[T.zh]  | -0.673 | -0.895  | -0.45  | 3.35e-09 |
| lip_speed_fan_z |  0.152 |  0.0816 |  0.223 | 2.44e-05 |
| coupling_fan_z  |  0.113 |  0.0448 |  0.181 | 0.00116  |

Mediation via lip_speed_fan_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)             -0.0672         -0.1281         -0.0204      0.0
ACME (treated)             -0.0672         -0.1281         -0.0204      0.0
ADE (control)              -1.5897         -1.7502         -1.4245      0.0
ADE (treated)              -1.5897         -1.7502         -1.4245      0.0
Total effect               -1.6569         -1.8245         -1.4908      0.0
Prop. mediated (control)    0.0395          0.0124          0.0762      0.0
Prop. mediated (treated)    0.0395          0.0124          0.0762      0.0
ACME (average)             -0.0672         -0.1281         -0.0204      0.0
ADE (average)              -1.5897         -1.7502         -1.4245      0.0
Prop. mediated (average)    0.0395          0.0124          0.0762      0.0
```

Mediation via coupling_fan_z (statsmodels Mediation, 300 bootstrap reps; exposure = Japanese vs English):

```
                          Estimate  Lower CI bound  Upper CI bound  P-value
ACME (control)             -0.0142         -0.0429          0.0132     0.32
ACME (treated)             -0.0142         -0.0429          0.0132     0.32
ADE (control)              -1.6463         -1.7930         -1.4652     0.00
ADE (treated)              -1.6463         -1.7930         -1.4652     0.00
Total effect               -1.6604         -1.8018         -1.4808     0.00
Prop. mediated (control)    0.0078         -0.0081          0.0257     0.32
Prop. mediated (treated)    0.0078         -0.0081          0.0257     0.32
ACME (average)             -0.0142         -0.0429          0.0132     0.32
ADE (average)              -1.6463         -1.7930         -1.4652     0.00
Prop. mediated (average)    0.0078         -0.0081          0.0257     0.32
```

Sensitivity: indirect effect with a simulated mediator-outcome residual correlation rho. This is our simple simulation, not the exact Imai medsens algorithm:

|   rho |   indirect_effect |
|------:|------------------:|
|   0   |           -0.0669 |
|   0.1 |           -0.0695 |
|   0.2 |           -0.0775 |
|   0.3 |           -0.0898 |

## 10. Replication on MultiTalk

_not available (no MultiTalk runs)_

## 11. Holm correction across H1 to H5

| H   |         p |    p_holm |
|:----|----------:|----------:|
| H1  | 4.38e-256 | 8.75e-256 |
| H2  | 0         | 0         |
| H4  | 0.709     | 0.709     |
| H5  | 0         | 0         |

Primary judge for H1 to H3 is SyncNet v2, so H2 uses the SyncNet v2 AF p-value. H4 is the equal-slope interaction. H5 is the bootstrap ordering test from item 7.

