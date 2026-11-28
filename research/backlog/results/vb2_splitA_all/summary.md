# VoxBlink2 split A, exploratory

Clips scored (true pairs, valid face track) per language and judge:

lang               en   ja   ko   zh
judge                               
syncnet_v2        355  390  265  489
stable_syncnet    355  390  265  489
synchformer       355  390  265  489
synchformer_full  355  390  265  489

Speakers per language: {'en': 189, 'ja': 202, 'ko': 140, 'zh': 253}
Clips in the shards without a timing row (no face track): {'en': 1, 'ja': 1, 'ko': 1, 'zh': 2}; face rule exclusions: {'ja': 2, 'ko': 2, 'zh': 1}

## FRR at the English 10th percentile, est [95% speaker-bootstrap CI]

| judge | en | ja | ko | zh |
|---|---|---|---|---|
| syncnet_v2 | 0.101 [0.094, 0.102] | 0.397 [0.281, 0.530] | 0.408 [0.262, 0.517] | 0.204 [0.117, 0.290] |
| stable_syncnet | 0.101 [0.094, 0.102] | 0.197 [0.123, 0.248] | 0.189 [0.121, 0.263] | 0.104 [0.050, 0.145] |
| synchformer | 0.101 [0.094, 0.102] | 0.131 [0.075, 0.204] | 0.106 [0.061, 0.166] | 0.078 [0.032, 0.116] |
| synchformer_full | 0.101 [0.094, 0.102] | 0.123 [0.057, 0.194] | 0.132 [0.071, 0.185] | 0.072 [0.030, 0.108] |

## Gap en minus language, in SD of all true pairs of the judge (positive = lower than English)

| judge | ja | ko | zh |
|---|---|---|---|
| syncnet_v2 | 1.139 [0.992, 1.278] | 1.073 [0.909, 1.237] | 0.573 [0.422, 0.721] |
| stable_syncnet | 0.392 [0.223, 0.557] | 0.330 [0.145, 0.515] | -0.015 [-0.173, 0.152] |
| synchformer | 0.460 [0.292, 0.625] | 0.194 [0.014, 0.379] | 0.127 [-0.031, 0.281] |
| synchformer_full | 0.358 [0.194, 0.510] | 0.151 [-0.028, 0.323] | 0.043 [-0.117, 0.190] |

## AUC true vs swapped audio

| judge | en | ja | ko | zh |
|---|---|---|---|---|
| syncnet_v2 | 0.989 [0.979, 0.997] | 0.970 [0.950, 0.987] | 0.974 [0.956, 0.989] | 0.992 [0.986, 0.997] |
| stable_syncnet | 0.928 [0.908, 0.947] | 0.875 [0.849, 0.901] | 0.872 [0.840, 0.902] | 0.931 [0.910, 0.950] |
| synchformer | 0.893 [0.867, 0.919] | 0.861 [0.830, 0.889] | 0.883 [0.849, 0.915] | 0.910 [0.887, 0.931] |
| synchformer_full | 0.915 [0.891, 0.937] | 0.887 [0.859, 0.912] | 0.889 [0.856, 0.922] | 0.929 [0.909, 0.949] |

## Prereg tests (one-sided 95%: the interval's lower end is the bound), est [5%, 95%]

### V1 FRR(ja) - max(FRR(ko), FRR(zh))

- syncnet_v2: -0.010 [-0.077, +0.074]
- stable_syncnet: +0.009 [-0.056, +0.056]
- synchformer: +0.025 [-0.025, +0.074]
- synchformer_full: -0.009 [-0.058, +0.049]

### V2 FRR(ja) - FRR(en)

- syncnet_v2: +0.296 [+0.226, +0.407]
- stable_syncnet: +0.096 [+0.035, +0.141]
- synchformer: +0.029 [-0.016, +0.094]
- synchformer_full: +0.022 [-0.034, +0.083]

### V3 ordering of the ja gap (SD units)

syncnet_v2 1.139, stable_syncnet 0.392, synchformer 0.460, synchformer_full 0.358
