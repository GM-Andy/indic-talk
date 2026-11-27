# VoxBlink2 split A, exploratory

Clips scored (true pairs, valid face track) per language and judge:

lang               en   ja   ko   zh
judge                               
syncnet_v2        177  196  131  243
stable_syncnet    177  196  131  243
synchformer       177  196  131  243
synchformer_full  177  196  131  243

Speakers per language: {'en': 121, 'ja': 134, 'ko': 90, 'zh': 165}
Clips in the shards without a timing row (no face track): {'ko': 1, 'zh': 2}; face rule exclusions: {'ja': 1, 'ko': 1, 'zh': 1}

## FRR at the English 10th percentile, est [95% speaker-bootstrap CI]

| judge | en | ja | ko | zh |
|---|---|---|---|---|
| syncnet_v2 | 0.102 [0.088, 0.105] | 0.403 [0.292, 0.581] | 0.374 [0.263, 0.537] | 0.198 [0.121, 0.359] |
| stable_syncnet | 0.102 [0.087, 0.105] | 0.204 [0.119, 0.269] | 0.183 [0.071, 0.285] | 0.115 [0.033, 0.165] |
| synchformer | 0.102 [0.088, 0.105] | 0.128 [0.055, 0.245] | 0.084 [0.030, 0.150] | 0.062 [0.017, 0.122] |
| synchformer_full | 0.102 [0.088, 0.105] | 0.112 [0.044, 0.261] | 0.092 [0.016, 0.187] | 0.041 [0.008, 0.142] |

## Gap en minus language, in SD of all true pairs of the judge (positive = lower than English)

| judge | ja | ko | zh |
|---|---|---|---|
| syncnet_v2 | 1.179 [0.982, 1.361] | 1.110 [0.906, 1.321] | 0.649 [0.440, 0.850] |
| stable_syncnet | 0.465 [0.243, 0.688] | 0.354 [0.111, 0.599] | -0.003 [-0.223, 0.228] |
| synchformer | 0.550 [0.348, 0.761] | 0.160 [-0.067, 0.414] | 0.119 [-0.086, 0.328] |
| synchformer_full | 0.478 [0.257, 0.697] | 0.168 [-0.061, 0.395] | 0.109 [-0.096, 0.305] |

## AUC true vs swapped audio

| judge | en | ja | ko | zh |
|---|---|---|---|---|
| syncnet_v2 | 0.992 [0.980, 0.999] | 0.972 [0.948, 0.990] | 0.983 [0.965, 0.996] | 0.992 [0.983, 0.998] |
| stable_syncnet | 0.923 [0.893, 0.952] | 0.866 [0.830, 0.901] | 0.904 [0.866, 0.939] | 0.937 [0.910, 0.963] |
| synchformer | 0.900 [0.867, 0.933] | 0.840 [0.795, 0.880] | 0.908 [0.864, 0.949] | 0.909 [0.877, 0.940] |
| synchformer_full | 0.915 [0.881, 0.945] | 0.860 [0.818, 0.898] | 0.906 [0.861, 0.945] | 0.926 [0.895, 0.953] |

## Prereg tests (one-sided 95%: the interval's lower end is the bound), est [5%, 95%]

### V1 FRR(ja) - max(FRR(ko), FRR(zh))

- syncnet_v2: +0.029 [-0.065, +0.133]
- stable_syncnet: +0.021 [-0.056, +0.099]
- synchformer: +0.044 [-0.025, +0.115]
- synchformer_full: +0.021 [-0.026, +0.099]

### V2 FRR(ja) - FRR(en)

- syncnet_v2: +0.301 [+0.223, +0.450]
- stable_syncnet: +0.102 [+0.032, +0.159]
- synchformer: +0.026 [-0.036, +0.126]
- synchformer_full: +0.011 [-0.047, +0.137]

### V3 ordering of the ja gap (SD units)

syncnet_v2 1.179, stable_syncnet 0.465, synchformer 0.550, synchformer_full 0.478
