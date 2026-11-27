# VoxBlink2 split A shards 3-5, six extra judges (+2 ROI-swap arms), exploratory

All judges pass the validity gate (gate.md). AV-HuBERT scores are not comparable across language-trained models: FRR here is a threshold shift, see swap AUC for discrimination.

Clips scored (true pairs, valid face track) per language and judge:

lang               en   ja   ko   zh
judge                               
wav2lip_expert    177  196  132  244
synchformer_as    177  195  131  243
avh_large_vsr     177  196  132  244
avh_base_en       177  196  132  244
avh_base_vox      177  196  132  244
avh_base_ja       177  196  132  244
avh_base_en_rz    177  196  132  244
avh_base_ja_meta  177  196  132  244

Speakers per language: {'en': 121, 'ja': 133, 'ko': 90, 'zh': 165}
Clips in the shards without a timing row (no face track): {}; face rule exclusions: {'ja': 1}

## FRR at the English 10th percentile, est [95% speaker-bootstrap CI]

| judge | en | ja | ko | zh |
|---|---|---|---|---|
| wav2lip_expert | 0.102 [0.088, 0.105] | 0.092 [0.025, 0.193] | 0.144 [0.053, 0.254] | 0.094 [0.035, 0.170] |
| synchformer_as | 0.102 [0.088, 0.105] | 0.051 [0.016, 0.127] | 0.137 [0.053, 0.227] | 0.111 [0.048, 0.200] |
| avh_large_vsr | 0.102 [0.088, 0.105] | 0.908 [0.702, 0.969] | 0.871 [0.700, 0.961] | 0.766 [0.602, 0.867] |
| avh_base_en | 0.102 [0.088, 0.105] | 0.913 [0.658, 0.979] | 0.841 [0.591, 0.946] | 0.643 [0.367, 0.782] |
| avh_base_vox | 0.102 [0.088, 0.105] | 0.954 [0.858, 0.995] | 0.962 [0.833, 1.000] | 0.852 [0.749, 0.944] |
| avh_base_ja | 0.102 [0.088, 0.105] | 0.077 [0.036, 0.116] | 0.114 [0.044, 0.176] | 0.049 [0.021, 0.089] |
| avh_base_en_rz | 0.102 [0.088, 0.105] | 0.893 [0.697, 0.970] | 0.856 [0.681, 0.939] | 0.652 [0.438, 0.794] |
| avh_base_ja_meta | 0.102 [0.088, 0.105] | 0.061 [0.025, 0.102] | 0.114 [0.055, 0.180] | 0.074 [0.033, 0.123] |

## Gap en minus language, in SD of all true pairs of the judge (positive = lower than English)

| judge | ja | ko | zh |
|---|---|---|---|
| wav2lip_expert | 0.141 [-0.067, 0.348] | 0.001 [-0.240, 0.229] | 0.066 [-0.121, 0.275] |
| synchformer_as | -0.038 [-0.264, 0.183] | 0.192 [-0.060, 0.459] | 0.270 [0.041, 0.491] |
| avh_large_vsr | 1.879 [1.766, 1.987] | 1.829 [1.695, 1.956] | 1.681 [1.557, 1.797] |
| avh_base_en | 1.851 [1.738, 1.960] | 1.811 [1.674, 1.941] | 1.440 [1.303, 1.564] |
| avh_base_vox | 1.940 [1.839, 2.037] | 1.935 [1.819, 2.043] | 1.745 [1.640, 1.849] |
| avh_base_ja | -1.047 [-1.234, -0.849] | -0.139 [-0.314, 0.040] | -0.115 [-0.254, 0.035] |
| avh_base_en_rz | 1.843 [1.726, 1.958] | 1.826 [1.689, 1.948] | 1.456 [1.315, 1.583] |
| avh_base_ja_meta | -1.077 [-1.262, -0.894] | -0.147 [-0.333, 0.044] | -0.144 [-0.287, -0.005] |

## AUC true vs swapped audio

| judge | en | ja | ko | zh |
|---|---|---|---|---|
| wav2lip_expert | 0.613 [0.559, 0.663] | 0.562 [0.511, 0.609] | 0.615 [0.550, 0.678] | 0.612 [0.566, 0.660] |
| synchformer_as | 0.968 [0.939, 0.990] | 0.992 [0.985, 0.997] | 0.956 [0.922, 0.982] | 0.969 [0.950, 0.984] |
| avh_large_vsr | 1.000 [1.000, 1.000] | 0.980 [0.965, 0.991] | 0.982 [0.958, 0.998] | 0.988 [0.974, 0.998] |
| avh_base_en | 1.000 [0.999, 1.000] | 0.987 [0.975, 0.996] | 0.987 [0.971, 0.998] | 0.994 [0.983, 1.000] |
| avh_base_vox | 1.000 [1.000, 1.000] | 0.987 [0.977, 0.995] | 0.987 [0.970, 0.997] | 0.994 [0.985, 1.000] |
| avh_base_ja | 0.988 [0.977, 0.996] | 0.988 [0.978, 0.997] | 0.985 [0.967, 0.998] | 0.989 [0.976, 0.999] |
| avh_base_en_rz | 1.000 [0.999, 1.000] | 0.980 [0.963, 0.993] | 0.983 [0.963, 0.997] | 0.994 [0.984, 1.000] |
| avh_base_ja_meta | 0.994 [0.989, 0.998] | 0.984 [0.970, 0.995] | 0.980 [0.960, 0.993] | 0.990 [0.981, 0.997] |

## Prereg tests (one-sided 95%: the interval's lower end is the bound), est [5%, 95%]

### V1 FRR(ja) - max(FRR(ko), FRR(zh))

- wav2lip_expert: -0.052 [-0.105, +0.016]
- synchformer_as: -0.086 [-0.142, -0.030]
- avh_large_vsr: +0.037 [-0.049, +0.090]
- avh_base_en: +0.072 [-0.008, +0.129]
- avh_base_vox: -0.008 [-0.044, +0.051]
- avh_base_ja: -0.037 [-0.093, +0.023]
- avh_base_en_rz: +0.037 [-0.045, +0.106]
- avh_base_ja_meta: -0.052 [-0.113, -0.006]

### V2 FRR(ja) - FRR(en)

- wav2lip_expert: -0.010 [-0.071, +0.082]
- synchformer_as: -0.050 [-0.078, +0.013]
- avh_large_vsr: +0.806 [+0.633, +0.860]
- avh_base_en: +0.812 [+0.604, +0.872]
- avh_base_vox: +0.852 [+0.784, +0.891]
- avh_base_ja: -0.025 [-0.058, +0.011]
- avh_base_en_rz: +0.791 [+0.623, +0.863]
- avh_base_ja_meta: -0.040 [-0.071, -0.007]

### V3 ordering of the ja gap (SD units)

wav2lip_expert 0.141, synchformer_as -0.038, avh_large_vsr 1.879, avh_base_en 1.851, avh_base_vox 1.940, avh_base_ja -1.047, avh_base_en_rz 1.843, avh_base_ja_meta -1.077
