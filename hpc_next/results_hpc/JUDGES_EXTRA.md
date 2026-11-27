# PREREG_JUDGES results

577 clips, 419 speakers. 95% CIs from a speaker-clustered bootstrap (2000 resamples).

## Validity gate
| judge            | rule                               |   rate | passes   |   median_pred_at_shift0 |   clips |
|:-----------------|:-----------------------------------|-------:|:---------|------------------------:|--------:|
| avh_base_en      | tracks +-2 frame shift (all langs) |  0.997 | True     |                       2 |     577 |
| avh_base_en_rz   | tracks +-2 frame shift (all langs) |  0.998 | True     |                       2 |     577 |
| avh_base_ja      | tracks +-2 frame shift (all langs) |  0.991 | True     |                       3 |     577 |
| avh_base_ja_meta | tracks +-2 frame shift (all langs) |  0.991 | True     |                       3 |     577 |
| avh_base_vox     | tracks +-2 frame shift (all langs) |  0.995 | True     |                       2 |     577 |
| avh_large_vsr    | tracks +-2 frame shift (all langs) |  0.997 | True     |                       3 |     577 |
| stable_syncnet   | tracks +-2 frame shift (all langs) |  0.997 | True     |                       1 |     577 |
| synchformer      | en shift 0 within 1 class          |  0.942 | True     |                       5 |     577 |
| synchformer_as   | en shift 0 within 1 class          |  1     | True     |                       0 |     577 |
| syncnet_v2       | tracks +-2 frame shift (all langs) |  0.995 | True     |                       1 |     577 |
| wav2lip_expert   | tracks +-2 frame shift (all langs) |  0.676 | True     |                       1 |     577 |

## J1: Japanese excess rejection at the English 10% cutoff (r100, shift 0)
| judge            |   value |     lo |    hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|------:|---------:|------------:|
| avh_base_en      |   0.337 |  0.197 | 0.469 |    0     |         nan |
| avh_base_en_rz   |   0.327 |  0.218 | 0.485 |    0     |         nan |
| avh_base_ja      |   0.06  | -0.011 | 0.127 |    0.118 |         nan |
| avh_base_ja_meta |   0.037 | -0.029 | 0.105 |    0.321 |         nan |
| avh_base_vox     |   0.258 |  0.145 | 0.425 |    0     |         nan |
| avh_large_vsr    |   0.235 |  0.153 | 0.389 |    0     |           0 |
| stable_syncnet   |   0.048 | -0.055 | 0.136 |    0.46  |         nan |
| synchformer      |  -0.022 | -0.079 | 0.018 |    0.196 |         nan |
| synchformer_as   |  -0.006 | -0.089 | 0.087 |    0.899 |           1 |
| syncnet_v2       |   0.481 |  0.342 | 0.597 |    0     |         nan |
| wav2lip_expert   |   0.031 | -0.054 | 0.12  |    0.584 |           1 |

Japanese rejection rate
| judge            |   value |    lo |    hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|------:|------:|---------:|------------:|
| avh_base_en      |   0.924 | 0.706 | 1     |    0     |         nan |
| avh_base_en_rz   |   0.949 | 0.678 | 0.992 |    0     |         nan |
| avh_base_ja      |   0.119 | 0.05  | 0.19  |    0     |         nan |
| avh_base_ja_meta |   0.102 | 0.038 | 0.179 |    0     |         nan |
| avh_base_vox     |   0.975 | 0.716 | 1     |    0     |         nan |
| avh_large_vsr    |   0.949 | 0.792 | 0.991 |    0     |         nan |
| stable_syncnet   |   0.186 | 0.091 | 0.321 |    0     |         nan |
| synchformer      |   0.034 | 0.007 | 0.11  |    0.05  |         nan |
| synchformer_as   |   0.127 | 0.045 | 0.215 |    0.003 |         nan |
| syncnet_v2       |   0.661 | 0.465 | 0.865 |    0     |         nan |
| wav2lip_expert   |   0.169 | 0.069 | 0.274 |    0     |         nan |

## en minus ja gap, SD (r1null, shift 0)
| judge            |   value |     lo |     hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|-------:|---------:|------------:|
| avh_base_en      |   1.874 |  1.672 |  2.091 |    0     |         nan |
| avh_base_en_rz   |   1.872 |  1.667 |  2.093 |    0     |         nan |
| avh_base_ja      |  -0.677 | -1.051 | -0.343 |    0     |         nan |
| avh_base_ja_meta |  -0.633 | -0.995 | -0.308 |    0.001 |         nan |
| avh_base_vox     |   2.042 |  1.846 |  2.242 |    0     |         nan |
| avh_large_vsr    |   1.924 |  1.727 |  2.129 |    0     |         nan |
| stable_syncnet   |   0.695 |  0.452 |  0.924 |    0     |         nan |
| synchformer      |   0.113 | -0.08  |  0.302 |    0.262 |         nan |
| synchformer_as   |   0.276 |  0.022 |  0.529 |    0.036 |         nan |
| syncnet_v2       |   1.476 |  1.262 |  1.702 |    0     |         nan |
| wav2lip_expert   |   0.267 |  0.02  |  0.51  |    0.028 |         nan |

## J2: d_ja = z(ja) - z(hi, ko, zh), per judge
| judge            |   value |     lo |     hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|-------:|---------:|------------:|
| avh_base_en      |  -0.584 | -0.714 | -0.456 |    0     |         nan |
| avh_base_en_rz   |  -0.585 | -0.719 | -0.454 |    0     |         nan |
| avh_base_ja      |   0.457 |  0.133 |  0.821 |    0.006 |         nan |
| avh_base_ja_meta |   0.403 |  0.082 |  0.759 |    0.016 |         nan |
| avh_base_vox     |  -0.611 | -0.74  | -0.474 |    0     |         nan |
| avh_large_vsr    |  -0.549 | -0.68  | -0.415 |    0     |         nan |
| stable_syncnet   |  -0.353 | -0.555 | -0.146 |    0.001 |         nan |
| synchformer      |  -0.377 | -0.548 | -0.185 |    0     |         nan |
| synchformer_as   |  -0.124 | -0.353 |  0.09  |    0.266 |         nan |
| syncnet_v2       |  -0.847 | -1.025 | -0.669 |    0     |         nan |
| wav2lip_expert   |  -0.112 | -0.265 |  0.061 |    0.18  |         nan |

J2 effects (difference of d_ja between models)
| judge                        |   value |     lo |    hi |   p_boot |   p_holm_J1 |
|:-----------------------------|--------:|-------:|------:|---------:|------------:|
| avh_base_ja-avh_base_en      |   1.041 |  0.775 | 1.334 |    0     |         nan |
| avh_base_vox-avh_base_en     |  -0.027 | -0.093 | 0.043 |    0.464 |         nan |
| avh_base_ja-avh_base_vox     |   1.068 |  0.786 | 1.388 |    0     |         nan |
| avh_base_ja-avh_base_en_rz   |   1.043 |  0.78  | 1.338 |    0     |         nan |
| avh_base_ja_meta-avh_base_en |   0.987 |  0.719 | 1.269 |    0     |         nan |

## J3: z(r132) - z(r1null), shift 0, per language
en
| judge            |   value |     lo |     hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|-------:|---------:|------------:|
| avh_base_en      |   0.327 |  0.26  |  0.393 |    0     |         nan |
| avh_base_en_rz   |   0.332 |  0.268 |  0.395 |    0     |         nan |
| avh_base_ja      |   0.182 |  0.116 |  0.25  |    0     |         nan |
| avh_base_ja_meta |   0.163 |  0.094 |  0.232 |    0     |         nan |
| avh_base_vox     |  -0.175 | -0.229 | -0.117 |    0     |         nan |
| avh_large_vsr    |  -0.045 | -0.132 |  0.038 |    0.293 |         nan |
| stable_syncnet   |   0.275 |  0.228 |  0.32  |    0     |         nan |
| synchformer      |   0.153 |  0.084 |  0.216 |    0     |         nan |
| synchformer_as   |   0.681 |  0.562 |  0.796 |    0     |         nan |
| syncnet_v2       |   0.596 |  0.551 |  0.638 |    0     |         nan |
| wav2lip_expert   |   0.491 |  0.367 |  0.611 |    0     |         nan |

ja
| judge            |   value |     lo |     hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|-------:|---------:|------------:|
| avh_base_en      |   0.175 |  0.141 |  0.21  |    0     |         nan |
| avh_base_en_rz   |   0.176 |  0.141 |  0.212 |    0     |         nan |
| avh_base_ja      |   0.24  |  0.135 |  0.35  |    0     |         nan |
| avh_base_ja_meta |   0.249 |  0.153 |  0.342 |    0     |         nan |
| avh_base_vox     |  -0.111 | -0.143 | -0.078 |    0     |         nan |
| avh_large_vsr    |  -0.03  | -0.064 |  0.007 |    0.089 |         nan |
| stable_syncnet   |   0.346 |  0.283 |  0.402 |    0     |         nan |
| synchformer      |   0.255 |  0.144 |  0.357 |    0     |         nan |
| synchformer_as   |   0.722 |  0.633 |  0.807 |    0     |         nan |
| syncnet_v2       |   0.441 |  0.405 |  0.475 |    0     |         nan |
| wav2lip_expert   |   0.477 |  0.36  |  0.588 |    0     |         nan |

hi
| judge            |   value |     lo |     hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|-------:|---------:|------------:|
| avh_base_en      |   0.335 |  0.298 |  0.375 |    0     |         nan |
| avh_base_en_rz   |   0.316 |  0.273 |  0.361 |    0     |         nan |
| avh_base_ja      |   0.277 |  0.207 |  0.347 |    0     |         nan |
| avh_base_ja_meta |   0.249 |  0.19  |  0.309 |    0     |         nan |
| avh_base_vox     |  -0.099 | -0.153 | -0.045 |    0     |         nan |
| avh_large_vsr    |   0.039 | -0.024 |  0.101 |    0.215 |         nan |
| stable_syncnet   |   0.211 |  0.158 |  0.261 |    0     |         nan |
| synchformer      |   0.325 |  0.232 |  0.417 |    0     |         nan |
| synchformer_as   |   0.447 |  0.281 |  0.608 |    0     |         nan |
| syncnet_v2       |   0.66  |  0.616 |  0.704 |    0     |         nan |
| wav2lip_expert   |   0.372 |  0.275 |  0.472 |    0     |         nan |

ko
| judge            |   value |     lo |     hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|-------:|---------:|------------:|
| avh_base_en      |   0.235 |  0.2   |  0.266 |    0     |         nan |
| avh_base_en_rz   |   0.248 |  0.214 |  0.282 |    0     |         nan |
| avh_base_ja      |   0.202 |  0.116 |  0.289 |    0     |         nan |
| avh_base_ja_meta |   0.124 |  0.051 |  0.198 |    0     |         nan |
| avh_base_vox     |  -0.15  | -0.189 | -0.111 |    0     |         nan |
| avh_large_vsr    |  -0.01  | -0.042 |  0.024 |    0.562 |         nan |
| stable_syncnet   |   0.348 |  0.303 |  0.395 |    0     |         nan |
| synchformer      |   0.195 |  0.121 |  0.271 |    0     |         nan |
| synchformer_as   |   0.751 |  0.613 |  0.891 |    0     |         nan |
| syncnet_v2       |   0.523 |  0.486 |  0.56  |    0     |         nan |
| wav2lip_expert   |   0.679 |  0.592 |  0.779 |    0     |         nan |

zh
| judge            |   value |     lo |     hi |   p_boot |   p_holm_J1 |
|:-----------------|--------:|-------:|-------:|---------:|------------:|
| avh_base_en      |   0.215 |  0.18  |  0.251 |    0     |         nan |
| avh_base_en_rz   |   0.25  |  0.217 |  0.281 |    0     |         nan |
| avh_base_ja      |   0.315 |  0.238 |  0.389 |    0     |         nan |
| avh_base_ja_meta |   0.288 |  0.215 |  0.359 |    0     |         nan |
| avh_base_vox     |  -0.161 | -0.195 | -0.129 |    0     |         nan |
| avh_large_vsr    |  -0.073 | -0.116 | -0.026 |    0.003 |         nan |
| stable_syncnet   |   0.244 |  0.191 |  0.294 |    0     |         nan |
| synchformer      |   0.226 |  0.151 |  0.293 |    0     |         nan |
| synchformer_as   |   0.512 |  0.401 |  0.621 |    0     |         nan |
| syncnet_v2       |   0.548 |  0.504 |  0.592 |    0     |         nan |
| wav2lip_expert   |   0.507 |  0.406 |  0.613 |    0     |         nan |

## Run notes
- Run: hpcq job judges-extra-full-2 (3 shards, one RTX slice, 33 min), commit baf1327. Scores: judges_extra.csv.
- No judge was dropped by the validity gate. Wav2Lip passes at 0.68 (gate 0.60), the weakest.
- Coverage at r100, shift 0: all judges score 99% or more of clips in every language, except Synchformer AS, which cannot score clips under 5 s (4 clips in ko, 2 to 4 in the others).
- Deviations from the prereg: none in code or thresholds. z for SyncNet/StableSyncNet/Synchformer uses the rate-arm basis here (SyncNet gap reads 1.48, HEADLINE_CHECK has 1.44).
- Holm in J1 covers the three Family A judges only; other rows are descriptive.
