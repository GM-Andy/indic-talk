# Cluster fairness_calib: general mechanism and precedents

Depth is what I actually read. Two full reads (fetched text, not appendices for Hong), the rest abstract or summary.

| id | what | judge use | languages | depth |
|---|---|---|---|---|
| arxiv_2010.14134 | Jones et al., selective classification widens group gaps | none (confidence threshold) | English text | full |
| arxiv_2405.08209 | Hong et al., CLIP-score filter pass rates by group in DataComp | learned scorer as threshold filter | English 0.48 pass vs 0.30 overall | full |
| arxiv_2404.04125 | Udandarao, concept frequency drives zero-shot | none | not stated | abstract |
| arxiv_2304.14108 | DataComp, CLIP-score filtering as practice | filter | not stated | abstract |
| arxiv_2311.03449 | LAION hate audit, image NSFW filter misses text | filter | not stated | abstract |
| arxiv_2201.10474 | GPT-3 quality filter favours rich, urban schools | learned filter | US English | abstract |
| arxiv_2104.08758 | C4 blocklist removes minority text | rule filter | English | abstract |
| arxiv_2109.07445 | Detoxifying LMs cuts dialect coverage | classifier filter | English | abstract |
| nist_ir8280_2019 | NIST FRVT demographics, 189 algorithms | none | n/a | skim |
| arxiv_2106.03761 | FairCal, post-hoc calibration for face verification | none | n/a | abstract |
| arxiv_2407.14087 | Z/T-norm for demographic fairness, face (not speaker) | none | n/a | abstract |
| arxiv_2002.03592 | Fair score normalisation, face | none | n/a | abstract |
| arxiv_2110.09150 | Cross-lingual speaker score shift, language-aware calibration | none | VoxSRC-21 | abstract |
| matejka_interspeech2017 | AS-norm in multilingual speaker recognition | none | multilingual | abstract |
| mandasari_taslp2013 | Duration quality measure functions for calibration | none | not stated | abstract |
| arxiv_2201.09486 | Bias in speaker recognition (VoxCeleb) | none | nationality | abstract |
| koenecke_pnas2020 | ASR racial disparities | none | US English | abstract, numbers unverified |
| arxiv_2502.06600 | Multilingual CLIPScore evaluation | learned metric | multilingual | abstract |
| arxiv_2410.01888 | Conformal sets cause disparate impact | none | n/a | abstract |

## What this cluster means for us
- Established: a fixed threshold on a shared score gives group-dependent errors when score distributions differ by group (NIST IR 8280 for faces, Jones for abstention). We cite it, we do not claim it.
- Jones gives the abstention-disparity mechanism but through group accuracy gaps. Our mechanism is evidence quantity (lip motion, language familiarity) inside the confidence. Neither Jones nor the face papers state "confidence also measures evidence amount".
- Closest precedent for evidence amount in a score: Mandasari 2013 (duration-aware calibration) and Thienpondt 2021 (language-aware calibration, 11.7 percent relative gain). Cite both.
- Cohort score normalisation is old (AS-norm, Matejka 2017) and already used for demographic fairness in faces (Linghu 2024, Terhorst 2020, FairCal). Our fix must be presented as applying a known idea to sync judges. Linghu also reports plain Z/T-norm failing at high-security operating points, so check this on our thresholds.
- Precedent for "learned-scorer data filter removes non-English or minority data": Hong et al. 2024 (CLIP-score filter, English passes at 0.48 vs 0.30 overall, imputed labels, correlational). Text analogues: Gururangan 2022, Welbl 2021, Dodge 2021 (blocklist, weaker). No speech or video example found.
- Hong et al. do not test calibration across languages or a normalisation fix, and do not separate "CLIP is better on English" from bias. Our causal AV-HuBERT result and calibration fix go beyond it.
- Udandarao 2024 is a correlational frequency trend. Cite as support that unfamiliar-language effects are a long-tail effect, and state that ours is causal.
- Application: borrow Jones's group-agnostic reference (drop an equal number of random clips) as the control for the LSE-C < 3 filter analysis. [inference]
- Koenecke numbers are from memory, unverified. Re-read before citing.

## Not found
- No paper applying score normalisation, calibration or fairness analysis to lip-sync judges (SyncNet, LSE-C/D, Synchformer) within these queries.
- No study of a lip-sync or audio-visual quality filter removing non-English or low-articulation speakers.
- No clear measurement of CLIPScore, FID, BERTScore or MOS-predictor penalties by language or group (only the multilingual CLIPScore paper, which is positive).
- No speech-data filter bias study found (query returned Emilia 2407.05361, 2601.12254 confidence-based filtering, 2603.05819; not opened).
- Leads not opened because the fetch budget ran out: Krishnapriya et al. 1904.07325 and 2304.07175 (face accuracy and race, impostor distributions), Lee et al. ICML 2021 fair selective classification via sufficiency (and 2110.15403 which appeared with it), 2502.13004 (cross-lingual speech quality estimation, likely relevant to MOS predictor language effects), 2607.14480 (language bias in LLM evaluators), 2604.14934, 2408.15366 (COMET pitfalls), 2505.19060 (length-invariant uncertainty), 2610.33237 (calibration across evidence states), 1901.10345 (quality measures for short utterance SV).
