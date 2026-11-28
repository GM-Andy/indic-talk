# Cluster av_speech_lang: AV speech representations, visual speech across languages and speakers

Fetch budget ran out mid-sweep, so many cards are abstract-level. 17 cards written (counting existing ones: xlavs_r, muavic, ma2022_vsr_multi, sekiyama1996, ferguson_oo_japanese were not touched).

| id | what | judge use | languages | depth |
|---|---|---|---|---|
| arxiv_2201.02184 | AV-HuBERT, masked cluster prediction | none (basis of AV-HuBERT scorers) | English (VoxCeleb2 filtered to English) | full |
| arxiv_2606.07259 | MV2LRS3 unseen test set, 5 AVSR models | none | English only | full |
| arxiv_2609.28988 | English-init Korean lipreader, per-speaker CER census | none | Korean | full |
| arxiv_2308.09311 | Low-resource lip reading via shared phonemes | none | EN, ES, FR, IT, PT | abstract |
| arxiv_2303.09455 | Cross-lingual visual speech representations (RAVEn) | none | multilingual, list not read | abstract |
| arxiv_2212.06246 | RAVEn | none | English | abstract |
| arxiv_2404.02098 | BRAVEn | none | English | abstract |
| arxiv_2303.14307 | Auto-AVSR, auto labels | none | English | skim |
| arxiv_2211.11275 | VATLM | none | not stated | abstract |
| arxiv_2207.07036 | u-HuBERT | none | not stated | abstract |
| arxiv_2301.06375 | OLKAVS Korean AV corpus | none | Korean | abstract |
| arxiv_2410.08351 | Lip aperture dynamics, English vs Mandarin EMA | none | EN, ZH | abstract |
| arxiv_2406.00038 | ViSpeR multilingual AVSR | none | ZH, ES, EN, AR, FR | abstract |
| arxiv_2503.06273 | Zero-AVSR, 82 languages, MARC | none | 82 | abstract |
| arxiv_2610.09223 | PVSync, viseme-aware sync expert | baseline LSE-C | not stated | abstract |

## What this cluster means for us
- Established: standard AV-HuBERT is English-trained by design. VoxCeleb2 is filtered to English with an ASR check (1,326 h of 2,442 h), LRS3 is English. Cite arxiv_2201.02184.
- Established: AV-HuBERT's only language-mixing ablation says adding 1,116 h of non-English helps at 0 to 100 h English but hurts at 1,759 h. Not a per-language test.
- Closest "generalisability" paper (arxiv_2606.07259) is English only and reports no subgroup WER. It does not preempt our language and articulation results. Its finding that low speech rate and short clips are hard supports adding speech rate and duration as covariates.
- Speaker-level variation is large inside one language: Korean CER ranges 1.0 to 52.2% across speakers and gender does not explain it (arxiv_2609.28988). Supports articulation as a speaker property.
- Pretraining-language similarity matters for visual speech (arxiv_2303.09455, abstract level only). Needs a full read before we cite numbers.
- Threat check: PVSync (arxiv_2610.09223) says LSE-C correlates 0.34 with human ranking on generated video and proposes viseme-level scoring. Different setting (generated faces), but read in full.
- Applications: OLKAVS (Korean), ViSpeR, MARC (82 languages) and MultiVSR are public multilingual AV sources for checking judge calibration by language. Licences not checked.
- No published per-language lip amplitude numbers found; Stern and Shaw (arxiv_2410.08351) give EMA lip data for English and Mandarin but no amplitude comparison in what we read.

## Not found
- Any paper measuring lip motion amplitude or articulation visibility across Japanese, Korean, Mandarin and English with video or landmarks.
- Any VSR fairness study by gender, age, accent or language (a search returned only ASR fairness work).
- Any test of English-trained AV-HuBERT or sync judges transferring worse to Japanese or Korean.
- Viseme inventories compared across languages for machine lip reading (search gave robot and animation results only).
- Not carded for lack of fetch budget: mWhisper-Flamingo (2502.01547), Conformer AV-HuBERT on Mandarin and English (2303.12187), CMLR cascade model (1908.04917), LRW-1000 (1810.06990), visual gesture variability between talkers (1710.01297), AVSRBench (2609.10366), Bosker et al. 2020 on visual speech rate cues.
