# Sweep: audio-visual deepfake detection and fairness (cluster deepfake)

Limits: web-fetch budget ran out after about 9 fetches. Full or skim reads: Feng 2023, BioLip, PolyGlotFake, MAVOS-DD, BabelFake. All other cards are title or memory level and are marked as such. Verify before citing.

| id | what | judge use | languages | depth |
|---|---|---|---|---|
| arxiv_2301.01767 | Feng: sync delay distribution + AR anomaly model, real-only training | sync model as feature | train EN, test EN + Korean (KoDF) | full |
| arxiv_2604.16808 | BioLip: video-only lip kinematics, language-agnostic claim | none | AVLips, Mandarin, 7-lang PolyGlotFake | full |
| arxiv_2405.08838 | PolyGlotFake dataset, 7 languages | none | 7 | skim |
| arxiv_2505.11109 | MAVOS-DD, open-set language split | none (AVFF, MRDF) | 8 incl. Hindi | skim |
| arxiv_2610.06339 | BabelFake, language and demographic audit of SpeechForensics etc | sync detector as detector | 5 European | skim |
| arxiv_2406.02951 | AVFF | learned AV | not stated | abstract |
| arxiv_2508.09913 | SpeechForensics | AV speech features | not stated | abstract |
| arxiv_2412.00175 | AVH-Align, dataset shortcuts | AV features | not stated | abstract |
| arxiv_2401.15668 | LipFD, AVLips | learned AV | EN, ZH reported secondhand | abstract |
| arxiv_2105.00558, arxiv_2207.10246 | Fairness of visual detectors, GBDF | none | n/a | abstract |
| arxiv_2505.22581, arxiv_2411.07650 | Arabic audio deepfake; AV deepfake survey | none | Arabic | abstract |
| lipforensics_cvpr2021, realforensics_cvpr2022, chugh_mds_mm2020, agarwal_phoneme_viseme_cvprw2020, lavdf_ba_tfd, av_deepfake1m, fakeavceleb_neurips2021 | foundational detectors and datasets | various | mostly English | abstract |

## What this cluster means for us
- Established: AV detectors flag real speech in unseen languages as fake more often. MAVOS-DD: fine-tuned MRDF real-video false positives 596 in-domain vs 1,974 open-set language. Cite this as detector-side support.
- BabelFake: a sync detector (SpeechForensics) varies by 6.3 AUC over 5 European languages and has a 6.4 point White vs non-White gap. Closest fairness result. Partial threat: they study fake vs real separation, we study the judge score on real in-sync speech and a fixed threshold.
- BioLip states AV-sync detectors are language-dependent but runs no such experiment; it cites LipFD at 72.53% on Chinese vs over 95% on English (secondhand). Motivation, not evidence.
- Feng 2023 is the main sync-feature anomaly detector and the only one tested on Korean. It never reports false positives on real non-English speech or by speaker. It trains English only.
- PolyGlotFake detectors fall to AUC 0.57 to 0.68 but there are no per-language numbers and no sync detector.
- BioLip video-only jitter per language ranges 0.70 (English) to 0.89 (Spanish): articulation-based features vary by language, consistent with our articulation-meter finding [inference].
- AVH-Align trained on AV-Deepfake1M gets about 17 to 21 AUC in BabelFake: sync-style detectors are sensitive to dataset shortcuts, so thresholds do not transfer.
- Application: cohort normalisation of sync scores could be tried on SpeechForensics, AVH-Align and Feng's fake score, using BabelFake or MAVOS-DD (Hindi) real clips.
- Must cite: Feng 2023, SpeechForensics, AVH-Align, MAVOS-DD, BabelFake, BioLip, FakeAVCeleb (ethnicity labels).
- Verify before citing: arXiv ids, authors and venues on abstract-level cards (all from search titles or memory).

## Not found
- No paper that reports sync detector or LSE-C behaviour on real in-sync speech split by articulation level or speaking style.
- No paper that shows a fixed sync threshold rejecting real speakers by language.
- No per-language results for sync-based detectors on Indic languages. MAVOS-DD has Hindi but no per-language table on the page read.
- Not searched (budget): Nadimpalli, Xu et al. 2022 demographic annotations, AVoiD-DF, DeepSpeak, citation snowballing of Feng 2023.
