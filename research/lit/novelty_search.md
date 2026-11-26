# Novelty search: language bias of AV lip-sync judges (Interspeech 2027 candidate)

Date: 2026-11-26. Method: WebSearch (24 queries) plus page/PDF fetches. Claims below were checked on a fetched page unless tagged [snippet only] or [unfetched].

## 1. Queries run (all logged with prefix "novelty: " in queries.log)

1. lip sync metric language bias LSE-C non-English SyncNet
2. SyncNet multilingual evaluation audio-visual synchronization cross-lingual
3. talking head evaluation metric bias language LSE-C LSE-D multilingual
4. audio-visual synchronization fairness demographic bias SyncNet
5. SyncNet confidence calibration lip-sync expert multilingual
6. dubbing lip sync evaluation Japanese LSE-C cross-lingual visual dubbing
7. Synchformer audio-visual synchronization non-English languages evaluation temporal context length
8. LatentSync data filtering LSE-C threshold non-English github issue
9. SyncNet LSE-C low scores Chinese Hindi Japanese ground truth videos github issue
10. SyncNet language dependence mouth movement speaking rate confidence syllable rate
11. multilingual talking face generation benchmark SyncNet fails non-English speech
12. data curation audio-visual dataset SyncNet filtering bias language accent speakers removed
13. "A Deep Dive Into Neural Synchrony Evaluation for Audio-visual Translation" arXiv
14. SyncNet Japanese Korean Chinese LSE-C lower than English real videos language-dependent sync confidence (extended)
15. audio-visual sync detector trained on English generalization to other languages offset accuracy VoxCeleb LRS non-English
16. AV-SyncBench decoupled temporal semantic audio-visual synchronization benchmark
17. lip sync evaluation metric multilingual benchmark LSE-C language gap multilingual lip-sync dataset 2025 2026
18. Indian languages lip sync Wav2Lip SyncNet LSE-C Hindi Tamil evaluation English-trained expert discriminator
19. SyncNet temporal window length 5 frames vs longer context sync confidence accuracy ablation speech rate
20. github syncnet_python issue "different language" OR "non-English" confidence low sync
21. LatentSync StableSyncNet trained English HDTF VoxCeleb2 multilingual generalization limitation
22. "Sync-C" OR "LSE-C" real videos per language Chinese lower than English ... (extended)
23. talking head training data filtering sync confidence removes non-English speakers dataset bias lip sync generators
24. Can One Model Fit All? Wav2Lip's Lip-Syncing Generalizability Across Culturally Distinct Languages

Fetch limits: the ICMI 2022 PDF (author-hosted link 404; ACM and MDPI 403) could not be read directly; the LSE-C 3.6 vs 1.9 table value is from a search-result excerpt of that PDF, not verified by me. Direct GitHub issue pages on bytedance/LatentSync and joonson/syncnet_python were not readable (403 / not surfaced).

## 2. Closest works

| # | Title | Year | Venue | Link | What they show (verified) | Difference from ours |
|---|---|---|---|---|---|---|
| 1 | DH-FaceVid-1K: A Large-Scale High-Quality Dataset for Face Video Generation (Di et al.) | 2024 (rev 2025) | arXiv 2410.07151; no venue on arXiv page | https://arxiv.org/abs/2410.07151 | Sec 2.3: "the SyncNet pre-trained on LRW showed significant scoring deviations for non-English speech", so they retrained a SyncNet and filtered with it. Read in the PDF. | One unquantified sentence inside a dataset paper. No per-language numbers, no judge comparison, no calibration-vs-offset, window, or motion analysis, no filter-yield audit. But it states both the problem and the "retrain on target language" fix. |
| 2 | A Deep Dive Into Neural Synchrony Evaluation for Audio-visual Translation (Nayak, Schuler, Saha, Baumann) | 2022 | ACM ICMI 2022 | https://debjoy10.github.io/publication/icmi (abstract); DOI 10.1145/3536221.3556621 | Abstract (fetched): examines SyncNet vs human perception in dubbing, reference-free use, interpretability, adversarial noise. Excerpt [snippet only]: on-screen English LSE-C 3.6 vs German dub 1.9; says data are mostly English. SyncNet drops faster than humans for small impairments. | Dubbed (mismatched) speech, not correctly synchronised native speech; one non-English language; no Japanese; no multi-judge, window, calibration/offset split or filtering consequence. Confound: dubbing is genuinely off-sync. |
| 3 | TalkVid: A Large-Scale Diversified Dataset for Audio-Driven Talking Head Synthesis (Chen et al.) | 2025 | arXiv 2508.13618 | https://arxiv.org/abs/2508.13618 | Table 4 (read): Sync-C of generated video is lower for Chinese and Polish than English for every training set (HDTF 4.000 / 3.285 / 2.654; Hallo3 4.753 / 4.005 / 3.424; TalkVid 4.567 / 4.041 / 3.695). Does not use SyncNet as a filter. No comment on bias. | Generated video, not real correctly synced speech; gap not interpreted as judge bias; confounded with generator quality. Shows the same direction but no audit. |
| 4 | Seeing the Sound: Multilingual Lip Sync for Real-Time Face-to-Face Translation (Oskooei et al.) | 2024/25 | MDPI Computers 14(1):7 | https://www.mdpi.com/2073-431X/14/1/7 (403 to fetch) | [snippet only] Warns SyncNet may be biased toward English because of probable English training; evaluates Persian/Turkish/Arabic. | Concern raised, not measured; I could not read the page. |
| 5 | A Bridge from Audio to Video: Phoneme-Viseme Alignment ... (MuEx) | 2025 | arXiv 2510.06612 | https://arxiv.org/abs/2510.06612 | Fetched: English-dominated training data harms non-English talking-face models; uses Sync-C plus a landmark-based LSE-D variant; only ground-truth sync figure is one overall 8.914. | Argues generators fail; does not test whether the judge itself is biased. Proposes a landmark metric (a "different judge" angle, partial overlap with our fix). |
| 6 | MultiTalk (Sung-Bin et al.) | 2024 | arXiv 2406.14272 | https://arxiv.org/abs/2406.14272 | [snippet only] Uses an AV lip-readability metric because visual-only recogniser failed; notes accuracy degrades for other languages. | Different metric; not about SyncNet confidence. |
| 7 | Perceptual Synchronization Scoring of Dubbed Content Using Phoneme-Viseme Agreement (Gupta et al.) | 2024 | WACV Workshops (VAQ) 2024 | https://openaccess.thecvf.com/content/WACV2024W/VAQ/papers/Gupta_Perceptual_Synchronization_Scoring_of_Dubbed_Content_Using_Phoneme-Viseme_Agreement_WACVW_2024_paper.pdf | Read: compares SyncNet, VocaLiST, SparseSync and PhoVis against human dub-sync ratings in 6 European languages; SyncNet weaker than PhoVis in several. | Dubbing perception, European languages, no Japanese/Indic, no native-sync fairness, no filtering. |
| 8 | THEval (Quignon et al.) | 2025/2026 | arXiv 2511.04520; CVPR 2026 Findings | https://arxiv.org/abs/2511.04520 | Read: dataset spans Spanish, Italian, English, French, Japanese, Chinese; LSE-C/LSE-D correlate poorly with human ratings (rho -0.164 / -0.269, n.s.); codec changes shift LSE. | No per-language LSE breakdown; reliability but not language fairness. |
| 9 | Interpretable Convolutional SyncNet (Park et al.) | 2024 | arXiv 2409.00971 | https://arxiv.org/abs/2409.00971 | Read: 0.4 s audio window / 5 frames; says optimal window "also depends on the language"; BBCE cosine as confidence; not tested across languages. | Mentions language-dependent window as a remark; no experiment. Supports our window hypothesis only conceptually. |
| 10 | Large-scale multilingual audio visual dubbing (Yang et al., DeepMind) | 2020 | arXiv 2011.03530 | https://arxiv.org/abs/2011.03530 | Read: aggressive sync-confidence filter keeps ~5% of segments; final set 3,700 h in 20 languages, ~75% English (Japanese and Hindi present in list). | The skew is documented as an outcome but not attributed to the filter; no per-language yield. Closest precedent for the "filter shifts language mix" observation. |
| 11 | VoxDub (bilingual dubbing dataset) | 2026 | arXiv 2610.25259 | https://arxiv.org/abs/2610.25259 | Read: LSE-C on generated speech EN 6.29 (vs LRS3 7.10), ZH 5.79 (vs CN-CVS 6.05). No real-video per-language LSE-C, no bias claim. | Incidental numbers only. |
| 12 | What Do Audio-Visual Synchronization Metrics Actually Measure? (Sharma, Tapadiya) | 2026 | arXiv 2608.25157 | https://arxiv.org/abs/2608.25157 | Abstract read: Synchformer/DeSync best offset tracker; metrics disagree (alpha 0.066); no language analysis. | Metric-reliability angle only; no language or window. |

Not found: any work measuring Synchformer or StableSyncNet on non-English speech; any paper on window-length scaling of a language gap; any paper separating confidence vs offset by language; any speech-rate/lip-motion mediation analysis; any audit of how many non-English clips a LatentSync-style LSE-C >= 3 filter drops; any fairness-style audit of sync judges. GitHub issues: syncnet_python issue titles show people confused by low confidence on original video (#66) but I found none about language; a wav2lip_288x288 thread (issue 124, Chinese) asks whether a Chinese SyncNet needs training, unanswered.

## 3. The three closest, honest assessment

1. DH-FaceVid-1K (arXiv 2410.07151). Said it first, in one line: English-pretrained SyncNet mis-scores non-English speech, and they retrain on their own data and filter with it. This pre-empts the headline "SyncNet is biased against non-English" and the "multilingual training" fix as an idea. It does not survive as a novelty claim at the level of the sentence. It survives as a quantified, controlled, multi-judge study, because the paper gives no numbers, no mechanism and no validation of the retrained judge.
2. Nayak et al., ICMI 2022. Closest peer-reviewed analysis of SyncNet confidence across language, found a lower LSE-C on German dubs and flagged English-dominant data. But dubbing is truly mis-synced, so it cannot separate "lower confidence because bias" from "lower confidence because off-sync". Our native, correctly-synced design is the distinguishing control. Survives, but must be cited and positioned against it.
3. TalkVid (2508.13618). Shows the same ordering (English > Chinese > Polish) in Sync-C on generated video and builds a diversity-motivated dataset. Does not claim judge bias and is confounded by the generator. Survives; use as corroborating evidence, not as competition. (Runner-up: Yang et al. 2020 for the filter-skews-language-mix observation, and Oskooei et al. for the "may be biased toward English" caution.)

## 4. Already folklore or published (state plainly in the paper)

- "SyncNet/LSE-C is English-trained and may be biased for other languages": raised in Oskooei et al. [snippet only], Nayak et al. [snippet only], Interpretable SyncNet (optimal window depends on language), and asserted in DH-FaceVid-1K.
- "Retrain the judge on target-language data": done (unvalidated) in DH-FaceVid-1K. Multilingual-aware landmark metric: MuEx.
- "Sync-C filtering is common and threshold-based": MEMO (threshold 5, per search snippet [unfetched]), wav2lip_288x288 threads (fetched: confidence 5 or 6-9 used), LatentSync pipeline (sync-confidence filter; LSE-C >= 3 per your premise, not re-verified by me), Yang et al. 2020.
- "LSE-C is a weak proxy for humans and fragile to codecs": THEval, LipDiffuser [snippet only], PVSync.
- Longer context helps sync models: VocaLiST [snippet only], Synchformer, Interpretable SyncNet.
- Language gaps in generated-video Sync-C: TalkVid Table 4.

## 5. Where the contribution is most clearly new

Not new: the qualitative claim. Likely new (nothing found): 
(a) controlled per-language measurement on correctly synchronised native speech with the same speakers/recording conditions across languages, including Japanese and Indic, across three modern judges (SyncNet, StableSyncNet, Synchformer);
(b) the gap shrinks with longer temporal window, i.e. a dose-response across judges;
(c) decomposition showing the gap is in confidence, not offset estimation (offsets stay correct, peak-to-median ratio collapses);
(d) partial mediation by lip-motion rate;
(e) a filter-yield audit: what fraction of each language survives LSE-C >= 3 (or other thresholds) and how that changes downstream training data language mix;
(f) a validated, cheap fix (motion/content-normalised confidence, per-language calibration, longer context) with evidence it closes the gap, which DH-FaceVid-1K did not provide.

Most defensible framing: "measurement and mechanism paper plus audit of the data-filtering consequence", with (c)+(b)+(e) as the lead, since they are absent from every source found. Avoid claiming first discovery of language bias; cite DH-FaceVid-1K and Nayak et al. as prior observations. Before submission, re-read the ICMI 2022 full text (I could not) and the MDPI paper, and check bytedance/LatentSync issues by hand.
