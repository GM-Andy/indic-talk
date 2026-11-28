# Cluster sync_models: AV sync models and judges (2016 to 2026)

Fetch budget ran out mid-sweep (100 per hour, shared). Most cards are abstract depth. Five 2026 cards are title-only stubs.

| id | what | judge use | languages | depth |
|---|---|---|---|---|
| arxiv_2610.09223 | PVSync: timing plus viseme articulation expert | metric, baseline; SyncNet conf >= 4 as training filter | not stated | full |
| arxiv_2610.00825 | ATR: lip-text judge for dubbing, LLM reasoner | metric, reranker | 7 trained, 3 unseen | full |
| arxiv_2510.10069 | SyncLipMAE: masked contrastive talking-face pretraining | sync as downstream task | not stated | abstract |
| arxiv_2112.04432 | AVST, VGG-Sound Sync | benchmark | not stated | abstract |
| arxiv_2210.07055 | SparseSync, codec artefacts | benchmark | not stated | abstract |
| streamsync_wacv2025 | StreamSync, RealSync data | benchmark | not stated | skim |
| as_synchformer_bmvc2025 | AS-Synchformer, egocentric | benchmark | not stated | abstract |
| arxiv_2303.11551 | ModEFormer (LRS2 94.5, LRS3 90.9) | benchmark | not stated | abstract |
| arxiv_2409.00971 | Interpretable ConvSyncNet, probability outputs | metric alt to LSE | not stated | abstract |
| arxiv_2210.15563 | MTDVocaLiST distillation | baseline | not stated | abstract |
| arxiv_1804.03641, arxiv_1807.00230 | Owens, Korbar self-supervised sync | pretext | not stated | abstract |
| arxiv_2610.16338 | SyncReward, 80K pro ratings | metric, reward | not specified | abstract |
| arxiv_2512.18318 | Async pipeline multilingual lip sync | none | unnamed | abstract |
| arxiv_2608.25157, 2607.00726, 2607.09091, 2610.22321, 2610.30872 | 2026 sync metric and judge papers | unknown | unknown | stub |

Already in folder from other work: 2005.08606, 1809.08001, 2204.02090, 2401.16423, 2412.09262, 2405.04327, 2511.04520, 2510.06612, syncnet_accv2016, nayak2022_syncnet.

## What this cluster means for us
- Established: every sync model in 2016 to 2025 is scored on English LRS2/LRS3 or general video (VGG-Sound, Ego4D, sports and news). None of the abstracts or summaries read report accuracy by language.
- ATR (2610.00825) is the closest on language: judge calibration degrades on unseen languages (0.751 AUC) and two refitted normalisation constants on 300 genuine in-language samples lift it to 0.875. Supports our cohort normalisation; also a novelty threat to the normalisation idea. We differ: real in-sync speech, SyncNet-style LSE-C, a fixed threshold, plus an articulation confound.
- PVSync (2610.09223) argues LSE-C is a poor judge (rho 0.34 vs humans, generator level) and fixes articulation by training. It trains on data filtered at SyncNet confidence >= 4, i.e. the practice we audit. Must cite and compare once code is out.
- Interpretable ConvSyncNet (2409.00971) offers probabilities; test whether they are calibrated across speakers.
- SparseSync shows sync models exploit codec artefacts; sync scores track non-sync properties. Precedent for our confound argument.
- 2026 papers whose abstracts we did not read (2608.25157 "What Do AV Sync Metrics Actually Measure?", 2607.00726, 2607.09091, 2610.22321, 2610.30872) may overlap. 2608.25157 is the highest risk for novelty. Read before submission.
- SyncReward and the AVS2ST lip-synchrony loss show judges being used as rewards and losses, so judge bias flows into generators.
- Thresholds: PVSync filters at SyncNet conf 4; our brief cites LSE-C < 3 elsewhere. Neither is justified per speaker or language.

## Not found
- Any paper reporting sync-model accuracy or LSE-C by language, for real in-sync speech (searched in several phrasings).
- Any paper showing LSE-C tracks articulation or lip motion amplitude in in-sync speech.
- AV-HuBERT used directly as a sync scorer with language analysis (only as encoder inside PVSync and 2405.04327).
- Multi-view SyncNet as a separate sync paper (only Lip Reading in Profile surfaced; not read).
- Kim 2021 / Perfect Match / VocaLiST language breakdowns (cards exist from earlier work).
