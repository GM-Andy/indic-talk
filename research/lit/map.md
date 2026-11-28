# Literature map (28 Nov 2026)

140 cards in `cards/` (index: `INDEX.md`). About 30 read in full, 34 skimmed, the rest abstract or
search level (marked; verify before citing). Cluster notes in `sweep/`, queries in `queries.log` and
`queries/`. Narrative: `NARRATIVE.md`. Novelty audit: `novelty.md`.
Caveat on coverage: a shared web-fetch limit cut the sweep short; dataset papers (HDTF, MEAD,
CelebV, AVSpeech, VoxCeleb, LRS3, VoxBlink2) and some generators (EMO, VASA-1, Diff2Lip) are not
yet carded. Listed in each `sweep/*.md` under "not done".

## Threads

| Thread | Key papers | What is established | What nobody has done |
|---|---|---|---|
| Sync judges | SyncNet 2016, Perfect Match 2019, VocaLiST 2022, SparseSync 2022, Synchformer 2024, StableSyncNet (LatentSync 2024), SyncLipMAE 2025, PVSync 2026, Align Then Reason 2026 | Longer context gives better offset accuracy; judges exploit non-sync cues (SparseSync: codec artefacts). All train and test on English (LRS2/3, VoxCeleb2 English subset) or general video. | Accuracy or calibration by language or articulation on real in-sync speech. Only ATR touches language (text-conditioned judge, synthetic corruptions). |
| Sync metrics and their validity | Wav2Lip LSE-C/D 2020, Nayak ICMI 2022, Yaman 2024, Zhang 2024 (2403.06421), THEval 2025, Oskooei 2025, VABench, Sharma and Tapadiya 2026 (2608.25157) | LSE-C/D agree poorly with people (2AFC 0.23 to 0.28 in Zhang 2024; rho 0.34 in PVSync; negative in THEval); generated video can beat ground truth; metrics move with crop and quality. | Group-level error rates; separating "no evidence" from "out of sync"; operating-point evaluation. |
| Sync judges as filters, losses, rewards | Wav2Lip expert, LatentSync (LSE-C < 3), PVSync (conf < 4), TalkVerse (abs offset <= 3, conf > 1.6), OpenHumanVid, Loopy, OmniHuman-1 (keeps 13% of 18.7k h after lip-sync and pose), HunyuanVideo-Avatar, SyncReward, AV speech translation lip losses | Sync filtering is standard and mostly undisclosed (only TalkVerse gives the full rule). Judges are reused as the metric that reports the result (circularity). | Pass rates by language, speaker or articulation. Effect of the filter on who is in the data. |
| AV deepfake detection | Feng et al. CVPR 2023, SpeechForensics, AVH-Align, LipFD, BioLip / LADDER (2604.16808), PolyGlotFake, MAVOS-DD (2505.11109), BabelFake (2610.06339) | Sync-based detectors lose accuracy across languages and groups: MAVOS-DD real-video false positives 596 in-domain vs 1,974 for an unseen language; BabelFake SpeechForensics AUC 81.1 White vs 74.7 non-White. | Why: no paper ties the failure to articulation or familiarity, or tests a fix on real speech. |
| Other uses | TalkNet, Light-ASD, LoCoNet, TalkNCE, UniTalk (2505.21954), AnnoTheia, Looking to Listen, AV S2ST (2412.16530), L2 AV sync (2609.06788), ITU-R BT.1359 | ASD transfers poorly across domains (TalkNCE 95.5 mAP AVA vs 77.5 UniTalk); practitioners re-adapt per language; one weak L2 study finds lower sync stability for non-native speakers. | Language-controlled evaluation of ASD or diarisation. |
| AV speech representations and languages | AV-HuBERT (VoxCeleb2 filtered to English, 1,326 of 2,442 h), RAVEn/BRAVEn, XLAVS-R, MuAViC, Ma 2022 VSR, Lin 2026 (2606.07259), OLKAVS (2609.28988), Sekiyama, Ferguson | English-centred pretraining; mixing non-English helps only at low English data; large speaker-level spread in lip-reading error (Korean CER 1 to 52%); low speech rate and short clips are hard. | Per-language lip amplitude norms; English-to-other transfer of sync judges. |
| Fairness and calibration (the general mechanism) | Jones ICLR 2021, NIST IR 8280, Mandasari 2013, Thienpondt 2021, AS-norm (Matejka 2017), FairCal, Terhorst 2020, Linghu 2024, Hong et al. 2405.08209, Udandarao 2024 | One threshold on a shared score gives group-dependent errors; duration- and language-aware calibration helps in speaker verification; normalisation is old; a learned-scorer data filter (CLIP score) passes English more often (0.48 vs 0.30). | Any of this for AV sync judges, with causal doses. |

## Established, believed, open
- **Established (several independent sources):** sync confidence metrics agree weakly with people;
  judges are English-trained; sync filters are standard; one fixed threshold on a shared score makes
  group-dependent errors (in other fields).
- **Believed (one source or weak evidence):** SyncNet scores non-English speech lower (DH-FaceVid-1K
  one sentence; Nayak 2022 German dubs, not in sync; Oskooei 2025 one identity). Sync detectors are
  language-dependent (BioLip claim, secondhand LipFD numbers; MAVOS-DD and BabelFake are the real
  evidence).
- **Open, and ours:** that judges' false rejects rise with lost evidence while discrimination holds;
  that the training language decides who pays; the harm at real operating points; how judges rank as
  filters; source offsets that differ by language; a fix that adds evidence and allows abstention.

## Reproduction and checks still needed
1. LatentSync's LSE-C >= 3 and PVSync's conf >= 4 rules in their released code.
2. OpenHumanVid's SyncNet reference (reported as Raina and Arora 2203.14639, not Chung and Zisserman).
3. Koenecke 2020 and BT.1359 numbers (cards say from memory).
4. Abstract-level deepfake cards (ids, authors, venues) before citing.
5. Dataset pipelines (VoxCeleb, LRS3, AVSpeech, VoxBlink2, CN-CVS): whether they used SyncNet thresholds.
