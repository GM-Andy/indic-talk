# Novelty audit (28 Nov 2026; replaces 26 Nov version)

## Candidate contribution
Lip-sync judges' confidence also measures how much familiar, visible lip evidence a clip carries.
Removing evidence with sync fixed raises false rejects while discrimination holds, in every judge
tested; the training language decides which languages pay; at real operating points this removes
in-sync low-articulation and non-English speakers. We give the first benchmark of judges as filters
and a fix that adds evidence (multilingual training) and allows abstention.

## Queries
About 190 queries: `queries.log` (26 Nov, 50) and `queries/*.log` (28 Nov, seven clusters), including
adjacent fields (deepfake fairness, speaker verification calibration, face recognition thresholds,
CLIP-filter bias, ASD, dubbing, L2 pronunciation).

## Closest prior work and how we differ
1. **Align Then Reason (2610.00825).** Cross-language calibration of a text-conditioned AV judge:
   zero-shot AUC 0.751 on German, Arabic, Russian; 0.875 after refitting two constants on 300 genuine
   in-language clips. Synthetic corruptions, needs a transcript. We study transcript-free judges used
   in practice, real in-sync speech, fixed thresholds, causal evidence doses, and training-language swaps.
2. **Nayak et al., ICMI 2022.** LSE-C lower on German dubs (1.9) than English originals (3.6); dubs are
   not in sync, no language isolation, no thresholds. We use native in-sync speech with controls.
3. **BabelFake (2610.06339) and MAVOS-DD (2505.11109).** Deepfake detectors (including a sync-based
   one) vary by language and group. They measure fake vs real separation, not a sync judge's verdict on
   real in-sync speech; no mechanism, no fix. Cite as detector-side support and as an application.
4. **Sharma and Tapadiya 2026 (2608.25157).** Audits general AV sync metrics as instruments on 75
   sound-event clips. No speech, no lip-sync judges, no groups, non-archival. Concurrent; cite.
5. **Oskooei 2025; DH-FaceVid-1K.** Unquantified or uncontrolled remarks that SyncNet behaves
   differently on other languages.

## Benchmark (judges as filters)
Prior comparisons use offset accuracy (SyncNet, VocaLiST, Synchformer, SyncLipMAE, PVSync), human
correlation (THEval, Zhang 2024, PVSync) or AUC. None found that reports false rejects at fixed false
accept, per group, threshold transfer across datasets, offset blindness of confidence scores, or
stability under nuisances. The operating-point method is standard in speaker verification (DET
curves, NIST SRE): name it. The 2026 papers 2607.00726 (AV-SyncBench, general audio), 2607.09091 (LLM scorer
for video-to-audio), 2610.22321 (AVC-Reward, generated content) and 2610.30872 (C-MIND) were read
in full (`sweep/fullread.md`): none evaluates lip-sync judges by group or as filters at fixed false
accept. C-MIND is the nearest: a reproduced SyncNet accepts only 25.6% of 320 real English LRS3 clips
(threshold not stated), framed as a forensic detector, with no group breakdown.

## Folklore and known ideas (cannot claim)
- "English-trained SyncNet may be biased on other languages; retrain on the target language."
- One threshold on a shared score gives group-dependent errors (NIST IR 8280; Jones 2021).
- Duration- and language-aware calibration (Mandasari 2013; Thienpondt 2021); cohort normalisation
  (AS-norm; FairCal). Our normalisation baselines are these ideas applied.
- Learned-scorer filters remove non-English data (Hong et al. 2024 for CLIP scores).
- Lip-sync metrics agree weakly with people (Zhang 2024, THEval, PVSync).

## What is new (defensible today)
1. Causal evidence doses with sync fixed, 11 judges, discrimination reported next to confidence,
   replicated on two datasets.
2. Training-language swaps that move which language pays (AV-HuBERT en vs ja; fine-tune pairs).
3. Harm at the operating points practitioners use, with speaker-clustered CIs.
4. The judge-as-filter benchmark, including offset blindness and language-dependent source offsets.
5. A fix shown to add evidence (size-matched multilingual training) plus abstention. A novel judge
   only if PJ or its successor passes the kill rule in `NARRATIVE.md`.

## Withdrawn
"LSE-C's lag contrast is an articulation meter" and "cohort scoring closes the gap" (28 Nov 09:10,
offset confound). Do not use in any text.
