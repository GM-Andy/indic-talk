# Research plan: what lip-sync judge confidence measures

Rewritten 27 Nov 2026 (evening). Tanmay delegated the framing: any problem with real implications that we can prove statistically. This plan replaces the "Japanese bias" framing. Preregistration of each deliverable: `PREREG_FRAMING.md`. Controlled design and power: `DESIGN.md`. Old plan (phases, nine-judge matrix, directions D0 to D4) is in git history.

## 1. The claim
A lip-sync judge's confidence is not only "is this clip in sync". It also reflects (a) how much visible articulation evidence the clip carries (lip motion, mouth opening, speaking rate) and (b) how familiar the speech is relative to the judge's training language. Fixed thresholds, such as the LSE-C >= 3 filter used to clean talking-head training data, therefore drop low-articulation and unfamiliar-language speakers even when their audio and video are in sync. Japanese and Korean are case studies, not the claim.

What each part rests on today (27 Nov, all exploratory):
- Real and large for SyncNet v2: Japanese 1.6 SD, Korean 0.8 SD, Chinese 0.7 SD below English at in-sync clips; the swap test still separates (AUC 0.97 to 0.98), so the judge is under-confident, not blind.
- Articulation (a): speeding Japanese clips to English pace removes 45% of the excess (CI 19 to 79); SyncNet lip measures explain 28% of the Japanese shortfall (CI 15 to 46%). Not explained by gender or native F0 (gap 1.58 all, 1.62 women only, 1.53 F0-matched).
- Familiarity (b): AV-HuBERT trained on English rejects 92% of Japanese clips, trained on Japanese 12%. Same-speaker bilingual data (dev, 12 ko and 24 hi speakers): English-trained AV-HuBERT scores the same speaker 0.4 to 0.9 SD lower in Korean or Hindi; the Japanese-trained one does not.
- A third candidate that fits neither: pitch level. Lowering pitch 2 semitones cuts SyncNet's Japanese gap by 0.37 SD (CI 0.23 to 0.55), but native pitch does not predict score within English. It stays a separate term until we understand it.
- Not supported: BGR input, clip length, Synchformer-offset zero point as sources; modern judges are not uniformly clean (StableSyncNet gap 0.7 SD on TalkVid but flips on MultiTalk; Synchformer about 0.1 SD, undetectable between speakers).
What would sink the claim: (a) and (b) together explaining under half of the gap in every judge; or no judge where either term has a CI excluding 0 on held-out speakers. Then the paper falls back to the audit plus filter-harm story (deliverables 2 and 3 only).

## 2. Deliverables (each preregistered in PREREG_FRAMING.md)
1. **Decomposition per judge.** gap = articulation part + training-language part + other + unexplained, in SD of English. Articulation: paired speed edits to matched speaking rate, plus judge-independent lip measures as covariates. Training language: judge pairs that differ only in training language (AV-HuBERT en vs ja, StableSyncNet ja-FT vs en-FT), plus same-speaker bilingual contrasts. One pooled mixed model, speaker and dataset effects, covariates from the judge-free measure. Report the remainder.
2. **Real error rates.** Judge-free lip-closure timing (bilabial closures vs acoustic events) says which "in-sync" clips really are; shifts and swaps give known wrong clips. Report false rejects at a fixed 1% false-accept rate per language and per articulation band (terciles of lip speed), with speaker-clustered CIs.
3. **Downstream harm.** What a LatentSync-style filter (SyncNet LSE-C >= 3) drops by language and by articulation band, on TalkVid and VoxBlink2; a generator fine-tune only if the audit shows loss of more than a third of a group.
4. **Where the information lives.** Synchformer's readout-location result (the gap appears at the mid-layer readout and not in the logits) as a probe result with controls, from the internals thread; not a mechanism claim.
5. **A fix that targets both parts.** Articulation: per-clip normalisation and motion-direction erasure (the two course fixes). Language: balanced multilingual fine-tuning and a decision judge that reads until confident (course SPRT/halting). Success is judged on held-out VoxBlink2 split B speakers; VividHead is a clip-level check with predictions written in advance.

## 3. How the existing design serves it
`DESIGN.md` is the measurement layer: one pipeline, 5 s clips, shifts and swaps by construction, judge-free sync reference, pooled mixed model, bilingual control, power per cell. Order of work, with dates:
| By | Step | Needs |
|---|---|---|
| 28 Nov | Core and extra judges scored on all design dev clips (r100 shifts, swap, bilingual en-ja, en-zh, en-ko, en-hi); freeze analysis scripts | tasks bk-design-* |
| 29 Nov | Reference measure on en and ja (MFA); label sheet to annotator | bk-design-mfa, Kaggle labelcheck |
| 30 Nov | Viva: show deliverable 1 and 2 on dev data with CIs, and the pitch and bilingual results as leads | |
| 1 Dec | Fine-tune pair (ja-FT, en-FT, 3 seeds) read out; course fixes and decision judge scored; one-page problem statement frozen | ft-*, course tasks |
| 6 Dec | Freeze commit. Test split and split B scored once | |
| 14 Dec | Deliverables 1 to 5 final on test; red team | |
| 21 Dec | Draft; paper deadline end of January | |

## 4. Backlog triage
Keep (feeds a deliverable): bk-design-*, bil, f0, pitch ladder, ft-ja/en (training-language swap), AV-HuBERT en vs ja scoring, course norm fixes and decision judge, stream edits for speed, filter audit, internals I-series for deliverable 4, VoxBlink2 split B.
Fold in: e2e SyncNet fix runs become part of deliverable 5 (same objective as the course fix; run once, not twice).
Deprioritise (p30 or less, resume only if time is left): cross-dub 2x2 generator test, new-language arm (es, pt, ru, fr, ar; useful as a familiarity gradient but not decisive), objective fine-tunes (bce/nce), viseme-matched windows (exploratory, 35 clips; articulation is already tested by speed edits), Wav2Lip expert (fails the swap test), extra window sweeps.
Dropped: BGR (done, no effect), Synchformer zero-point studies beyond the relative-offset rule.

## 5. Statistics, in one place
Unit is the speaker. Speaker-clustered bootstrap (B = 1000) or mixed model with speaker and video random effects. Dev split (speaker half A) for all exploration; test split and split B scored once after the freeze commit. Holm correction within each judge's four language contrasts; deliverable 1 has one primary decomposition per judge. Effects are findings only if the sign agrees in every dataset and the Cochran Q test does not reject; otherwise they are reported as dataset-dependent. Non-primary numbers are marked [estimate] or exploratory.
Power (DESIGN.md): single dataset-language cell detects 0.4 to 0.7 SD, pooled 0.2 to 0.3 SD, same-speaker en-zh 0.25 SD with all 99 speakers. Synchformer's 0.1 SD needs paired edits.

## 6. Paper outline
1. Introduction: filters trained on judge confidence; confidence mixes sync, articulation and familiarity. 2. Related work. 3. Setup: datasets, nine judges, controlled design. 4. What confidence measures: decomposition (Figure 1), error rates at fixed false-accept rate (Table 1). 5. Harm: filter yield by language and articulation band (Figure 2). 6. Where it lives: probe and ablations. 7. Fix: both parts, held-out speakers, VividHead check. 8. Limitations: few Japanese and Korean speakers, YouTube domain, dataset dependence of effects.
