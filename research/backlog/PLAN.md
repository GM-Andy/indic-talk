# Research plan: language-linked confidence bias in AV-sync judges

Written 26 Nov 2026. Target: Interspeech 2027 main track (deadline usually early March [estimate]); stretch: ICASSP 2027 or a TASLP journal version. Protocol: autoresearch-lab stages. This file sets the order of work. Status per experiment lives in the judge matrix below.

## 0. Where we are, honestly
- One solid fact: SyncNet v2 rejects 66% of in-sync Japanese clips at the cutoff that rejects 10% of English (TalkVid, 73 ja speakers). StableSyncNet 19%, Synchformer about 3%. SyncNet also penalises Korean and Chinese.
- Not yet shown: that the newer judges are biased. The StableSyncNet gap (0.68 SD) is real, but its rejection excess is underpowered. The Synchformer gap (about 0.1 SD) cannot be detected by comparing speakers at any sample size we can reach.
- Until now, diagnosis and fixing ran in parallel (Z-norm pilot, trained heads, ja fine-tune, objective fine-tune). That was a mistake of ordering. From here, fix work is frozen at low priority until Phase 2 names a cause. The only fine-tunes that stay high priority are ja-FT vs en-FT, because they are a diagnostic: they test whether the cause is training language.

## 1. Three gated phases

### Phase 1. Establish (is there a bias, in which judges, how big, how general)
Claim P1: at least one modern judge (StableSyncNet, Synchformer, Wav2Lip expert or an AV-HuBERT judge) gives systematically lower confidence to in-sync Japanese than to in-sync English. The gap must replicate on a second dataset and must not come from worse discrimination.
Evidence needed, for each of the nine judges:
- the gap in English-SD units, and rejection at the 10%-English cutoff and at a fixed 1% swap false-accept rate, all with speaker-level 95% CIs, on TalkVid and on MultiTalk;
- swap AUC per language (true vs other-clip audio), so a low score is not just a broken clip;
- a paired within-clip test (speed or stream edits), which can detect 0.13 SD where comparing speakers cannot.
Go: P1 holds for at least 2 of the 6 non-SyncNet judges on both datasets (CI excludes 0). No-go: if only SyncNet shows it, the paper becomes "the most-used filter (SyncNet) is biased; modern judges mostly are not", and Phase 2 explains why the newer ones are robust.
Status: TalkVid core 3 judges done; six extra judges, swap negatives and MultiTalk are queued (round 1); paired stream edits on all nine judges are queued (round 2). ETA: results in about 2 to 4 days of queue time; write-up 1 day.

### Phase 2. Diagnose (why, on every judge where P1 holds)
Candidate causes, each with the experiment that can kill it:
| Cause | Test (causal unless noted) | Kills it if |
|---|---|---|
| C1 lip-motion salience (smaller, slower lip movement) | speed dose response (done for 3 judges, queued for 6); stream edits v_res, v_blur, v_fps12; embedding decomposition E1/E2 (correlational) | speeding ja to en pace leaves the gap; visual-detail edits do not interact with language |
| C2 visible-viseme content (fewer bilabials, rounding) | viseme-matched windows (exploratory: 85% of gap remains on 35 clips; full MFA run queued) | gap stays after matching (already leaning this way) |
| C3 audio-side features (pitch accent, formants, spectral shape) | stream edits a_f0_flat, a_f0_*, a_formant_*, vocoded audio; cross-dub audio effect | no audio edit changes the gap |
| C4 training-language exposure | ja-FT vs en-FT StableSyncNet (3 seeds each, queued); avh_base_ja vs avh_base_en (same architecture, Japanese vs English pretraining) | ja-FT does not shrink the gap more than en-FT; avh_base_ja is biased like avh_base_en |
| C5 face or recording, not speech | cross-dub face effect (same generator draws all lips) | face effect about 0 |
| C6 window length or architecture | Synchformer window sweep (queued); judge ranking by window (0.2 s, 0.64 s, 4.8 s) | gap does not scale with window inside one architecture |
| C7 pipeline artefacts (BGR input, zero point, crop) | v_rgb edit; Synchformer zero-point rerun; full-frame vs crop | the artefact moves ja and en the same |
Qualitative evidence: per-window distance curves for matched ja and en windows, attention or saliency on mouth crops for 10 clips per language, and a small listening and viewing panel of low-scoring ja clips (team only, no paid raters) to confirm they look in sync.
Go: at least one cause explains at least 50% of the gap (mediation share or causal dgap) in at least 2 judges, with the others ruled out or bounded. ETA: about 2 to 3 weeks after Phase 1.

### Phase 3. Fix (only once Phase 2 names a cause)
Candidate fixes keyed to the cause: C1 or C2, a relative (offset-contrastive) objective or per-clip normalisation (cohort Z-norm already gives a partial fix); C3, audio augmentation (pitch and formant) in training; C4, balanced multilingual fine-tuning; C6, longer temporal context. Every fix is judged on three things together: the ja gap, swap AUC (it must not drop by more than 0.02), and the filter decision at a fixed false-accept rate. 3 seeds, held-out speakers, both datasets. ETA: about 3 to 4 weeks.

## 2. Judge by experiment matrix
D done, Q1 queued round 1, Q2 queued round 2, G gap (planned round 3), n/a does not apply.

| Experiment | SyncNet v2 | StableSyncNet | Synchformer LRS3 | Synchformer AS | Wav2Lip expert | AVH base en | AVH base vox | AVH base ja | AVH large VSR |
|---|---|---|---|---|---|---|---|---|---|
| TalkVid gap + speed dose (r076 to r132) | D | D | D | Q1 | Q1 | Q1 | Q1 | Q1 | Q1 |
| Swap AUC (same and cross language) | Q1 | Q1 | Q1 | Q2 | Q2 | Q2 | Q2 | Q2 | Q2 |
| MultiTalk replication | Q1 | Q1 | Q1 | Q2 | Q2 | Q2 | Q2 | Q2 | Q2 |
| Stream edits (27, paired) | Q2 | Q2 | Q2 | Q2 | Q2 | Q2 | Q2 | Q2 | Q2 |
| Embedding decomposition E1/E2/E4 | Q2 | Q2 | n/a (classifier) | n/a | G | G | G | G | G |
| Viseme-matched windows | Q1 | G | G | G | G | G | G | G | G |
| New TalkVid languages | Q2 | Q2 | Q2 | G | G | G | G | G | G |
| Cross-dub 2 x 2 | Q2 | Q2 (confounded) | Q2 | G | G | G | G | G | G |
| Training-language test | n/a | Q1 (ja-FT vs en-FT) | n/a | n/a | n/a | Q1 (pair with AVH ja) | n/a | Q1 | n/a |
| Calibration (offset hits at equal confidence) | D (exploratory) | D | G (needs zero point) | G | G | G | G | G | G |
| Window sweep | n/a | n/a | Q1 | G | n/a | n/a | n/a | n/a | n/a |
Round 2 now adds: swap AUC, MultiTalk and stream edits for the six extra judges (tasks bk-materialise-*, bk-extra-*). Round 3 (after Phase 1 data): embedding dumps for the Wav2Lip and AV-HuBERT judges, viseme-matched windows for all embedding judges, versions for the new-language and cross-dub clips so the six extra judges can score them.

## 3. Sample size and power, in speakers
From `results/calpower` (simulated studies resampling the observed speakers; exploratory).
| Claim | Effect now | Speakers per language for 80% power | Have (ja) |
|---|---|---|---|
| SyncNet ja rejection above en | 66% vs 10% | about 20 | 73 TalkVid + 85 MultiTalk |
| StableSyncNet gap > 0 (SD units) | 0.68 SD | about 20 to 40 | enough |
| StableSyncNet ja rejection above en | 19% vs 10% | about 200 | 73, short by about 130 |
| Synchformer gap between speakers | about 0.1 SD | more than 400 (52% power at 400) | not reachable; use paired designs |
| Paired change in the gap (stream edits, speed) | design target 0.15 SD | 73 speakers detect 0.12 to 0.15 SD | enough |
Recommendation: pool Japanese across TalkVid (89 speakers in all of TalkVid) and MultiTalk (about 85 videos as speakers) for about 170, and collect about 100 more Japanese speakers so between-speaker claims reach 200 or more. Source: the login node's yt-dlp route (it works), a seed list of Japanese interview, vlog and lecture channels, Whisper language ID, S3FD face check and TalkNet active speaker, one clip per speaker. English is not the bottleneck (TalkVid has 4,834 English speakers); match English to 200 speakers. Do not collect more before Phase 1 says which judges need it.

## 4. Milestones
| By | Milestone | Gate |
|---|---|---|
| 30 Nov | Phase 1 tables for all nine judges on TalkVid and MultiTalk, swap AUC per language | go/no-go P1 |
| 3 Dec | Stream edits and embedding decomposition in, first cause ranking | |
| 10 Dec | ja-FT vs en-FT (3 seeds), viseme full run, cross-dub | |
| 17 Dec | Phase 2 written: causes ranked with effect sizes; red-team review | go/no-go Phase 3 |
| mid Jan | Phase 3 fix, 3 seeds, both datasets | |
| Feb | Paper draft, red team, internal review | submit early March [estimate] |
Dates are estimates that assume the queue keeps both H200s and the rtx slices busy.

## 5. Paper outline and what feeds each part
1. Introduction: sync judges filter training data and score talking-head models; claim that their confidence depends on language.
2. Related work: SyncNet, StableSyncNet (LatentSync), Synchformer, AV-HuBERT; known biases of speech and vision models (lit/ cards).
3. Setup: datasets (TalkVid, MultiTalk, new languages), nine judges, the 10%-English operating point and the fixed false-accept point. Table 1: judges (window, training data, training language share).
4. Establish: Figure 1, gap per judge per language with CIs, two datasets. Table 2, rejection at both operating points plus swap AUC. Figure 2, filter yield (how much Japanese data a LatentSync-style filter throws away).
5. Diagnose: Figure 3, speed dose response per judge. Figure 4, stream-edit dgap heat map (edits x judges). Figure 5, embedding decomposition (floor vs agreement). Table 3, cause ledger (each cause, test, effect, verdict), including training language (ja-FT, AVH ja) and cross-dub audio vs face. A qualitative panel of distance curves for matched windows.
6. Fix: Table 4, candidate fixes on the gap, swap AUC and filter decision, 3 seeds.
7. Limitations: few Japanese speakers per dataset, YouTube domain, generator confound in cross-dub.
Every number in the paper comes from a preregistered confirmatory run; exploratory results (viseme pilot, calibration) are labelled.
