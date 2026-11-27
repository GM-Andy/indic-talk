# Research plan: language-linked confidence bias in AV-sync judges

Written 26 Nov 2026. Target: Interspeech 2027 main track (deadline usually early March [estimate]); stretch: ICASSP 2027 or a TASLP journal version. Protocol: autoresearch-lab stages. This file sets the order of work. Status per experiment lives in the judge matrix below.

## 0. Where we are, honestly
- One solid fact: SyncNet v2 rejects 66% of in-sync Japanese clips at the cutoff that rejects 10% of English (TalkVid, 73 ja speakers). StableSyncNet 19%, Synchformer about 3%. SyncNet also penalises Korean and Chinese.
- Not yet shown: that the newer judges are biased. The StableSyncNet gap (0.68 SD) is real, but its rejection excess is underpowered. The Synchformer gap (about 0.1 SD) cannot be detected by comparing speakers at any sample size we can reach.
- Gates apply to claims, not to compute. No fix is claimed before Phase 2 names a cause, but architecture prototypes run now on a development split, so Phase 3 starts with working code the day Phase 2 closes. Selection uses validation speakers only; the held-out test speakers are scored once, at the end.

## 1. Three gated phases

### Phase 1. Establish (is there a bias, in which judges, how big, how general)
Claim P1: at least one modern judge (StableSyncNet, Synchformer, Wav2Lip expert or an AV-HuBERT judge) gives systematically lower confidence to in-sync Japanese than to in-sync English. The gap must replicate on a second dataset and must not come from worse discrimination.
Evidence needed, for each of the nine judges:
- the gap in English-SD units, and rejection at the 10%-English cutoff and at a fixed 1% swap false-accept rate, all with speaker-level 95% CIs, on TalkVid and on MultiTalk;
- swap AUC per language (true vs other-clip audio), so a low score is not just a broken clip;
- a paired within-clip test (speed or stream edits), which can detect 0.13 SD where comparing speakers cannot.
Go: P1 holds for at least 2 of the 6 non-SyncNet judges on both datasets (CI excludes 0). No-go: if only SyncNet shows it, the paper becomes "the most-used filter (SyncNet) is biased; modern judges mostly are not", and Phase 2 explains why the newer ones are robust.
Status: TalkVid core 3 judges done; six extra judges, swap negatives and MultiTalk are queued (round 1); paired stream edits on all nine judges are queued (round 2). Target: tables by 29 Nov.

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
Internals tests I1 to I9 (`research/internals/PREREG_INTERNALS.md`) decompose each score into energy, static and evidence factors and run gain and layer interventions; they run alongside C1 to C7, not after.
Go: at least one cause explains at least 50% of the gap (mediation share or causal dgap) in at least 2 judges, with the others ruled out or bounded. Target: written by 6 Dec.

### What the second dataset adds (27 Nov)
VoxBlink2 split A (1,509 clips; PR thread 3fu7o5, commit 9c93cb5): ja and ko are both rejected at the English-10% cutoff, SyncNet 40% and 41%, StableSyncNet 20% and 19%, Synchformer not (+3 points, n.s.). MultiTalk (red team, PR #14): SyncNet's ja penalty replicates; the other apparent failures are zero-point artefacts. D0 on TalkVid: Synchformer's offsets are as accurate in ja as in en but 18 points worse in hi and up to 17 in ko.
Reading: the bias is not "Japanese only" and not one judge's. Each judge has its own weak languages: SyncNet ja and ko, StableSyncNet ja and ko, Synchformer hi and ko. Korean is the one language weak in all three. New diagnosis tests that follow: (1) pair ja and ko against hi and zh on the same judge with the lip-motion and viseme measures already computed (are ja and ko the low-articulation languages?), (2) the stream-edit table per language, not only ja (the current 24b prints ja only; add ko and hi), (3) rerun the Synchformer per-language offset test on VoxBlink2 (queued for Kaggle). A cause that fits "ja and ko for SyncNet and StableSyncNet, hi and ko for Synchformer" must be shared across languages, so a pure training-language story is unlikely (Synchformer's training data differs).

### Is Synchformer the answer? (26 Nov, for the viva)
Not yet established, and not enough for a paper by itself.
- Its gap is small and does not replicate in sign: about 0.1 SD on TalkVid, reversed (-0.42 SD [estimate, one run]) on MultiTalk. Between-speaker tests cannot resolve 0.1 SD at any sample size we can reach (calpower). A "no bias" statement is therefore unproven, not shown.
- Its read-out is odd: our score is p(offset 0 s), and 64% of English clips are saturated below 0.01 with a +0.2 s zero-point lean. Per-language offset accuracy has never been checked. That is the first test (D0 below).
- It is the 4.8 s, ViT-scale judge. SyncNet (0.2 s window, a few million parameters) is still the default data filter and the LSE metric in lip-sync papers, so SyncNet's bias is what reaches datasets and benchmarks. Telling people to switch is cheap to say but costs about 100x the compute for filtering at scale.
So the contribution is a cheap judge that has Synchformer's language robustness, plus the explanation of why, plus the harm of not having one.

### Phase 3. Fix: a judge with no room for the bias
Four directions beyond analysis. Each has a test that runs now and a go/no-go.
| | Direction | Compute | Test now | Go / no-go |
|---|---|---|---|---|
| D0 | Is Synchformer really robust? Per-language offset accuracy and calibration at the 0 and +-0.2 s classes, full posterior (needs I6 logits), paired stream edits (queued) | about 3 GPU-h | I6, bk-streams, bk-extra on 9 judges | Go to D1 or D3 only if the paired gap is under 0.1 SD in every language with CI; if Synchformer shows a gap in paired tests, D1 and D3 become "who is robust" and D2 carries the paper |
| D1 | Distil Synchformer into a SyncNet-cost judge (teacher soft labels on en, ja and new-language clips, offset-contrastive loss, small conv or GRU student) | about 40 GPU-h, 3 seeds, StableSyncNet-scale student | teacher logits already saved by I6; student smoke on 2k clips | Go if student keeps swap AUC within 0.02 of Synchformer on held-out speakers and ja rejection excess is under 5 points at 10%-en cutoff, at 10x or more speed. No-go if student inherits SyncNet's gap |
| D2 | Which ingredient makes the robust judge robust? Ablate context length (window sweep, queued), training data (ja-FT vs en-FT, AV-HuBERT ja vs en), and features (frozen MotionFormer or AST vs raw-pixel front end) in a small model | about 60 GPU-h | window sweep, ja-FT/en-FT, I4 gain, I9 layers | Go if one ingredient explains over 50% of the gap difference. The answer is the paper's WHY and sets the architecture of D1 and D3 |
| D3 | Adaptive-compute sequential judge: a recurrent (GRU) judge that reads windows until its posterior over offsets is confident, then stops; report accuracy against windows used per language | about 30 GPU-h | confidence-vs-length curves from existing per-window embeddings (CPU, 25c grid pipeline) | Go if clips need systematically more windows in ja than en (a direct measure of the bias, and the mechanism) and the stopping rule gives Synchformer-level accuracy at under 25% of its compute. No-go if windows needed are equal across languages |
| D4 | Downstream harm: filter a Japanese-heavy pool with SyncNet, StableSyncNet and the new judge; measure how many ja speakers survive, then fine-tune a small lip-sync generator (or LatentSync-style head) on each filtered set and score ja vs en | about 80 GPU-h for generator runs; filter audit on CPU now | yield audit (queued, yield-score), counts of surviving speakers per language at LatentSync's LSE-C >= 3 | Go if ja yield under half of en yield at a 10%-en cutoff. Generator fine-tune only if the audit is positive; it gives the application section |
Fallback framing if StableSyncNet also turns out clean (27 Nov): the first audit already shows it. Its rejection excess is small (ja 83% pass vs en 90% at the English 10th percentile, CIs overlap; `results/d4_audit`) while its mean gap is 0.68 SD and underpowered. So the question may not be "which judges are biased" but "SyncNet is biased and StableSyncNet is not: which ingredient differs?" That makes D2 the core, as a pairwise contrast with five candidate ingredients: (1) training data and language mix (VoxCeleb2 + HDTF, 53% English, vs LRS2 BBC English), (2) window (0.64 s vs 0.2 s), (3) normalisation (L2-normalised cosine vs raw Euclidean), (4) input preprocessing (the BGR issue; `bk-bgr`, p97), (5) architecture (attention and ResNet vs plain convs). Each ingredient is tested by a swap that keeps the others fixed (I2 factor split, I4 gain, the 25c grid with cosine on SyncNet embeddings, ja-FT vs en-FT, window sweep). Do not pivot before the BGR rescore (does RGB input change StableSyncNet's gap?), MultiTalk batch 2 and the D0 numbers are in: today's evidence cannot separate "StableSyncNet is clean" from "its gap is below our power".

Order: D0 and the D3 and D4 audits run now (cheap and CPU or small GPU). D2 follows from the Phase 2 runs already queued. D1 starts the day D0 and D2 name what to distil. The paper's claim ladder: (1) the bias exists and is large in the standard filter, (2) we know why, (3) a cheap judge with the robust ingredient removes it, (4) here is the data and generator harm. Even if only (1), (2) and (4) land, it is a paper beyond an audit; (3) is the novel DL part.

### Phase 3. Fix: a judge with no room for the bias
The paper needs new DL work, not only an audit. The track starts now on the development split and is selected on validation only.
- A1 salience-invariant score (zero training): normalised cross-correlation of per-clip whitened streams, a CCA readout. Provably unchanged when either stream's dynamics are rescaled. Tested with the I4 gain sweep.
- A2 trained invariant judge: the A1 readout trained end to end with an offset-contrastive multilingual loss, so agreement, not size, carries the decision. Built on the StableSyncNet encoders (fast, 20x speedup already in hand).
- A3 amplitude-normalised temporal front end (divisive normalisation over time) replacing the single linear temporal kernel, if I4 shows the front end carries the gap.
- Baselines: cohort Z-norm, balanced multilingual fine-tune (ja-FT), the 25c rule grid winner.
Which of A1 to A3 goes in the paper depends on the Phase 2 cause; all three are cheap enough to prototype in parallel. Every fix is judged on the ja gap, swap AUC (no drop over 0.02) and the filter decision at a fixed false-accept rate, 3 seeds, held-out speakers, both datasets. Target: test-set numbers by 14 Dec.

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

## 4. Milestones (compressed 26 Nov)
| By | Milestone | Gate |
|---|---|---|
| 29 Nov | Phase 1 tables for all nine judges on TalkVid and MultiTalk, swap AUC per language | go/no-go P1 |
| 1 Dec | Stream edits, embedding decomposition, internals I1 to I9 in; first cause ranking. A1 scored on dev | |
| 4 Dec | ja-FT vs en-FT (3 seeds), cross-dub, new languages, VoxBlink2 Japanese speakers scored | |
| 6 Dec | Phase 2 written: causes ranked with effect sizes; red-team review | go/no-go Phase 3 |
| 11 Dec | A2/A3 trained, 3 seeds, chosen on validation | |
| 14 Dec | Test set scored once, both datasets; claims ledger locked | |
| 21 Dec | Full paper draft; red team; then internal review and buffer until the March deadline | |
How we hit these dates:
- Parallel compute: HPC (both H200s plus the rtx slices, held by long-lived backlog workers), Kaggle (2 GPU sessions) and Colab (one L4) via `colab/offhpc_*.sh`, plus free HPC CPUs for materialising versions, rule grids and analysis.
- Packing: one job scores many conditions per decoded video (frames, landmarks and judge states cached per file; StableSyncNet batched, about 20x faster). Smoke tests gate every full run, so failures cost minutes.
- Analysis scripts are written before data lands (24b, 25b, 26b, 28b), so a result is a table within an hour of collection.
- Speaker count: VoxBlink2 Japanese (other thread) and new scraped speakers raise ja toward 200 for the between-speaker claims.

## 5. Paper outline and what feeds each part
1. Introduction: sync judges filter training data and score talking-head models; claim that their confidence depends on language.
2. Related work: SyncNet, StableSyncNet (LatentSync), Synchformer, AV-HuBERT; known biases of speech and vision models (lit/ cards).
3. Setup: datasets (TalkVid, MultiTalk, new languages), nine judges, the 10%-English operating point and the fixed false-accept point. Table 1: judges (window, training data, training language share).
4. Establish: Figure 1, gap per judge per language with CIs, two datasets. Table 2, rejection at both operating points plus swap AUC. Figure 2, filter yield (how much Japanese data a LatentSync-style filter throws away).
5. Diagnose: Figure 3, speed dose response per judge. Figure 4, stream-edit dgap heat map (edits x judges). Figure 5, embedding decomposition (floor vs agreement). Table 3, cause ledger (each cause, test, effect, verdict), including training language (ja-FT, AVH ja) and cross-dub audio vs face. A qualitative panel of distance curves for matched windows.
6. Fix: Table 4, candidate fixes on the gap, swap AUC and filter decision, 3 seeds.
7. Limitations: few Japanese speakers per dataset, YouTube domain, generator confound in cross-dub.
Every number in the paper comes from a preregistered confirmatory run; exploratory results (viseme pilot, calibration) are labelled.
