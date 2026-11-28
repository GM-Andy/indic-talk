# Judge filtering benchmark: plan (28 Nov 2026)

Question (owner, 28 Nov): which lip-sync judge filters talking-head training data best, measured by more
than AUC, and which biases other than language show up? Owner's hypothesis: fixing language bias also
improves overall performance.

Status: exploratory. Everything here reuses per-clip scores already produced by queue tasks. Results generate
hypotheses; the confirmatory check is the held-out VoxBlink2 split B speakers (PLAN.md D6), scored once.

## Data (dev splits only)
| Set | Clips | Speakers | Languages | Negatives | Source tasks |
|---|---|---|---|---|---|
| TalkVid study set | 604 | 435 | en ja ko zh hi | swapped audio | bk-streams-s*, bk-extra-* |
| MultiTalk design dev (aligned v2 build) | 176 to 228 | 176 to 201 | en ja zh hi | swap, shifts +-2/5/10 frames | bk-design2-* |
| VoxBlink2 design dev (split A) | 574 | 300 | en ja ko zh | swap, shifts | bk-design-*, bk-design2-synch-vb2 |
| TalkVid design dev (v2) | 193 | | | shifts only (swap set is the 604) | bk-design2-* |
The first TalkVid/MultiTalk design build was 2 to 10 frames misaligned and is not used.
Judges: SyncNet, StableSyncNet, Synchformer (VGGSound and AudioSet), Wav2Lip expert, six AV-HuBERT variants,
PJ (3 seeds) and cohort-scored SyncNet (TalkVid only; their negative is one cohort clip, not the same swap).

## Metrics
1. Swap rejection: AUC, EER, false reject rate (FRR) at 1% and 5% false accept rate (FAR), per dataset and
   pooled with one threshold. FRR is speaker-weighted; speaker-clustered bootstrap, threshold re-estimated
   in each resample.
2. Calibration: Platt scaling on a random half of speakers (5 split seeds), Brier and 10-bin ECE on the rest.
3. Threshold portability: threshold set at 1% FAR on VoxBlink2, applied to TalkVid and MultiTalk.
4. Offsets: offset error by shift size, absolute (judge zero point from VB2 in-sync clips) and relative to
   the same clip at shift 0; and a combined filter (score threshold plus |offset| <= 1 frame, 2 for Synchformer).
5. Nuisances: threshold fixed on clean clips, then FRR change, FAR and AUC under 22 visual and 16 audio
   edits; each source compared only with its own clean version (processing matched).
6. Failure slicing: per in-sync clip, margin u = probit(share of the dataset's negatives below it).
   FRR by attribute tercile, and one regression per judge (attributes z-scored within dataset, language and
   dataset dummies), speaker bootstrap. Attributes now: lip speed, F0 (gender proxy, F0 < 165 Hz [estimate]),
   F0 spread, loudness, speech-rate proxy, voiced share. Queued (bm-attr-*): face size, head pose, light,
   sharpness, insightface age and gender, WADA-SNR.
7. Hypothesis: paired comparisons of a judge and its language-targeted fix on the same clips (English FRR,
   non-English FRR, gap, overall FRR, AUC), and across judges the rank correlation of language gap with
   English FRR.

## Kill and reporting rules
- Report every judge, including ones that look broken (Wav2Lip expert), with the suspected cause.
- A result that looks too good is checked for leakage or a wrong negative first.
- No novelty claim: these are textbook metrics. The contribution is the measurement.

Scripts: bench_lib.py, bench_clean.py, bench_nuisance.py, bench_slices.py, bench_hyp.py. Outputs: out/*.csv.
