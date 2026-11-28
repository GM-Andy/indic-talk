# Methodology audit: lip-sync judge paper

28 Nov 2026. Living copy: https://claude.ai/artifact/STmu2D25YmvWYPvdhXnvKL (this file is a snapshot).

## Summary

The narrative is sound, but no claim in it is conclusive yet: every number is exploratory, and the four weakest links are ground truth, power, intervention artefacts and analytic freedom. All seven past failures share one root cause: the comparison we computed was not the comparison we thought, because something other than the intended lever differed between arms (processing, alignment, data size, split, variance). The fix is structural, not more care: every claim gets one frozen primary contrast, a sham arm that matches everything except the lever, a verified ground truth, a sample size computed before running, and one unblinding on new speakers.

The narrative (judges measure familiar, visible lip evidence rather than sync; a fixed threshold rejects in-sync slow, degraded or unfamiliar speech; fix = more diverse training plus an "insufficient evidence" option) maps onto six claims. Their status today:

| Claim | What it needs to show | Status | Biggest threat |
| --- | --- | --- | --- |
| C1 Evidence | Removing mouth evidence lowers confidence more than it lowers discrimination | Strong direction, 11 judges, 2 datasets | Swap AUC is at ceiling, so "discrimination intact" is untested; slow-speech edits carry interpolation artefacts that grow with the dose |
| C2 Familiarity | Training distribution causally sets which groups pay | Strong for AV-HuBERT, partial for StableSyncNet and PJ | Language is confounded with domain (TED vs TV), data size and convergence; the main effect of test language mixes familiarity with intrinsic evidence |
| C3 Harm | Deployed thresholds reject in-sync ja and low-articulation speakers at a higher rate | Clean-clip harm is moderate (LSE-C >= 3 ratio 0.81, missed the 0.67 bar); large only under degradation | No verified in-sync ground truth; 1% FA cutoffs rest on 1 to 3 negative clips; degradation prevalence in real corpora is unmeasured |
| C4 Benchmark | Ranking of judges as filters | Descriptive, plausible | Per-judge pipeline validity (Wav2Lip at chance, extra judges AUC 0.5 on shifts, Synchformer score chosen after seeing AUC) |
| C5 Fix, more data | Language-mixed training closes the gap without hurting English | One positive result (SyncNet en to en+ja), size-confounded | Data size, seeds counted as speakers, no hard negatives |
| C6 Fix, abstain | A third output holds back low-evidence clips without raising false accepts | Failed twice (EASJ abstain 0 to 2%; PonderNet lost discrimination) | No validated evidence estimate; selective prediction can widen group gaps |

Three changes give the most return per GPU-hour: (1) a verified, offset-corrected gold set and offset-invariant scoring before any between-language comparison; (2) making the primary claims paired (within clip, within speaker, within model) where power is achievable, and keeping between-speaker language gaps as prespecified, powered secondary estimates; (3) a crossover training design (train on en, ja, ko each at matched size and domain, test on all) whose diagonal advantage is the clean estimate of familiarity.

## Flaw register

32 flaws in five groups: 6 critical, 14 high, 10 medium, 2 low. Critical means a headline claim could be wrong in sign or size; high means a reviewer can reject it; medium means it costs precision or credibility. The seven past failures map to F1 (misaligned build, English offsets), F11 (double-processed speed-up), F14 (erasure), F16 (size confound), F20 (33-speaker calibration) and F23 (test split read).

### A. Ground truth and measurement validity

| ID | Flaw | Kind | Severity | Claims | Evidence |
| --- | --- | --- | --- | --- | --- |
| F1 | No verified in-sync ground truth. "In sync" means "from the source", yet about a third of clips sit 2 or more frames off, TalkVid English carries more offsets than Japanese (34% vs 22% off-zero), and builds carried a constant -2 frame offset and, in one build, a language-dependent 2 to 10 frame offset | Quant | Critical | C3, C4, C6, all FR numbers | benchmark s2; pj\_bias\_taxonomy s1; D2 deviations 1 |
| F2 | The judge-free reference is not validated. Injected-shift test is tautological (it moves phone times only), yield is 23% and lower for Japanese, ko/zh/hi have no reference, and the human frame-step check never ran | Quant | Critical | C3 | D2 deviations 2 |
| F3 | Circular selection. Keeping clips by LSE-C's own best lag, or calling clips in sync because SyncNet and AV-HuBERT agree, uses judge outputs to define the truth the judges are tested against. Two judges agreeing can share a zero-point convention | Qual | High | C1 to C4 | pj\_bias\_taxonomy s1 caveat; benchmark s2 |
| F4 | Negatives are easy and inconsistent. One swap per clip from a different speaker; PJ and cohort scores use a different negative from the official judges, so their FRRs are not comparable | Quant | High | C1, C4, C5 | benchmark caveats; calib s4 |
| F5 | The 1% FA cutoff rests on 1 to 3 clips. With about 150 to 230 English swaps, 1% is 1.5 to 2.3 clips; the cutoff's relative standard error is about 80%. Every FRR at 1% FA inherits this | Quant | Critical | C3, C4, C5 | power check in this audit |
| F6 | Score definitions changed after seeing results. Synchformer went p\_true, p\_corr, max(p0, p+5); the language-prior verdict for Synchformer flips with the choice (0.11 SD vs 0.44 to 0.55 SD) | Quant | High | C2, C4 | redteam Synchformer caveat; D2 deviation 3 |
| F7 | Judge validity not established per pipeline. Wav2Lip expert at chance ("probably our pipeline"), extra judges have AUC about 0.5 on +-5 shifts (offset search inside the score), HPC MultiTalk arm had swap AUC 0.40 to 0.70 (pairing bug), course extractor gives ja rejection 39% vs 66% in the main pipeline | Quant | High | C4, all cross-judge claims | UPDATE\_27NOV s6, s8; benchmark s1 |
| F8 | Three crop and scoring paths produced tables that were compared as if one (08\_judges, rep\_judges, 20\_more\_judges) | Quant | Medium | C2, C4 | DESIGN.md |
| F9 | Covariates are noisy and some were wrong. Speech rate was 8.8 words/s (uroman read kanji as Mandarin); lip speed depends on face size, resolution, fps and beards. Adjusting for a noisy mediator under-removes it, so the "unexplained, so familiarity" residual (about 40%) is inflated by measurement error | Quant | High | C2 (observational part) | START\_HERE s2; decision\_judge window decomposition |
| F10 | Group labels unchecked. Language from metadata or Whisper p >= 0.5, Hindi vs Urdu, code switching, voice-over clips (the Viva 2 Hindi artefact); gender is an F0 < 165 Hz proxy | Qual | Medium | C2, C3, C4 slices | DESIGN.md E; benchmark s4 |

### B. Interventions and controls

| ID | Flaw | Kind | Severity | Claims | Evidence |
| --- | --- | --- | --- | --- | --- |
| F11 | Processing artefacts of edits. r1null was double-processed and cost SyncNet -0.51 SD alone, which created H1 and the 45% figure. The new single-pass ladder still differs from untouched clips (0.04 SD) and fails its own sham check for both ja-trained AV-HuBERTs (+0.13) | Quant | Critical (past), High (now) | C1 | redteam claim 1; ladder |
| F12 | Interpolation load grows with the dose. At r099 each output frame is interpolated from a near neighbour; at r050 half the frames are true midpoints, and atempo 0.5 is a heavy WSOLA stretch. So "slow speech" is confounded with "more synthetic, blurrier frames", which is itself mouth-evidence loss. The sham does not match artefact size | Qual | High | C1 slow-speech claim | PREREG\_DOSE ladders; pj\_results s4 (PJ slope flips sign on edits) |
| F13 | Discrimination is measured where it cannot move. Swap AUC is 0.96 to 0.99, so the "AUC drop < 0.02, therefore bias not honest uncertainty" rule has almost no room to fail. Hard negatives (2 to 5 frame shifts) are the sensitive test, and for extra judges they were not usable | Quant | High | C1, C6 | PREREG\_DOSE decision rules |
| F14 | Representation edits lack the right nulls. "Motion erasure" removed the top-4 variance directions; stitching removed information (S5b). Needed: same-rank random directions, same-rank top-variance directions, and matched reconstruction loss | Qual | High | Internals, course fix | redteam sibling results |
| F15 | Mouth-amplitude warp too weak to test amplitude (1.13x achieved; k000 only -0.11 SD). A null here is uninformative, not "amplitude does not matter" | Qual | Medium | C1 | PREREG\_DOSE addendum |
| F16 | Training-language contrasts confound language with domain, size and init. AV-HuBERT en vs ja share no init (cosine 0.001) and differ in corpus (TED vs Japanese TV); PJ en+ja has twice the data; StableSyncNet T is driven by en-FT widening the gap, with FT data that was never offset-checked | Qual | Critical | C2, C5 | redteam correction; pj\_bias\_taxonomy s4; d1\_trainlang |
| F17 | Fine-tunes stop at a fixed step count, not at matched convergence; one language can be under-trained relative to the other | Quant | Medium | C2, C5 | d1\_trainlang setup |
| F18 | Fine-tunes never scored on negatives (swap AUC missing for the StableSyncNet pair), so a confidence-only shift is not ruled out | Quant | High | C2, C5 | d1\_trainlang caveats |

### C. Statistics

| ID | Flaw | Kind | Severity | Claims | Evidence |
| --- | --- | --- | --- | --- | --- |
| F19 | Analytic freedom. Over 11 judges, 3 datasets, 5 languages, 38 edits, 4 operating points and 3 to 4 score variants, the number of possible contrasts is in the thousands; families for Holm were drawn after the fact | Quant | Critical | All | all results files |
| F20 | Underpowered cells. VB2 dev has about 75 speakers per language; held-out English for calibration is 32 to 33 speakers; bilingual en-ja is 27 speakers (minimum detectable 0.48 SD). A 10-point FR gap (5% vs 15%) needs about 200 speakers per group after Holm | Quant | High | C2, C3, C5, C6 | DESIGN.md power; calib caveats; this audit |
| F21 | Seeds treated as fixed. Fix comparisons bootstrap speakers only; PJ seed 2 differs visibly (Hindi FR 18%); 3 seeds is below the lab standard when the effect is under 2 seed SDs | Quant | High | C5 | calib s4; pj\_results s2 |
| F22 | Bootstrap at the boundary. FRRs near 0 give degenerate CIs such as "0 (0 to 0)"; percentile bootstrap undercovers with few clusters and rare events | Quant | Medium | C3 | d2\_design\_dev tables |
| F23 | Test split read once by accident (d1\_trainlang), and TalkVid 577 has no untouched split at all; VB2 split A dev has been explored heavily | Qual | High | Every claim that uses those sets as confirmation | d1\_trainlang caveats |
| F24 | "Q test p > 0.05 means general" with 3 datasets accepts the null of a test with almost no power | Quant | Medium | C2, C3 | PLAN.md s5 |
| F25 | Ratio estimands (share of gap removed, mediation share) are unstable when the denominator is small and inherit covariate error; 45% (CI 19 to 79) is typical | Quant | Medium | C1, C2 | START\_HERE s2 |
| F26 | Regression to the mean in near-threshold flip analyses. Groups that start nearer the threshold flip more under any noise; the matched check uses 8 coarse bins with large weights on few English clips | Quant | Medium | C1 symmetry, calib s3 | calib s3 |
| F27 | Units differ across results: English SD per dataset vs pooled, "10% English FR" vs "1% FA" vs "5% FA" vs LSE-C >= 3. Numbers that look comparable are not | Qual | Medium | All | all results files |

### D. Process

| ID | Flaw | Kind | Severity | Claims | Evidence |
| --- | --- | --- | --- | --- | --- |
| F28 | Silent failures. rc 0 with 0 TextGrids (no set -e), corrupt model blobs, import-order errors, a shared temp wav race, scoring jobs that left no rows | Quant | High | Any affected run | d2-error-rates memory; d1\_trainlang |
| F29 | Build provenance tracked in prose. Which clip build (versions, design\_versions, v2) fed which table is recovered by reading notes, which is how misaligned builds slipped in | Qual | Medium | All | redteam provenance note |
| F30 | Claims propagate before review. The lag-contrast "articulation meter" reached memory and the narrative and was withdrawn within the hour | Qual | Low | Narrative | pj\_bias\_taxonomy correction |

### E. Fit with the narrative

| ID | Flaw | Kind | Severity | Claims | Evidence |
| --- | --- | --- | --- | --- | --- |
| F31 | "Less evidence lowers confidence" is what an honest detector should do. The paper's claim must be the calibration excess (confidence falls more than discrimination, and unequally by group), with a primary estimand that can fail. Today it is argued, not measured. Two more gaps: "familiar" is written as "language" though the causal evidence is "training distribution", and the abstain half of the fix has no positive result | Qual | High | C1, C2, C6 | NARRATIVE s9 risk 1; decision\_judge RESULTS |
| F32 | Harm is shown at doses whose real-world prevalence is unknown. If crf 40 or 8 fps clips are rare in TalkVid, HDTF or VoxCeleb, the large-harm result is hypothetical | Qual | Low (easy fix) | C3 | redteam "Does it matter" |

## Changes that make the key experiments conclusive in one pass

A result is conclusive in one pass when four things hold before the run: the truth it is scored against is verified, the comparison differs only in the intended lever, the sample is big enough to detect the smallest effect we would care about, and the analysis is frozen and run once on data nobody has looked at. Each subsection below closes one of those.

### 1. Ground truth first (closes F1, F2, F3, F32)

1. **Offset-invariant scoring for every confidence comparison.** Score every judge as the maximum over lags within +-3 frames of its own zero point (PJ and fixed-lag scores get the same search). Native offsets up to 3 frames then cannot create a false reject, so the offset confound is removed by design rather than by exclusion. Offset estimation is reported separately as its own task.
2. **Gold set, inspected by hand.** 60 clips per language per dataset (CI half-width about +-8 points on a 10% defect rate), drawn at random within strata, inspected blind to scores (protocol in subsection 7). Gives defect and offset prevalence per language, and is the reference that validates any automatic aligner. Two annotators on a 20% overlap; report Cohen's kappa; a disagreement over 1 frame goes to a third look.
3. **Leave-one-judge-out alignment.** Where an aligner is needed (training data, FR on exact-zero clips), align with an ensemble that excludes the judge being evaluated, and show the headline is unchanged when the aligning judge is swapped. Validate the aligner on the gold set, not on injected shifts.
4. **Measure natural degradation.** Read fps, bitrate, resolution and a blur score for every clip of TalkVid, HDTF, VoxCeleb2 and VoxBlink2 (CPU). Report harm at the deployed thresholds under the natural mix, and say what share of real data sits at each dose.

### 2. Negatives and operating points (closes F4, F5, F13, F27)

- 20 swap donors per in-sync clip (same dataset and language, different speaker, matched gender where possible), plus shifts of +-2, 3, 5 and 8 frames as hard negatives. With about 150 English clips that is about 3,000 negatives, so the 1% cutoff rests on about 30 clips (relative SE about 18% instead of 80%).
- One primary operating point for the whole paper: 1% false accepts on English swaps, cutoff fit on a separate calibration split of English speakers (at least 100). Report LSE-C >= 3 (deployed) and 5% FA as preregistered secondaries. Drop the "10% English FR" convention except for comparison with prior work.
- Discrimination is measured on hard negatives (AUC and FA at +-3 to 5 frames), not only on swaps, because swaps sit at the ceiling.
- One unit: English SD per judge from the pooled English calibration split, fixed before the run.

### 3. One primary estimand per claim

| Claim | Primary estimand (one number per judge) | Design | Pass rule | Kill rule |
| --- | --- | --- | --- | --- |
| C1 Evidence | Calibration excess at each dose: FR at the fixed clean cutoff minus FR at the dose's own 1% FA cutoff, and the same for hard-negative AUC | Paired within clip, all doses, sham arm (subsection 8) | CI above 0 for at least 2 dose families and at least half the judges, with the sham below 0.05 SD | Excess within +-2 points for every family once hard negatives are used |
| C1 by group | Language x dose interaction on the calibration excess | Paired within clip, ja and en, matched on clean probability by exact clip-level matching, not bins | Interaction CI excludes 0 for at least 2 judges | Interaction CI within +-3 points |
| C2 Familiarity | Diagonal advantage: mean of (score of language L by model trained on L) minus (score of L by models trained on other languages), averaged over L | Crossover: same init, same steps-to-convergence, same hours, same domain, offset-checked data, train on en, ja, ko; test all on the same clips | Diagonal advantage CI above 0 with hard-negative AUC within 0.01 across models | CI within +-0.1 SD |
| C3 Harm | FR difference (L minus en) and (low minus high articulation tercile) at the deployed and primary cutoffs, on gold-verified, offset-invariant scores, mixed logistic model with speaker random effect | Between speaker, balanced sample of 600 new speakers per language (subsection 4) | CI excludes 0 for SyncNet and at least one modern judge in 2 datasets | Gap within +-3 points |
| C4 Benchmark | Rank of each judge by FRR at 1% FA, with bootstrap rank intervals | Same clips, same negatives, validity gate passed | Top and bottom ranks stable on split B (Kendall tau >= 0.7) | tau < 0.4 |
| C5 More data | Change in gap and in English FRR, fix minus size-matched English-only control, same steps | Paired by seed and clip, 5 seeds | Gap shrinks (CI excludes 0) and English FRR non-inferior within 1 point | English FRR worse by more than 1 point |
| C6 Abstain | Per-group risk-coverage curves; FR among decided clips at fixed coverage per group | Same clips | At 90% coverage per group, FR gap shrinks with FA unchanged; abstain rate not higher for any group than its excess FR | Abstention concentrates on one language without lowering its FR |

The crossover for C2 is the key design change. The main effect of test language mixes familiarity with how much visible evidence a language carries; the train x test interaction cancels both language difficulty and overall model quality, which is exactly the confound in F16. Three training languages also tests the "own-language pull" directly.

### 4. Sample sizes (closes F20)

Assumptions \[estimate\]: ICC 0.6, 2 clips per speaker, alpha 0.05 two-sided, power 0.8, Holm over 4 language contrasts per judge.

| Contrast | Effect we must detect | Speakers per group |
| --- | --- | --- |
| Between-speaker gap (z) | 0.5 SD | 72 |
| Between-speaker gap (z) | 0.3 SD | 199 |
| Between-speaker gap (z) | 0.2 SD | 447 |
| FR difference | 5% vs 20% | 107 |
| FR difference | 5% vs 15% | 200 |
| FR difference | 5% vs 10% | 618 |
| FR difference | 2% vs 6% (TalkVid clean SyncNet) | 534 |
| Paired dose effect (retest r = 0.95), Holm over 22 edits | 0.1 SD | 152 clips |
| Paired language x dose interaction, Holm over 22 edits | 0.1 SD | 304 clips per language |
| Paired language x dose interaction | 0.2 SD | 76 clips per language |

Consequences. The clean-clip FR gaps we have seen (2 to 8 points) need 500 or more speakers per language. With today's data (about 75 to 125 speakers per language) they become descriptive with stated minimum detectable effects. The paired designs (C1, C2 crossover, C5) reach their targets with the speakers we have, so they carry the primary claims. Split B must be counted before the prereg is written; if it has fewer than about 100 speakers per language, its role is a sign-and-interval check (D6), not a test of FR gaps.

Decision (owner, 28 Nov): the paper confirms the clean-clip gaps at full power, so the confirmatory sample is **600 new speakers per language** for en, ja, ko and zh (2 clips each, about 4,800 clips). That covers the hardest row above (5% vs 10% after Holm, 618) with a small margin for exclusions. Hindi needs a second source, since VoxBlink2 has none. At 600 per language the minimum detectable between-speaker gap is about 0.17 SD after Holm, so Synchformer-sized effects (0.1 SD) stay with the paired designs. Collection is CPU and download work, not GPU: count VoxBlink2 candidate speakers first, then scrape under the existing rules (cookies, 2 workers, 6 to 15 s sleeps); 4,800 clips is roughly 15 to 30 hours of downloading \[estimate\]. For the 2 Dec talk, the paired designs carry the claims at the scale we already have (subsection 11).

### 5. Seeds (closes F21)

- Any claim about a trained model (C2, C5, PJ) uses at least 5 seeds per arm, the same seed list in every arm, and a two-level bootstrap (resample seeds, then speakers within seed). Rule of thumb: seeds k >= (3 x seed SD / effect)^2; with the StableSyncNet seed SD of 0.09 SD and a 0.3 SD effect, 3 suffice, but FR effects of 5 points with a 3-point seed SD need 4 to 5.
- Report every seed, including diverged ones, in the table, not only the mean.
- Train to matched validation loss or report both a fixed-step and a matched-loss checkpoint (F17).

### 6. Covariates and labels (closes F9, F10)

- Measure lip speed two ways (MediaPipe and FAN) and use their agreement to estimate reliability; correct mediation shares for attenuation or report them as lower bounds.
- Language labels confirmed by Whisper LID p >= 0.8 plus the gold-set check; drop code-switched clips. Gender is reported as "F0 band", never as gender, unless labelled by hand.
- No ratio estimands as primary results (F25); report absolute changes in SD or points.

### 7. Manual data inspection protocol (closes F1, F10)

Who: owner plus one volunteer, zero cost, about 6 hours each. Tool: a frame-stepper with a click track (ffplay or the existing label sheet in `research/backlog/label_check/`). Blind: clips named by blind id, no scores shown.

Per clip, record:

1. Is the visible face the speaker (not a voice-over or interviewer)? yes / no.
2. One speaker audible? yes / no.
3. Language as labelled? yes / no / mixed.
4. Mouth visible for over 80% of frames (no hand, mic, beard covering the lips)? yes / no.
5. Offset: frame of first bilabial closure vs its burst, in frames, sign convention fixed in the sheet.
6. Defects: music bed, dubbing, letterbox, wrong crop, frozen frames, variable frame rate.

Three passes, each written down before the main run: (a) the random gold set above; (b) the top and bottom 20 clips per judge and language by score (outlier review, catches pipeline bugs); (c) every cell that changes a conclusion or looks too good, before it is written up. Exclusion rules are fixed in the prereg from pass (a); pass (b) and (c) can only trigger a bug fix and a rerun of all arms, never a selective exclusion.

### 8. Controls for every intervention (closes F11, F12, F14, F15)

| Intervention | Sham (matched processing, no lever) | Negative control (lever on the wrong place) | Positive control (known to work) | Manipulation check |
| --- | --- | --- | --- | --- |
| Speed ladder | Double sham: interpolate every frame at 1.0x with the same share of true-midpoint frames as each dose (r050: 50% midpoints) and run atempo down then up by the dose factor | Speed change applied to audio and video of a silent stretch | +-5 frame shift, must drop the score | Measured lip speed and syllable rate per clip |
| Natural-rate control | Same speaker, slow vs fast natural segments (bottom vs top within-speaker syllable-rate quartile) | Same speaker, matched rate, different segment |  | Syllable rate from forced alignment |
| fps, crf, blur | crf 18 re-encode, same container and filter chain | Same degradation outside the mouth box | Full mouth occlusion | PSNR in the mouth box |
| Occlusion | Re-encode only | Forehead patch, same pixel count (exists, keep) | 100% mouth patch | Mask coverage |
| Mouth warp | Warp with k = 1 through the same code | Warp applied to the chin | Lip-only video replaced by a static frame | Achieved aperture ratio; do not interpret if under 1.3x |
| Representation edit (erasure, steering, patching) | Same-rank random directions (20 draws) and same-rank top-variance directions | Edit at a layer with no language decodability | Edit that destroys sync (swap AUC must fall) | Reconstruction error matched across arms; hard-negative AUC within 0.01 |
| Stitching | Self-stitch through the same bottleneck rank | Donor from a model trained on the same language |  | Information loss matched (S5b, S5c) |
| Training-language swap | Same language, different seed | Train on a language not in the test set | en+ja vs en at matched size | Training loss curves, offset audit of training data |

Rule: an intervention effect is reported only as (lever minus sham), and only if the sham itself moves the score by less than 0.05 SD. Any arm whose sham fails is excluded from that judge's claim and reported.

### 9. Preregistration, blinding and multiplicity (closes F6, F19, F24)

1. **Freeze per judge**: score definition, crop path, zero point, operating point, English SD. Synchformer's score is chosen on the calibration split by a rule written now (highest hard-negative AUC on English), not by language results.
2. **Blind analysis** (the physics practice): run the frozen analysis on the confirmatory data with language labels permuted within dataset. Fix bugs there. Unblind once, by a single commit that swaps in the true labels.
3. **Multiplicity**: a primary family of at most 7 tests (the table in subsection 3), tested in fixed sequence (C1, then C2, C3, C5); a claim further down the sequence is only tested if the one above passed. Secondary family (per-language, per-judge cells): Benjamini-Hochberg at 10%. Everything else is labelled descriptive.
4. **Specification curve**: for each primary result, report it over all reasonable analysis choices (score variant, offset handling, operating point, exclusion rule, mixed model vs bootstrap). A claim stands only if at least 80% of specifications agree in sign and 50% are significant.
5. **Heterogeneity**: report the random-effects estimate and its prediction interval across datasets; say "not tested" when 3 datasets cannot estimate tau; never read Q p > 0.05 as "general".
6. **Intervals**: mixed logistic model or Wilson intervals with cluster correction for rates below 5%; BCa bootstrap otherwise.

### 10. Held-out data scored once (closes F23)

- Split assignment by hash of speaker id, written to a manifest with a checksum. The loader refuses split B and test rows unless a file `UNBLIND_<claim>` exists, which is created only by the freeze commit.
- TalkVid 577 and VB2 split A dev are discovery sets from now on; no number from them is called confirmatory.
- Confirmatory order: split B (new speakers, same source), then the dataset test splits, then VividHead with written predictions (clip level, flagged optimistic). A different-source set with speaker ids stays the stretch goal and should be sought now (CPU scraping), since split B shares the pipeline with split A.
- The accidental d1 test read is disclosed in the paper's appendix.

### 11. The 2 Dec course talk: paired experiments only

The talk shows one establish, diagnose, fix cycle where every comparison is within clip or within model, so the speakers we already have are enough. All of it is labelled exploratory; it does not use split B or any test split.

| Step | Paired experiment | Data on hand | Detectable effect (80% power) |
| --- | --- | --- | --- |
| Establish | Calibration excess under fps 8 and crf 34 vs the crf 18 sham, SyncNet and Synchformer, with hard negatives (+-3 to 5 frames) added | TalkVid 604 clips (about 120 per language) and VB2 dev 578 | Dose effect about 0.05 SD; ja x dose interaction about 0.15 SD |
| Diagnose | Same clips, same edits, English-trained vs Japanese-trained AV-HuBERT: which language pays flips with the training data | Already scored | Large (2.7 SD shift), shown with the domain caveat |
| Fix | SyncNet fine-tune en vs en+ja at matched size and steps, 5 seeds, scored on the same held-out clips with swaps and hard negatives | Size-matched arms requeued | Gap change of about 4 points at 5 seeds \[estimate\] |

Each step reports the sham next to the effect, all seeds, and hard-negative AUC, so the talk already follows the rules the paper will use.

## Patterns from highly cited audits and causal papers

The audits that changed practice share five habits: a benchmark balanced by design, a verified ground truth, error rates at the system's real operating point per group, a matched comparison that removes the obvious confounds, and one mechanism test that separates two candidate causes. Causal-intervention papers add one more: the effect is always measured against a corruption or sham that matches everything except the lever. Details below are from the papers' abstracts and our existing lit cards; full texts should be checked before citing specifics.

| Paper | What they did | What we adopt |
| --- | --- | --- |
| [Gender Shades](https://dspace.mit.edu/handle/1721.1/114068) (Buolamwini and Gebru, FAT\* 2018) | Built a benchmark balanced by skin type and gender (1,270 parliamentarians), labelled phenotype with a defined scale, reported error per intersectional subgroup for deployed commercial systems; error reached 34.7% for darker-skinned women vs 0.8% for lighter-skinned men. Follow-up re-audit (Actionable Auditing) measured change after disclosure | Balanced confirmatory sample: equal speakers per language x articulation tercile x F0 band. Report intersections (language x articulation). Audit deployed operating points (LSE-C >= 3; LatentSync's StableSyncNet threshold). Release clip ids and the protocol so others can re-audit |
| [Koenecke et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149386) (PNAS 2020) | Five commercial ASR systems on matched Black and white speakers (matched on age and gender); human transcripts as truth; mean WER 0.35 vs 0.19. Separated the language model from the acoustic model by comparing identical short phrases spoken by both groups; the gap stayed, so it is acoustic. Reported the share of speakers above an "unusable" error level | Match groups on nuisances (face size, resolution, bitrate, fps, SNR, pose) by exact or propensity matching before comparing. Human-verified truth (gold set). The mechanism test is our same-content contrast: bilingual same-speaker clips and the training crossover play the role of identical phrases. Report the share of speakers whose clips all fail the filter, not only means |
| [Liu et al., model-based ASR fairness](https://arxiv.org/abs/2109.09061) (Meta, ICASSP 2022) | Mixed-effects Poisson regression of errors with speaker random effects, because subgroup comparisons were confounded and clustered | Our mixed logistic model for FR with speaker and video random effects, covariates fixed in the prereg (already in DESIGN.md; make it the primary FR model) |
| [Hutiri and Ding](https://arxiv.org/abs/2201.09486) (FAccT 2022) | Showed bias enters speaker recognition at data, evaluation and threshold stages; a threshold set on the whole population disadvantages minority subgroups; called for per-subgroup DET curves | Report per-group DET curves, not one AUC. Show the threshold-transfer result as a stage of harm. Fit thresholds on a calibration split and show what happens when a pipeline uses a threshold from another dataset |
| NIST FRVT Part 3, IR 8280 (2019, carded as nist\_ir8280\_2019) | False non-match rate at a fixed false match rate per demographic, one global threshold; image quality treated as a covariate and reported | Our primary operating point (1% FA on English, one threshold) is this design. Treat clip quality as a measured covariate and stratify by it |
| Mandasari 2013; Thienpondt 2021 (carded) | Quality-measure-aware calibration (duration, language) in speaker verification | The abstain option should be a quality-aware calibration (evidence estimate as a side input) evaluated with per-group risk-coverage, not a learned halting rule |
| Jones et al., selective classification (ICLR 2021) | Abstention can widen gaps between groups even when overall accuracy improves | C6 is judged per group: abstain rate and FR among decided clips, per language |
| Card et al., "With little power comes great responsibility" (EMNLP 2020) | Most NLP comparisons are underpowered; compute power before running | Subsection 4 power table becomes a gate in the pre-flight checklist |
| Bouthillier et al. 2021; Dodge et al. 2020 | Seeds, data order and split are separate sources of variance; fine-tuning results swing with seed | Two-level bootstrap over seeds and speakers; 5 seeds; report all seeds |
| Vig et al. 2020, causal mediation in neural models | Total, direct and indirect effects from counterfactual inputs and interventions on internal units | Decompose the gap with paired counterfactual inputs (speed, degradation) and model swaps, not regression residuals |
| Zhang and Nanda, best practices for activation patching (ICLR 2024) | The choice of corruption (noise vs matched replacement) and metric changes conclusions | Every intervention is read against a matched sham (subsection 8); report results under two sham choices |
| Hewitt and Liang, control tasks (EMNLP 2019); LEACE / INLP | Probe accuracy means little without a control task; erasure needs random-direction baselines | Internals (D4) only with control tasks and same-rank random and top-variance erasures; no mechanism claim from probes |
| MacCoun and Perlmutter, blind analysis (Nature 2015) | Analysts finalise code on blinded or shifted data, then unblind once | Label-permuted dry run, single unblinding commit |
| Simonsohn et al., specification curve (2020) | Report the result across all defensible analysis choices | Subsection 9 rule: 80% sign agreement across specifications |

## Pre-flight checklist for every job

No job enters the backlog until its spec file answers every item below; a "no" means the job is exploratory and its output may not be quoted as a finding. Items 1 to 6 are for the person writing the job, 7 to 11 are automated checks the worker should run, 12 to 15 apply before anyone reads the result.

**Before submitting (the question)**

- [ ] 1\. The job names the claim (C1 to C6) and the single primary estimand it informs, and the decision it changes. No claim, no GPU.
- [ ] 2\. Prediction and kill rule written in the spec before the run, with the effect size that would matter.
- [ ] 3\. Power: the spec quotes the minimum detectable effect for its speaker and seed counts (subsection 4 table). If the expected effect is below it, the job is redesigned (paired) or marked descriptive.
- [ ] 4\. Contrast check: list everything that differs between arms (processing passes, crop path, clip build, data size, steps, init, negatives, split). Exactly one item may be the lever; every other difference needs a sham or a matching arm.
- [ ] 5\. Controls named: sham, negative control and positive control from the subsection 8 table, and a manipulation check that measures the achieved dose.
- [ ] 6\. Seeds: at least 5 for any training arm, same seed list in every arm.

**Inputs (the data)**

- [ ] 7\. Clip manifest pinned by hash (build id, split, offset-audit status). The loader refuses split B and test rows without an UNBLIND file.
- [ ] 8\. Score definition, zero point, operating point and units are the frozen ones for each judge (no new variant without a prereg amendment).
- [ ] 9\. Negatives: 20 swap donors per clip plus hard shifts, identical across all judges and arms.

**Running (the code)**

- [ ] 10\. Smoke on 3 clips per language, plus canaries inside every job: an official example clip in sync, the same clip shifted +-5 frames, and a swap. The job fails if the canary scores move from their stored values by more than 1e-3, or if the shift does not lower the score.
- [ ] 11\. Output contract checked by the worker, not by eye: `set -euo pipefail`; expected row count per judge, language and version; no NaN; score distribution within the stored range for that judge; per-language swap AUC above the judge's validity floor; model blob checksums; per-task temp paths. A job that fails any check is marked failed even with rc 0.

**Before reading the result (the analysis)**

- [ ] 12\. Analysis script committed and run once on label-permuted data; the commit hash is in the result file.
- [ ] 13\. Too-good check: any effect over 2x the prereg prediction, any AUC above 0.995, or any gap that vanishes completely triggers a bug hunt (leakage, wrong split, seed reuse, double processing, offset, negative mix-up) before anyone writes it down.
- [ ] 14\. Manual look: top and bottom 20 clips by score for each group, watched with sound, before the result is written up.
- [ ] 15\. The result is entered in a claims ledger as exploratory or confirmatory, with build id, analysis hash and the sham result. Only confirmatory entries reach the paper, decks, memory or the narrative.

## What to keep, rerun or drop

Most existing results stay as discovery evidence; five need a rerun under the new rules before they can be confirmatory, and four should leave the paper. Nothing below touches running workers or queued jobs.

| Result | Verdict | Why | What to do |
| --- | --- | --- | --- |
| AV-HuBERT en vs ja swap (+2.7 / +3.3 SD) | Keep as discovery | Large, two datasets, but language and domain confounded (F16) | Describe as "training distribution"; the crossover (C2) is the language test |
| Degradation ladders (fps, crf, occlusion, forehead control) | Keep, rerun the read-out | Strong direction; discrimination test at ceiling (F13) | Rescore v\_null and dose rows with hard negatives (cheap, Synchformer cache); compute calibration excess |
| Slow-speech ladder (r050 to r132) | Rerun | Interpolation load grows with dose (F12); ja-trained judges fail the sham | Add the double sham and the natural-rate control; until then say "time-stretched speech" |
| D2 false rejects at 1% FA | Rerun | Cutoff on 1 to 3 negatives (F5); no verified truth (F1, F2) | 20 donors per clip, offset-invariant score, gold set |
| StableSyncNet ja-FT vs en-FT (T = 0.60) | Rerun | No negatives scored (F18), fixed steps (F17), training data not offset-audited | Fold into the crossover with 5 seeds and swap and hard-negative scoring |
| SyncNet en vs en+ja fine-tune, PJ en+ja | Rerun | Twice the data (F16) | Size-matched arms (already requeued) inside the crossover |
| Benchmark ranking | Keep as discovery | Judge validity per pipeline unproven (F7) | Validity gate per judge on its official example and on hard negatives; drop or fix Wav2Lip |
| Calibration and symmetry (Brier) | Keep as secondary | 33 English calibration speakers (F20), coarse matching (F26) | Calibration split of 100+ English speakers; exact matching |
| Window decomposition, "40% unexplained = familiarity" | Downgrade | Residual of noisy covariates (F9) | State as an upper bound on the non-articulation share |
| Lag-contrast meter, cohort closes the gap | Drop | Offset artefact, withdrawn | Already withdrawn |
| Motion erasure as a fix | Drop | Removes top-variance directions (F14) | Appendix only, with random and top-variance controls |
| H1 / H2 (45%) | Drop | Double-processed null (F11) | Retired |
| Synchformer "no language prior" | Drop | Depends on score choice (F6) | Re-decide with the frozen score rule |

**Order of work.** Before the viva (30 Nov), present everything as exploratory with this audit as the plan; that is a strength in front of examiners, not a weakness. For the course talk (2 Dec), run the paired plan in subsection 11. Start the 600-per-language collection now, since it is the long pole. By the 6 Dec freeze: count split B speakers, write the single confirmatory prereg (subsection 3 table, power, controls, multiplicity), run the gold-set inspection, build the 20-donor negatives and the shams, and dry-run the analysis on permuted labels. After the freeze: one run, one unblinding. Proposal: freeze the paired claims on 6 Dec as planned, and give the between-speaker FR gaps their own freeze once the 600-per-language set is collected and inspected (target early January, before the end-of-January deadline), so the paired results are not held back by downloading.

## Sources

Project sources read for this audit (indic-talk): `START_HERE.md`, `research/backlog/PLAN.md`, `PREREG_FRAMING.md`, `DESIGN.md`, `PREREG_CALPOWER.md` and `results/UPDATE_27NOV.md` on branch claude/project-thread-cuq8v7; `research/swarm/redteam_verdict.md` and `PREREG_DOSE.md` on claude/swarm-2026-11-28; decision-judge results on claude/project-thread-3gfs8p; calibration results on claude/project-thread-01cgms; `speedup/README.md` on claude/project-thread-jk5qj5. Project files: `swarm/pj_bias_taxonomy.md`, `swarm/pj_results_tv577.md`, `benchmark/RESULTS.md`, `benchmark/PLAN.md`, `d2/D2_RESULTS.md`, `d2/d2_design_dev.md`, `d1_trainlang/README.md`, `decision_models/`, `lit/NARRATIVE.md`. Standards: autoresearch-lab `CLAUDE.md` and `docs/standards.md`.

External: [Gender Shades](https://dspace.mit.edu/handle/1721.1/114068); [Koenecke et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149386); [Liu et al., model-based ASR fairness](https://arxiv.org/abs/2109.09061); [Hutiri and Ding 2022](https://arxiv.org/abs/2201.09486). Other papers in the patterns table are cited from the lab's lit cards and memory and should be checked in full text before citing.

Power numbers come from a normal-approximation calculation with the assumptions stated in subsection 4 \[estimate\].
