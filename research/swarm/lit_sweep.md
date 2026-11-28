# Swarm worker: literature and novelty sweep, 2025 to 2026 (27 Nov 2026)

Scope: what was published in 2025 and 2026 near audio-visual sync judging, so that the swarm's
judge ideas are actually new. Papers marked (abstract) were read only at abstract level;
(partial) means the first ~40% verbatim plus a summary of the rest. Costs are [estimate].

## 1. What exists now (closest prior work)

| Paper | What it is | Bias by language or articulation? | Read |
|---|---|---|---|
| PVSync, arXiv 2610.09223 (Oct 2026, USC / Cantina) | Window judge: AV-HuBERT video tower + wav2vec2 audio, InfoNCE + viseme-span contrastive loss. Spearman with humans 0.83 vs LSE-C 0.34; offset within 1 frame 92.7% vs SyncNet 80.0%. Code "upon acceptance". | No. Languages not stated; no calibration; trained on SyncNet-filtered data (so it inherits the filter). | partial |
| Align Then Reason, arXiv 2610.00825 (Oct 2026) | Monotonic alignment of lip frames to phone units of a candidate line, then an LLM reasons over it. Seven-language dubbing benchmark, three unseen MuAViC languages. | Not in the abstract. Needs the transcript; it judges "is this the right line", not sync confidence. | abstract |
| SyncLipMAE, arXiv 2510.10069 | Masked AV pretraining (Sapiens 0.3B), lag = argmax cosine. Beats StableSyncNet at K=1 on Hallo3/VFHQ. 128 GPUs x 15 days. | No. | partial |
| THEval, arXiv 2511.04520 (CVPR-F 2026) | Talking-head eval suite. LSE-C/D correlate poorly with humans (rho -0.16 / -0.27, summary). Own L_sync = mean abs diff of normalised mouth openness and RMS volume. | Instability vs crop, pose, brightness only; no language. | partial |
| MJEPA, arXiv 2606.25225 (FAIR) | Shared ViT, intra-modal JEPA + pooled cross-modal predictors. AudioSet / VideoMix2M. | No sync task; cross-modal objective is global, no token correspondence. | partial |
| Vocal-tract JEPA, arXiv 2607.11772 | JEPA latent agreement used as a reward for articulatory synthesis, 24 English words. | Not a sync score. | partial |
| BioLip, arXiv 2604.16808 | 108k-parameter MLP on lip-landmark jerk statistics for deepfake detection, language-agnostic by design (no audio). | Argues audio features are language-dependent; no SyncNet analysis. | full |
| VABench, arXiv 2512.09299 | AV generation benchmark; LatentSync-style sync confidence + Synchformer desync. | No per-language breakdown. | partial |
| L2 AV sync, arXiv 2609.06788 | Cross-attention lag map for pronunciation assessment; Lag Stability Index lower for non-native speakers (summary only). | Closest hint of a speaker-group effect; small n, not a judge audit. | partial |
| MTD-VocaLiST (2210.15563), Voas et al. StreamSync (WACV 2025) | Distilled sync transformer; streaming sync. | No. | known |
| Jones et al., ICLR 2021, "Selective classification can magnify disparities across groups" | A single confidence threshold can raise error for some groups as coverage drops. | General ML result. Our filter finding is an instance of it; we must cite it. | known |
| Quality measure functions (Mandasari et al. 2013), IDLAB VoxSRC-20 quality-aware calibration, AMECxSV arXiv 2607.16532 | Speaker verification calibrates scores with duration / quality / language metadata. AMECxSV needs language labels at test time. | Textbook analogue of "evidence-aware calibration". Any calibration fix we propose is this idea applied; say so. | known / abstract |

## 2. Novelty audit: what is still open
- No 2025 to 2026 paper reports a lip-sync judge's error rate by language or by articulation
  amount, or the language yield of the LSE-C >= 3 filter. PVSync and SyncLipMAE train on
  SyncNet-filtered data and so inherit the bias we document. This is the audit gap, and it is real.
- The general mechanism (one threshold on a confidence that grows with the amount of evidence
  punishes low-evidence groups) is known in ML (Jones 2021) and in speaker verification
  (duration-aware calibration). Our claim must be: shown for AV sync, with causal edits
  (speed, warp), a training-language swap (AV-HuBERT en vs ja), and the downstream harm.
  We should not claim the mechanism as new.
- No judge separates "out of sync" from "not enough visible evidence to tell". Every judge returns
  one scalar. This is the method gap the swarm can own.
- No judge measures sync as how much of the lip motion the audio explains, normalised by how much
  lip motion there is. Existing scores (LSE-C, cosine, offset softmax) are absolute margins.

## 3. Ranked method ideas (testable, with nearest prior work)

Ranking is expected information per GPU-hour, weighted by novelty. All train on English only
where training is involved, so a gain on Japanese cannot come from language exposure.

### 1. Predictive-information judge ("how much of the lip motion does the audio explain")
- Idea: a JEPA-style predictor on frozen features predicts the next mouth latent from (a) past
  mouth latents only and (b) past mouth latents plus audio. Score = (err_a - err_b) / err_a,
  the fraction of the lips' unpredictable motion that the audio explains (a normalised
  transfer-entropy / Granger estimate). Offset = argmax over audio shifts. A slow, small-mouth
  speaker has little innovation, but the fraction is scale-free, so the score should not fall
  with articulation amount.
- Nearest: MJEPA (global, no temporal correspondence), V-JEPA 2, SyncLipMAE, Granger causality
  and transfer entropy (textbook; name them). New: sync as normalised conditional predictive
  information, judged against the self-predictability baseline of the same clip.
- Falsifier: on the speed and warp edits, its slope vs log lip speed must be under half of
  SyncNet's at equal swap AUC (>= 0.95). If not, the normalisation does not remove evidence scale.
- Cost: predictor (2-layer transformer, ~5M params) on frozen AV-HuBERT-en or SyncNet features
  of English TalkVid/VoxCeleb clips; 3 seeds x ~2 h on s24 = ~6 GPU-h. Feature extraction may
  reuse the internals sibling's caches.
- Owner: JEPA sibling.

### 2. Two-output evidence-accounting judge with abstention (SPRT over per-window LLRs)
- Idea: calibrate each window to a log-likelihood ratio (same clip vs swapped), accumulate with
  Wald's SPRT, and return accept / reject / "insufficient evidence". The filter drops only
  rejects; abstains are kept or re-scored on more frames. Report evidence rate (nats/s) per
  language: the measurable "articulation evidence" quantity the framing needs.
- Nearest: course/decide.py (already written), PonderNet, conformal abstention (arXiv 2502.06884),
  StreamSync. New for AV sync: separating "wrong" from "uninformative", and false rejects at a
  fixed 1% false accept that do not grow with low evidence (they become abstains instead).
- Falsifier: at 1% swap false accept, Japanese hard-reject rate must be within 5 points of
  English while the abstain rate absorbs the difference; if Japanese hard rejects stay high,
  the residual is training-language miscalibration, not evidence (also a finding).
- Cost: CPU plus <1 GPU-h on cached SyncNet embeddings.
- Owner: decision sibling.

### 3. Exact per-clip permutation p-value (conformal null from the clip itself)
- Idea: score the true alignment against K circular audio shifts beyond +-1 s and K swapped
  speakers; report the rank p-value. False accept is controlled at alpha by construction for
  every clip and language, with no training. Power still falls with evidence, which feeds idea 2.
- Nearest: cohort Z-norm / AS-norm (our G1), split conformal prediction. New: exact, judge-agnostic
  per-clip false-accept control for AV sync; turns any judge into a calibrated test.
- Falsifier: empirical false accept on swaps within alpha +- 1 point in every language.
- Cost: CPU on existing distance curves (needs K extra swaps per clip: ~0.5 GPU-h per judge).
- Owner: decision sibling (shared code with idea 2).

### 4. Articulatory-feature bottleneck judge (language-universal by construction)
- Idea: map audio to universal articulatory features (bilabial closure, rounding, jaw aperture)
  with a multilingual phone recogniser (XLS-R phoneme / Allosaurus), map video to the same
  features from lip landmarks, and score alignment in that low-dimensional space. Nothing
  language-specific is learned, so the training-language effect should vanish.
- Nearest: PVSync viseme loss (English, learned), Align Then Reason (needs transcript),
  THEval L_sync (openness vs volume), DESIGN.md section A native-offset reference.
- Falsifier: AV-HuBERT-style language swap test: en minus ja gap within +-0.2 SD, swap AUC >= 0.9.
  Expect lower AUC than learned judges; the trade-off curve is the result.
- Cost: mostly CPU; small regressor ~1 GPU-h. Doubles as the judge-free reference.

### 5. Distilled tiny judge for filtering at scale (compute angle)
- Idea: distil the calibrated output of idea 1 or 2 (not raw LSE-C) into a landmark + log-mel
  1D-conv student (~0.5M params, BioLip-sized), so filtering millions of clips costs ~100x less
  than SyncNet face crops [estimate].
- Nearest: MTD-VocaLiST, BioLip. New only in combination (calibrated, bias-audited, tiny).
- Falsifier: student keeps teacher swap AUC within 0.02 and the language gap within 0.1 SD.
- Cost: ~3 GPU-h on s24 after teacher scores exist.

### 6. Evidence-aware calibration (QMF) and erasure: baselines, not contributions
- Logistic calibration of any judge score with evidence covariates (speech rate, lip-motion energy,
  frame count), no language label; and LEACE / motion-direction erasure (already 32% gap cut).
  Textbook (Mandasari 2013, AMECxSV, Belrose 2023). Every new judge must beat these.
- Cost: CPU.

### 7. Language-balanced fine-tune (control for idea 1 and 4)
- Needed to separate "new architecture fixes it" from "more Japanese data fixes it". The
  AV-HuBERT ja checkpoint already gives this control for free on the AV-HuBERT family.

## 4. What I would not do
- Mamba / SSM or token pruning as the novelty: no evidence that compute is the bottleneck for
  bias, and efficiency papers in this space (DAVSS, AVS-Mamba) are segmentation, not sync.
  Use only inside idea 5 if latency matters.
- Test-time adaptation per clip: adapts to the very clip being judged, so it can learn to accept
  swapped audio. High risk, low information.
- An LLM judge (Align Then Reason style): needs transcripts, heavy compute, and the course and
  paper need a measurable fix, not a new benchmark.


## 6. A bolder, more general claim (proposal, 27 Nov after owner guidance)

Claim: **lip-sync judges measure how much visible, familiar evidence a clip carries, not
whether it is in sync.** Confidence behaves like sync x evidence rate x familiarity, and a
fixed threshold turns the last two into false rejects. Language and lip speed are two of
several forms. Each form below has a dose we can set on the same clip, so the cause is
an intervention, not a correlation.

| Form | Dose on the same clip (true sync unchanged) | Evidence so far | Prediction |
|---|---|---|---|
| Training familiarity | none (judge swap) | AV-HuBERT en vs ja flips the gap +1.87 to -0.68 SD, same swap AUC | gap follows the judge's training language |
| Articulation rate | speed 0.76x / 1.32x | +1.23 SD per log lip speed was measured against r1null; red team (redteam_verdict.md) reports r1null itself costs SyncNet -0.51 SD and 1.32x vs clean r100 changes SyncNet by 0.00 | **in doubt**; matched speed ladder queued by the verdict worker |
| Articulation size | mouth warp | +0.18 SD per log lip speed, small | done, weak |
| Image evidence | downscale, blur, bitrate, frame rate 12.5, face size | THEval: SyncNet unstable vs crop, brightness, quality (no dose curve) | confidence falls with dose while offset accuracy at a fixed cutoff stays; same slope in every language |
| Occlusion | lower-face patch, beard-like mask on part of the lips | none | same as above |
| Demographic (observational) | gender, age, facial hair from metadata | gender and F0 do not explain the SyncNet gap on TalkVid | covariates in the pooled mixed model only, no causal claim |
| Gaming (flip side) | warp k > 1 on real clips; generated clips | THEval and Yaman 2024: generated video outscores ground truth on LSE-C | over-articulated or generated video gets higher confidence than real in-sync video |


Guards from the red team (all required, else "of course blur lowers confidence" kills it):
1. Less evidence lowering confidence is correct Bayesian behaviour. Bias = confidence falls
   more than discrimination does. Every dose row reports swap AUC and offset accuracy at that
   dose next to the confidence change. Confidence down with AUC flat = miscalibration (bias);
   both down together = honest uncertainty.
2. Every ladder has a processing-matched null (same decode, resample and re-encode chain).
3. Report per judge. Familiarity is causal for SyncNet and AV-HuBERT, absent in Synchformer and
   Wav2Lip; "judges" means "these judges", and Synchformer is the counterexample that says
   what protects.
Gaming (k > 1 warp, generated beats real) is the strongest form, an exploit not only a
calibration gap: one table.

## 6b. Which known idea each fix applies (name it in the paper)
| Fix | Known idea | Prior work |
|---|---|---|
| Per-clip cohort / swap normalisation (G1) | Z-norm, AS-norm | Auckenthaler 2000; Matejka 2017 |
| Language-aware score shift | cross-lingual score-shift compensation | Thienpondt et al., arXiv 2110.09150; AMECxSV 2607.16532 (needs language labels) |
| Evidence-covariate calibration | quality measure functions, duration-aware calibration | Mandasari et al. 2013; IDLAB VoxSRC-20 (2010.11255) |
| Group-free calibration by clustering embeddings | FairCal (cluster-wise calibration without group labels) | Salvador et al., ICLR 2022 (2106.03761); score norm for demographic fairness 2407.14087; regularised score calibration (Kotwal, WACVW 2024) |
| Fixed threshold harms low-confidence groups | selective classification disparity | Jones et al., ICLR 2021 |
| Familiarity drives similarity in contrastive models | pretraining frequency governs zero-shot performance | Udandarao et al., NeurIPS 2024 (2404.04125) |
| Subspace erasure | LEACE / INLP | Belrose 2023; Ravfogel 2020 |
| SPRT three-way decision | sequential testing; selective prediction | Wald 1945; Geifman and El-Yaniv 2017 |
| Predictive-information judge | Granger causality / transfer entropy with a JEPA predictor | Granger 1969; Schreiber 2000; V-JEPA |
FairCal is the closest analogue of a label-free fix: it calibrates per embedding cluster so no
language label is needed. Our G1 must beat a FairCal-style baseline, not only per-language thresholds.

Why this is not a strawman: every row uses the judge's own rule (English 10th-percentile
cutoff, fixed 1% swap false accept) on clips whose sync is fixed by construction, with
speaker-clustered CIs. The fix is then judged on one number per row: the false-reject
slope against dose at fixed false accept. A judge that measures sync should have a flat
slope once there is enough evidence, and should say "insufficient evidence" below that.
Ideas 1 to 3 in section 3 are built to meet that test; baselines (QMF calibration,
erasure, per-language thresholds) usually flatten one row only.

Cheapest new runs: image-evidence and occlusion ladders on the 5.0 s design clips
(4 doses x 2 edit families x 3 core judges, ~1 to 2 GPU-h per judge on s24 [estimate]).
To read: arXiv 2606.07259 (generalisability of AV speech recognisers, may report
demographic gaps).

## 7. Sources
arXiv 2610.09223, 2610.00825 (via opentrain.ai abstract page), 2510.10069, 2511.04520,
2606.25225, 2607.11772, 2604.16808, 2512.09299, 2609.06788, 2607.16532, 2502.06884,
2210.15563, 2010.14134; WACV 2025 Voas et al. supplement.
