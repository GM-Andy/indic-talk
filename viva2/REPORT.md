# IndicSync — Viva 2 report

**Question from Viva 1.** Do SyncNet-based data filters (as used by LatentSync / PVSync) unfairly reject
*usable* Hindi talking-head clips, contributing to the scarcity of Hindi training data?

**Short answer.**
- **Hindi: no, not on quality-matched data.** Once the clips that are genuinely unusable (the visible
  person is not talking) are separated out, the deployed filter discards a *smaller* share of usable Hindi
  clips than usable English ones: 4.6% vs 10.0%.
- **Where the apparent Hindi bias comes from.** A naive audit does show one, but it is caused by
  **content composition**: Hindi creator videos contain more voice-over and makeup-tutorial segments
  (7.5% vs 4.2%), which SyncNet correctly rejects.
- **A real language-linked disparity exists, for Japanese.** About 24% of usable Japanese clips are lost
  (odds ratio 2.8 vs English after demographic and quality controls). SyncNet's short-window timing
  accuracy on Japanese is also much lower, even on verified talking clips. Korean and Chinese speakers,
  who have similar face appearance, are unaffected.

This motivates the proposed variant (Section 3): **language-dependent judge fidelity for low-articulation
languages, plus a verified multilingual benchmark for sync judges.**

All numbers below come from `results/` and were produced by `slurm/analysis.sbatch` and
`slurm/analysis_rest.sbatch` over 2,555 clips. 95% CIs use a speaker-clustered bootstrap with 2,000
replicates unless stated otherwise.

---

## 1. What we built

| Component | What it does |
|---|---|
| Data | TalkVid (CVPR'26) metadata. It has quality/motion filters but **no sync filter**, so usable clips the sync filter would reject are still present. Fixed 8 s segments re-downloaded from YouTube. |
| Main sample | 442 Hindi clips (112 speakers) and 452 English clips (413 speakers), **nearest-neighbour matched on DOVER quality, head resolution, orientation and motion**. Half of the English targets are Asian-ethnicity speakers. |
| Cross-lingual | Spanish 137, Chinese 126, Japanese 145 (78 speakers), Korean 113, Portuguese 57, Russian 42 |
| Extra batches | 491 English clips stratified by ethnicity × gender × age; 550 extra utterances of the English speakers, giving same-speaker hard negatives |
| Judge | Official `syncnet_v2` with a faithful in-memory port of the `syncnet_python` pipeline (S3FD, IoU tracking, 224 crop, XVID round-trip). Confidence matches the official code to 0.3%. |
| Deployed rules | **Verified in LatentSync's released code** (`preprocess/sync_av.py`): keep if `conf ≥ 3 and abs(offset) ≤ 6`. PVSync: `conf ≥ 4` and offset within 3 frames of the dataset mode. |
| Negatives (no labels needed) | Video paired with audio from another speaker (gender-matched), or from another utterance of the same speaker (hard), flagged as same video or different video |
| Verification | **Blinded** "is the visible person talking?" labels (T = talking, N = not talking, U = uncertain) from 8 frames per clip. Every rejected clip plus a random sample of accepted clips in 6 languages: **341 clips**. Anonymous IDs; language, score and decision hidden. |
| Statistics | Speaker-clustered bootstrap; mixed-effects and GEE models with quality covariates (DOVER, head resolution, orientation, motion, face size, speech fraction, loudness) |

**Pipeline artefact found and corrected.** Segment download plus the 25 fps re-encode adds a constant,
frame-rate-dependent A/V shift. For example, clips from 23.976 fps sources show a median shift of −6
frames, which is not present in the uploads. English has five times more 23.976 fps sources, so the raw
`abs(offset) ≤ 6` rule inflated English rejection (15.0% → 11.5%). Offsets are therefore measured
relative to the median offset of each source frame rate. The confidence score (LSE-C) is unaffected
because it is invariant to offset; the confidence-only rule gives the same conclusions.

## 2. Results

### R1. A naive audit suggests that SyncNet is worse on Hindi
Treating every natural clip as an in-sync positive:

| | Hindi | English | Δ hi − en (95% CI) |
|---|---|---|---|
| mean LSE-C | 6.03 | 6.25 | −0.22 (−0.60, +0.16) |
| rejected by LatentSync rule | 9.3% | 11.5% | −2.2 pts (−7.7, +3.4) |
| rejected by PVSync rule | — | — | −4.7 pts (−12.2, +2.8) |
| AUC, natural vs cross-speaker swap | 0.962 | 0.984 | −0.022 (−0.052, +0.003) |
| AUC, natural vs same-speaker swap | 0.967 | 0.992 | **−0.032 (−0.070, −0.007)** |

Filtering itself is not disproportionate. However, SyncNet looks *less able to tell* matched from
mismatched Hindi audio, which would be a judge-fidelity problem.

### R2. The Hindi gap is a content artefact
The lowest-confidence clips in both languages are **makeup or skincare tutorials with voice-over**, eating,
or a hand or microphone over the mouth (`scripts/10_contact_sheet.py`). The visible person is not
speaking, so these clips are unusable for lip-sync training and SyncNet is right to reject them.

| blinded annotation | Hindi | English |
|---|---|---|
| estimated non-talking prevalence | **7.5%** | 4.2% |
| rejected clips that were actually talking (usable) | **46%** (17/37 labelled T/N) | 83% (40/48) |
| **verified FRR** = P(rejected \| talking) | **4.6%** (3.0–6.1) | **10.0%** (8.7–11.2) |

After removing the 30 Hindi and 15 English clips labelled N or U, every Hindi deficit disappears:

| cleaned positives | Hindi | English | Δ (95% CI) |
|---|---|---|---|
| AUC cross-speaker swap | 0.9994 | 0.9965 | +0.003 (−0.000, +0.008) |
| AUC same-speaker swap | 0.9992 | 0.9941 | +0.005 (−0.000, +0.014) |
| mean LSE-C | — | — | −0.04 (−0.40, +0.28) |
| offset accuracy, 5-frame window (Wav2Lip expert) | 0.673 | 0.669 | +0.004 (−0.026, +0.030) |
| offset accuracy, 16-frame window (LatentSync loss) | 0.901 | 0.844 | +0.057 (+0.021, +0.086) |

**Conclusion for H3/H5.** The hypothesis "the SyncNet filter unfairly removes usable Hindi clips" is
**not supported**: the direction is reversed, and the language effect is explained by content. In a GEE
with demographic and quality controls (English + Hindi), the Hindi odds ratio for rejection is 0.71
(p = 0.26). Methodologically, *an audit that does not verify its positives would have reported a spurious
language bias*, including a "significant" same-speaker AUC gap.

### R3. A real language disparity: Japanese
**Verified FRR** (share of usable talking clips discarded by the LatentSync rule):

| Hindi | Korean | Chinese | English | Spanish | **Japanese** |
|---|---|---|---|---|---|
| 4.6% | 7.0% | 8.7% | 10.0% | 13.2% | **24.0%** (20.5–27.3) |

Cross-language GEE (~1,510 main-language clips, speaker clusters, reference = English), odds ratio for
rejection:

| model | Japanese | Hindi | Korean | Chinese | Spanish |
|---|---|---|---|---|---|
| language + gender + age | **3.22** (1.87–5.56), p < 0.001 | 0.68 (0.36–1.28) | 0.86 | 0.72 | 1.22 |
| + quality covariates | **2.83** (1.55–5.19), p < 0.001 | 0.91 (0.48–1.70) | 0.85 | 0.80 | 1.41 |
| verified clips only, + gender + age | **2.74** (1.40–5.37), p = 0.003 | 0.41 (0.14–1.21) | 0.69 | † | 1.67 |

† The Chinese estimate is degenerate (quasi-separation) in the verified subset; quality-adjusted models on
the verified subset did not converge.

The judge itself is also less sharp on Japanese, **even on verified talking clips**:

| offset accuracy (verified clips) | 1 frame | 5 frames | 16 frames | 25 frames |
|---|---|---|---|---|
| English | 0.510 | 0.669 | 0.844 | 0.880 |
| Hindi | 0.502 | 0.673 | 0.901 | 0.950 |
| Korean | 0.454 | 0.634 | 0.883 | 0.948 |
| Chinese | 0.463 | 0.625 | 0.860 | 0.917 |
| **Japanese** | **0.349** | **0.471** | **0.724** | **0.815** |

Korean and Chinese speakers (similar face appearance) are unaffected, so ethnicity and face appearance do
not explain the Japanese effect. **What we could not yet show:** our pixel-level mouth-motion proxy
(frame-difference energy in the mouth box) does not mediate it. Adding it leaves the Japanese odds ratio
unchanged (2.79), and Korean has even lower mouth-motion energy (4.32 vs 4.90 Japanese vs 5.46 English).
"Smaller visible articulation" is a hypothesis consistent with our blind-annotation notes, which flagged
"small lip movement" repeatedly for Japanese clips. Testing it needs landmark-based lip-aperture and
rounding measures, not frame differences.

### R4. The deployed threshold is over-conservative
On swapped-audio negatives, `conf ≥ 3` accepts essentially none (FAR ≈ 0), yet it discards 10% of usable
English clips. On the annotated sample:
- τ = 2 still removes 93% of non-talking clips while recovering 85% of the falsely rejected talking clips.
- τ = 1.5 removes 82% and recovers 96%.

Raw LSE-C is already a strong talking-vs-non-talking separator (AUC 0.95). A small learned scorer on the
offset-curve shape (5-fold speaker CV) reaches a similar AUC (0.95), and normalised re-scorings are worse.
The fix is the operating point, not the score.

### R5. Demographics (English, with the stratified batch)
GEE with quality controls: **men are rejected more** (odds ratio 1.76, p = 0.005; e.g. African-English men
25% vs women 8%), and the 31–45 age group slightly more (odds ratio 1.64, p = 0.04). Ethnicity is not
significant (African 1.40, Asian 1.39, both p > 0.15). Within Hindi the pattern reverses (women 13% vs men
3%), which is again content: the makeup-tutorial creators are almost all women. Facial hair is a plausible
mechanism for the male effect but is untested.

### R6. Repairs on SyncNet's internals (heads only, frozen trunks)
Tested on speaker-disjoint splits with 3 seeds and the decision-aligned offset-InfoNCE loss (31 temporal
negatives plus in-batch speaker-paired content negatives): AdaBN on the head BatchNorms (Hindi or Japanese
data), zero-initialised residual adapters (264k parameters; trained on Hindi, English, Japanese or all),
LoRA (41k) and full head fine-tuning (1.58M), evaluated at equal English retention.
Held-out speakers, mean of 3 seeds:

| judge variant | trainable params | Japanese rejected at equal English retention | Japanese 5-frame accuracy | Hindi swap AUC | English swap AUC |
|---|---|---|---|---|---|
| original SyncNet | 0 | 27.2% | 0.453 | 0.953 | 0.986 |
| AdaBN on Japanese | 0 | 27.2% | 0.466 | 0.953 | 0.986 |
| adapter, Japanese | 264k | 24.9% | 0.384 | 0.951 | 0.983 |
| adapter, all languages | 264k | 25.3% | 0.440 | 0.952 | 0.986 |
| LoRA, Japanese | 41k | **18.8%** | 0.356 | 0.951 | 0.971 |
| head fine-tune, Japanese | 1.58M | **19.4%** | 0.399 | 0.952 | 0.977 |

Head-level training on Japanese lowers Japanese rejection by about 8 points at the same English
retention. It does this by **inflating confidence, not by separating better**: swap AUC does not improve,
short-window offset accuracy *drops* (0.45 → 0.36–0.40), and English separability degrades slightly. So
the heads are not where the judge loses Japanese sync evidence; the repair has to go inside the trunks or
use a stronger frozen encoder. (These rates are on held-out natural clips, so they include the few
non-talking clips; relative comparisons are what matter.)

## 3. Proposed variant for the paper

**"Verified auditing of sync judges across languages: content, articulation and judge fidelity."**

1. **Benchmark (deliverable 1).** A verified multilingual sync-judge benchmark: content-verified positives
   (with audio, two annotators), controlled negatives (shifts, cross- and same-speaker swaps, same-session
   swaps), and per-language decision metrics (verified FRR at fixed FAR, swap AUC, short-context offset
   accuracy). Judges to evaluate: SyncNet, StableSyncNet (LatentSync's loss judge), VocaLiST, PVSync (when
   released), and AV-HuBERT-based scorers.
2. **Hypothesis H1′.** Japanese, and plausibly other languages with little lip rounding or jaw excursion,
   receive systematically weaker sync evidence. This shows up both as more false rejections in data
   filtering and as noisier short-window supervision during generator training (5-frame accuracy 0.47 vs
   0.67). Test it with landmark-based articulation measures, then extend the language set (Turkish,
   Vietnamese, Indic languages beyond Hindi).
3. **Repair (DL).** Since head-only changes do not move separability (R6) and only buy lower rejection by inflating confidence, adapt inside the trunks: LoRA or
   adapters in the 3D-conv lip stream and the audio stream, or frozen self-supervised encoders with small
   heads (PVSync stage-3 style). Train with articulation-balanced hard negatives and target equal verified
   FRR and equal short-context accuracy across languages at fixed FAR. Test downstream by training
   LatentSync or Wav2Lip with the original vs repaired judge as the filter and loss, then measuring Japanese
   and Hindi lip-sync quality with independent metrics and human ratings.
4. **For Hindi specifically.** The scarcity of usable Hindi data is an *upstream* problem: availability
   (TalkVid has 9.5 h of Hindi vs 869 h of English; VividHead 5.3 h) and a content mix with more voice-over.
   The actionable recommendation is content-aware mining (a talking-face check before the sync check) and
   a lower threshold (τ ≈ 2), not a Hindi-specific sync correction.

## 4. Limitations (say these out loud)
* **The T/N/U labels were produced by the AI assistant** from 8 still frames per clip, blinded, as a single
  annotator and without audio. The team must re-annotate a subset with audio (`team/annotation/`) and
  report Cohen's κ before any of this goes into a paper.
* TalkVid is itself quality-filtered (DOVER, motion, head detail), so this audits the sync filter
  *conditional* on passing those filters.
* 8 s segments only. Clip duration affects LSE-C and was held fixed by design.
* Offsets carry a download artefact; it was corrected per source frame rate, and the confidence-only rule
  (artefact-free) gives the same conclusions.
* Verified-FRR CIs resample the annotated samples but treat the rejected count as fixed (not
  speaker-clustered).
* StableSyncNet was not audited: it needs LatentSync's InsightFace alignment and a GPU.
* Some languages have few speakers (Korean 44, Portuguese 19, Russian 15).

## 5. Reproducibility
See `README.md`. Per-clip table: `results/team_per_clip.csv`. Raw video, crops and embeddings are on the
HPC at `/scratch/anahad.singh.ug24/indicsync`.
