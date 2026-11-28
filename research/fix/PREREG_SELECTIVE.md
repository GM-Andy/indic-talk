# Prereg (dev, APPROVED 28 Nov 2026): three-way selective judge + evidence-dose fine-tune

Status: frozen. Written 28 Nov 2026 before any number of either method was computed; approved by the owner
28 Nov 2026, 14:45 UTC. Every change from here goes to `research/LEDGER.md` table C. Dev data only. VoxBlink2 split B and
VividHead are not read (loader refuses them without an UNBLIND file, per the audit). Results here are
discovery; claims need PREREG_CONFIRMATORY.md.

## 0. The problem from first principles

A filter must answer one question: does this audio belong to this video? A judge answers it by measuring
agreement between lip motion and sound. Agreement can be low for two different reasons:

1. **Mismatch.** The audio is someone else's, or is shifted. There is evidence, and it disagrees.
2. **Missing evidence.** The audio is right, but there is little to agree on: slow or small lip motion, low fps,
   compression, occlusion, or speech the judge was not trained on (unfamiliar phonetics give weak features).

A two-way judge maps both to "reject". That is the harm in deliverable 3. Two remedies follow, one per cause:

- **Add evidence to the encoder** (Part B): train it on the languages and degradations where it is blind, so
  case 2 shrinks.
- **Stop calling case 2 a reject** (Part A): give the judge a third answer, "not enough evidence", with a false
  accept guarantee, so what remains of case 2 is held back, not discarded.

Why EASJ failed (0 to 2% abstain): it estimated evidence from video alone, so an unfamiliar-language clip with
normal lip motion looked "high evidence" and was rejected. Why abstention cannot come from cross-window lag
consistency alone (the review's suggestion, kept here as an ablation): a swapped clip also has inconsistent
per-window lags, so consistency cannot tell case 1 from case 2. The fix in this design: put the consistency
features in the **score** (they sharpen mismatch detection), and build the **evidence** measure only from
features that do not depend on whether audio and video match (visual motion, audio speech content, and how
typical each stream is for the judge). Then calibrate the decision separately inside each evidence level.

## Part A. Selective judge (XWC-M: cross-window consistency score, Mondrian conformal decision)

### A1. Features (per clip; SyncNet v2 primary backbone, 5-frame windows, stride 1)
For window w and lag t in [-15, 15] frames: distance d(w, t).
- Offset search: t* = argmin over |t| <= 3 of mean_w d(w, t) (the audit's offset-invariant rule).
- s = median_t mean_w d(w, t) - mean_w d(w, t*) (LSE-C at the searched lag).
- Per-window lag distribution p_w(t) = softmax(-d(w, t) / T0); T0 fit on English train.
- Lag agreement A = mean_w sum_{|t - t*| <= 1} p_w(t); lag entropy H = entropy of mean_w p_w.
- Informative windows n_inf / N: share of windows whose own margin exceeds the 90th percentile of the same
  quantity on English swap negatives.
- Correspondence-free evidence (computed on each stream alone, so a swap and its true pair share the visual part):
  V = lip-motion energy (temporal variance of the visual embedding; lipspeed.csv as check),
  S = audio speech evidence (voiced share x onset strength),
  F = audio typicality = Mahalanobis distance of the clip's audio embeddings to English training embeddings,
  Fv = the same for visual embeddings.

### A2. Score and decision
- Score g = logistic regression on (s, A, H, n_inf/N), fit on English **train** speakers (positives vs swap and
  hard-shift negatives). Frozen before calibration.
- Evidence index e = predicted probability that the two-way decision is correct, from a logistic "competence"
  model on (V, S) fit on English train with dose augmentation (fps 10/12, crf 30/36, slow 0.8x/0.7x). Bins:
  tertiles of e on English calibration x {F and Fv both below the English 95th percentile, otherwise}. 6 bins.
- Class-conditional split conformal inside each bin, English calibration speakers only:
  include "in" if g >= q_in,b, the floor((n_pos,b + 1) x beta)-th smallest positive score in bin b;
  include "out" if g <= q_out,b, the ceil((n_neg,b + 1) x (1 - alpha))-th smallest negative score in bin b.
  alpha = 0.01, beta = 0.05.
- Output: set {in} = accept; {out} = reject; {in, out} or {} = abstain ("not enough evidence").
- Guarantee on exchangeable English data, per bin: false accept <= 1%, hard false reject <= 5%. Nothing is
  guaranteed for Japanese or Korean; that is what the test measures. A bin with too few calibration positives
  (< 19) or negatives (< 99) abstains on everything (stated now, not tuned).
- Known ideas used: class-conditional (Mondrian) split conformal prediction (Vovk et al. 2005; Sadinle et al.
  2019; Angelopoulos and Bates 2021), selective classification. Any novelty claim waits for `lit/novelty.md`.

### A3. Data and negatives (dev)
TalkVid 604 (calib == 1 fits, calib == 0 reports), MultiTalk v2 dev, VoxBlink2 split A dev; offset-verified
design_versions_v2 clips only. Negatives: 20 swap donors per clip (same language, other speaker) plus hard shifts
of +-8 and +-12 frames. Speaker is the unit; speaker-clustered bootstrap, B = 2000.

### A4. Comparators (same backbone, same English calibration)
(i) two-way offset-searched score at 1% English FAR; (ii) cohort-Z (EASJ Z); (iii) EASJ abstention;
ablations: (iv) bins on V only (EASJ-like), (v) bins on lag entropy H (review spec), (vi) g without A and H.

### A5. Hypotheses and kill rules (dev)
- SJ-H1 routing (primary): of Japanese in-sync clips that comparator (i) rejects, >= 50% are abstained, not
  rejected, by XWC-M. Kill if < 30%.
- SJ-H2 harm: hard false-reject gap ja - en at most half that of comparator (i).
- SJ-H3 safety: false accept on ja and ko swap negatives <= 2%; English abstain <= 15%. Kill if either fails
  (this is the PonderNet failure mode).
- SJ-H4 dose: on fps 8, crf 40, occlusion 75 and slow 0.5x, abstain rises with dose and hard false rejects rise
  by at most one third of comparator (i)'s rise; forehead occlusion changes abstain by <= 2 points.
- SJ-H5 more frames (secondary): abstained clips re-scored on a window twice as long resolve to accept for
  >= 50% of in-sync clips, with false accept on equally extended negatives <= 1%.
- If SJ-H1 or SJ-H3 fails, the selective judge is a negative result in the appendix next to EASJ.

## Part B. Evidence-dose-augmented multilingual fine-tune (EDA-FT)

### B1. Design: 2 x 2 factorial + stock, size matched
Training language {en, en+ja} x augmentation {none, dose}. Same clip count per arm (1,226 MultiTalk train tracks,
as course_ft_mt), 3,000 steps, same optimiser and lr as course/train_fix.py, run with speedup/train_fix_fast.py,
seeds 0, 1, 2 in every arm. 12 runs. The plain arms are rerun with train_fix_fast so all arms share code.
Backbone SyncNet v2 (primary). StableSyncNet repeat only if B passes on SyncNet.

### B2. Augmentation (training only), probability 0.5 per sample, one of:
fps 10 or 12 (frame repeat at 25 fps timing); crf 30 or 36 (precomputed on CPU); mouth-crop blur sigma 1 or 2;
slow 0.8x or 0.7x on both streams (RIFE + atempo, precomputed), with a processing-matched 1.0x twin so that
"processed" is not a cue. Negatives (shifts, swaps) get the same augmentation distribution.
Held out from training, used only at test: fps 8, crf 40, slow 0.62x and 0.5x, mouth occlusion (never trained),
forehead occlusion control.

### B3. Metrics
Per checkpoint, threshold set at 1% FAR on clean English calibration clips, then applied unchanged to degraded
variants (that is how a filter is used). Hard FRR per language, ja - en gap, swap AUC per language, false accept
on degraded negatives, Nuisance Symmetry Score.

### B4. Hypotheses and kill rules (dev; seeds averaged, paired speaker bootstrap)
- EDA-H1 (primary): (en+ja, dose) vs (en+ja, none): mean ja FRR over the held-out doses drops by >= 5 points,
  CI excluding 0.
- EDA-H2 non-inferiority on clean clips: pooled FRR worse by <= 1 point, swap AUC within 0.005.
- EDA-H3 (secondary): augmentation helps ja more than en (difference in differences > 0).
- EDA-H4 safety: false accept on degraded negatives at the clean threshold <= 2%.
- Kill: EDA-H1 or EDA-H4 fails. Then the fix is plain multilingual fine-tune + Part A.

## Part C. How the pieces combine, and the PJ gate
Final dev table: stock, plain multilingual FT, EDA-FT, each as two-way and as XWC-M; plus offset-searched PJ and
the bk-obj offset-contrastive StableSyncNet. PJ moves to the appendix unless offset-searched PJ beats the
size-matched multilingual SyncNet on both pooled FRR at 1% FAR and ja gap on VB2 dev (NARRATIVE s4.5).
Whatever wins on dev goes into PREREG_CONFIRMATORY.md, scored once on split B after the owner's go.

## Budget and order
1. Part A on existing per-window SyncNet embeddings (TalkVid 604 already on Kaggle) and VB2 dev: CPU, cloud or
   Kaggle, about 3 h [estimate]. No GPU.
2. Part B precompute (crf, slow variants of 1,226 x 2 tracks): CPU workers, about 6 h [estimate].
3. Part B training: 12 x 8 GB, packed on one H200 worker, about 3 h wall [estimate]; or 2 x 48 GB slices.
4. Scoring 12 checkpoints on clean + 6 dose variants: about 5 min each per variant set [estimate].
Smoke first: one seed of (en+ja, dose) for 300 steps, and Part A on 100 clips, before anything else.
