# Gap analysis: the fix half (26 Nov 2026)

Premise from the audit (577-clip HPC run, unverified on this account): SyncNet LSE-C is low on in-sync
Japanese clips while offset recovery is unchanged; confidence rises with lip-motion rate in every
language; the gap shrinks from SyncNet (0.2 s window) to Synchformer (an offset classifier with longer context).

Mechanism we are testing. LSE-C is `median(d) - min(d)` of the mean embedding distance curve over
31 offsets. It is an absolute margin, so it scales with how much the video embedding changes over
time. Low-salience lips give a flat curve with the dip in the right place: right offset, low
confidence. If this is the mechanism, any confidence that is relative to the clip's own null
should not depend on salience.

## Candidates

### G1. Video-conditional score normalisation (cohort Z-norm) of LSE-C
- **Gap**: no sync judge calibrates confidence against the same video's response to mismatched audio.
- **Evidence open**: 50 queries in `research/lit/queries.log`; DH-FaceVid-1K retrains SyncNet, does not normalise; no card uses a per-video null.
- **Textbook check**: this is Z-norm / AS-norm from speaker verification (Auckenthaler 2000; Matejka 2017) applied to AV sync. We must call it that. The novelty is the diagnosis plus showing it removes the language gap without losing swap AUC.
- **Outcomes**: 55% it removes most of the motion slope and the Japanese excess rejection with swap AUC within 0.01; 30% it removes the slope but costs AUC (salience is partly real evidence); 15% no change (mechanism wrong). All three are reportable; the third kills the margin story.
- **Smallest decisive experiment**: frozen SyncNet embeddings on 653 TalkVid clips, CPU scoring. Under 1 T4-hour.
- **Value per cost**: highest. Training-free, applies to any judge that returns a distance curve, and directly fixes the LatentSync filter.

### G2. Curve-shape normalisation (median - min) / MAD
- Same idea with no impostors needed. Cheaper but the curve's own spread also shrinks with salience, so it may over-correct. Run alongside G1 at zero extra cost.

### G3. Motion-residualised confidence (START_HERE step 5)
- Regress LSE-C on lip speed in English, subtract. Textbook covariate adjustment; needs a lip tracker at inference and can only remove the linear part. Baseline for G1, not a contribution.

### G4. Per-language thresholds
- Needs language labels at filter time and hides the failure rather than fixing it. Baseline only.

### G5. Relative (offset-classification) training objective vs absolute contrastive margin
- **Gap**: the three-judge window comparison confounds window, objective and training data. Nobody has varied objective and window inside one judge.
- **Smallest decisive experiment**: heads on frozen SyncNet embeddings trained on 2,766 English-only TalkVid clips (575 speakers): objective {contrastive distance, softmax over 31 offsets} x window {1, 5, 9 embeddings}, 3 seeds. Under 2 T4-hours. English-only training means a Japanese gain cannot come from language exposure.
- **Outcomes**: 40% objective matters more than window (supports the margin mechanism, gives the architecture claim); 35% window dominates (textbook, weaker); 25% neither on frozen features (then end-to-end fine-tune is the next step).

### G6. Language-balanced contrastive fine-tune
- Needs Japanese training video at scale (TalkVid has 89 Japanese speakers, YouTube only; Hugging Face hosts 14). Overlaps the HPC thread's ja-FT vs en-FT test. Defer.

### G7. Viseme-aware head
- Needs Japanese phone alignment, which is currently broken (uroman reads kanji as Mandarin). Defer until `PREREG_VISEME.md` runs.

## Decision
Run G1 with G2 to G4 as baselines first, then G5. G1 beats G5 on cost (CPU on saved embeddings)
and is useful even if G5 fails. Kill criterion for G1: if the cohort-normalised score still has a
lip-motion slope at least half of LSE-C's, or swap AUC drops by more than 0.02, the margin
mechanism is wrong or incomplete and the fix half moves to G5 and end-to-end training.
