# In-sync gold set v1: protocol

Written 28 Nov 2026, before any labelling. Closes audit flaws F1 (no verified in-sync truth) and F2 (judge-free
reference not validated) in `research/audit/METHODOLOGY_AUDIT.md`. The rule in section 5 is frozen: any change
after the first label goes in `research/LEDGER.md` with a reason.

## 1. Question
For clips the judges are told are in sync, what share is really in sync, by language? And how far off are the
rest? The answer has to come from the clip itself, with no judge involved.

## 2. Why a human can measure 80 ms but not see it
Watching in real time, people miss audio that leads by up to about 45 ms or lags by up to about 125 ms
(ITU-R BT.1359). So the task is a measurement. When closed lips open (after p, b, m, or a closed-mouth start),
the sound starts within a few ms of the visible opening. Mark both on one time axis and the offset is the gap.
At 25 fps one frame is 40 ms, so a 2-frame offset is a 2-tile gap.

## 3. Clips
- Pools: design dev clips only. TalkVid and MultiTalk from `design_versions_v2`; VoxBlink2 split A dev from
  `design_versions` (VoxBlink2 was not affected by the clock bug that forced the v2 rebuild). These are the exact
  224 px, 25 fps, 5 s files the judges score.
- Excluded by code: the design test split, VoxBlink2 split B, VoxBlink2 wave 2, VividHead.
- Languages: en, ja, ko, zh. 100 clips per language, one clip per speaker, so clip and speaker are the same unit.
  Within a language, datasets get equal quotas (topped up if one is short; ko has no MultiTalk).
  Built 28 Nov: en, ja, zh 100 each; ko 93 (the ko dev pool has 93 distinct speakers); 39 catch copies; 432 items.
- Draw and order use an md5 hash of the clip id only. No judge score, reference offset or lip speed is used.
  Items come in blocks of four (one per language, shuffled), so any prefix is balanced.
- Catch items: 10% of clips get a second copy with the audio shifted by a known amount (-120, -80, -60, +60,
  +80 or +120 ms), placed at least 40 items away from the original.
- 2AFC calibration: 10% of clips always get the two-choice task too, even when openings were measured.

## 4. What the annotator does
Build: `hpc_next/56_gold_bundle.py` (CPU, queue task `gold-bundle-v1`). Page: `research/gold/labeller.html`.

1. Openings. For each clip the script finds up to 3 lip openings from MediaPipe inner-lip aperture (audio
   onsets if no face is found). Each is shown as 19 mouth frames, plus a waveform and spectrogram of exactly
   the same 760 ms. The opening sits at a random point in the strip, so the strip centre carries no
   information. The annotator clicks the first open frame and the burst. A dashed line shows an audio-only
   burst guess, which the annotator accepts or moves. `N` = no clear opening, `U` = unsure. The page moves on
   after 2 confident openings.
2. Two-choice fallback, used when no confident opening was marked (and on the 10% calibration subset). Two
   trials: the clip against a copy with audio +80 ms, and against -80 ms. Both copies play at 0.5x with pitch
   kept. The annotator picks the one that looks in sync, or "can't tell". Left and right are randomised.
3. Clip checks: face is not the speaker, mouth hidden, more than one voice or music, other defect, free note.

Blinding: the page shows only a blind id. It never shows the offset, any score, the language or the dataset.
Sound is off unless the annotator plays the clip. Faces and voices can still reveal the language. The key
(`gold_key.csv`) stays on scratch until labelling ends; only its sha256 leaves the HPC before then.

## 5. Rule for the label (frozen)
- Event offset (ms) = t(first open frame) - t(burst) = 40 x open_tile - burst_ms. Positive means the lips open
  after the sound (audio early), the same sign as `51_native_offset.py`. The open time is the start of the
  first open frame, as a player shows it.
- Confident events: not skipped and not marked unsure. Clip offset = median of confident events.
- Two or more confident events within 80 ms of each other: in sync if |offset| <= 40 ms, else off.
- Two or more that differ by more than 80 ms: unsure.
- Exactly one confident event: in sync if |offset| <= 40 ms, off if |offset| >= 80 ms, else unsure.
- No confident event: from the two-choice trials. Original chosen in both: in sync. A shifted copy chosen in
  either: off. Anything else: unsure.
- Any clip check ticked except "other": defect. Defects are counted and reported by language, then left out of
  the in-sync gold set. "Other" is read from the note.

## 6. Annotator accuracy (catch items), decided before labelling
- Error per catch item = (offset of copy - offset of original) - (-shift). Report median error (bias),
  median |error| and 90th percentile |error|.
- If the 90th percentile |error| is above 40 ms, the set cannot settle 1-frame questions. Then we report only
  the 2-frame-or-more rate (|offset| >= 80 ms) and say so.
- Two-choice accuracy: on calibration clips, the share of trials where the original wins, split by the
  measured offset (|offset| <= 40 ms vs more). Two-choice labels are used only if that share is at least 75%
  on clips measured in sync.

## 7. Outputs and analysis
- Per language: share in sync, off and unsure; share with |offset| >= 80 ms; defect share. Wilson 95% CI
  (one clip per speaker, so no clustering is needed). Language contrasts as differences with Newcombe CIs.
- Validation of the automatic reference: agreement of `51_native_offset.py` with the hand offset on the same
  clips (within 1 frame), by language. Same for the judges' best-lag estimates, as a secondary check.
- Every number from this set is labelled "gold v1, one annotator".

## 8. Effort and limits
- About 15 s per clip [estimate], so about 1.8 hours for 440 items. Label in sittings of about 20 minutes.
  The first 120 items (30 per language plus catch) already give a rough read.
- One annotator. The audit asks for a second annotator on 20% and Cohen's kappa; catch items measure one
  person's accuracy, not agreement between people. A volunteer can label the same bundle later.
- Openings are found automatically, so clips with little lip movement get fewer events. That is the
  articulation effect itself, so the per-language yield of confident events is reported, not hidden.
- The annotator knows the hypothesis. Measurement on hidden strips and the catch items are the protection.

## 9. Relation to the laptop page
The 120-clip page built on 28 Nov in the "Decide next strategy" thread uses the same idea with manual
stepping. v1 here replaces it as the gold set; its labels, if any, are a pilot and are not pooled.
