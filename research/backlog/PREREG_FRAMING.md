# Preregistration: what lip-sync judge confidence measures

Written 27 Nov 2026, before any test-split or split-B score exists. Dev split (speaker half A) results shown so far are exploratory and listed in PLAN.md section 1. Everything below is scored on the frozen design (DESIGN.md) with the rules there. Changes after the freeze commit are listed as amendments, not edited in place.

## D1 Decomposition
Quantity: for judge j and language L, gap_jL = mean(English z) - mean(L z) on in-sync clips, in English SD.
- Articulation part A_jL = change in gap_jL when L's clips are sped to English median syllable rate (paired within clip, existing speed versions r076 to r132 and the design speed edits), as share of gap. Cross-check: share of the shortfall explained by judge-free lip measures (lip speed, mouth opening) fit on English only (39b).
- Training-language part T_jL = difference in gap_jL between judge pairs that differ in training language only: AV-HuBERT base en vs ja (same architecture, 7 other judges as controls), StableSyncNet ja-FT vs en-FT (3 seeds each, paired by seed). Same-speaker bilingual contrast B_jL = within-speaker language effect (en-ja, en-zh, en-ko, en-hi, dev then test speakers).
- Other: pitch-level term (pitch ladder), gender, dataset. Unexplained = gap - A - T - other.
Primary test per judge: A and T each have a speaker-bootstrap CI; the claim is supported for a judge if at least one of A, T excludes 0 and A + T >= 50% of the gap. The claim as a whole is supported if that holds for at least two of the nine judges, in at least two datasets. Kill: neither A nor T excludes 0 for any judge on the test split.
Identifiability caveat, stated in the paper: within a natural language, articulation rate and language are correlated; the speed edit separates them for SyncNet, the judge-pair contrast separates them for the training-language part. A judge whose training language we cannot vary (SyncNet v2, Synchformer) gets A only, and T is reported as not identified.

## D2 Error rates
At the cutoff giving 1% false accepts on swapped clips in English (per judge), report per language and per articulation band (lip-speed terciles from judge-free landmarks, English cut points): false reject of true clips, false accept of |shift| >= 5 frames, offset hit relative to own shift-0 prediction. "True" clips are those whose judge-free native offset (51_native_offset.py, validated: median error <= 0.5 frame on injected shifts, no language-dependent bias) is within 1 frame; sensitivity run with all clips. Primary: difference in false-reject rate between each language and English, and between low and high articulation terciles within English. Supported if a CI excludes 0 for at least two judges. Human frame-step check (40 clips per language, blind) reports agreement with the reference; if the reference disagrees with the human on more than 15% of clips for a language, that language is excluded from the reference-based analysis.

## D3 Downstream harm
Filter: SyncNet LSE-C >= 3 (LatentSync), plus StableSyncNet at its 10th-English-percentile cutoff. Report pass rate by language and articulation tercile on TalkVid, MultiTalk and VoxBlink2 split A (dev) then test. Supported if the Japanese or lowest-articulation pass rate is below 0.67 of English for the SyncNet filter in at least two datasets. Generator fine-tune only if supported and time remains.

## D4 Readout location
Synchformer: language gap at each block's readout vs the logits, with controls (random-direction ablation, matched-norm) from the internals thread. Reported as a probe result. No causal claim without an intervention that changes the gap and keeps swap AUC within 0.02.

## D5 Fix
Candidates: per-clip normalised SyncNet (course fix 1), motion-direction erasure (LEACE), multilingual balanced fine-tune, decision judge. Selection on dev speakers only. Success on VoxBlink2 split B speakers (scored once): gap for Japanese and Korean reduced by >= 0.3 SD (CI excludes 0), swap AUC within 0.02 of control, over 3 seeds, no diverged seeds hidden. A fix that narrows the gap by losing swap AUC is a failure.

## D6 Held-out prediction (written before scoring split B and VividHead)
From the pooled dev model, for each judge x language contrast: estimate and prediction interval = estimate +- 1.96 sqrt(se^2 + tau^2), floored at +-0.15 SD. Split B (new speakers, same source): at least 80% of contrasts inside their interval, no sign flip among contrasts whose pooled CI excludes 0. VividHead (clip level, no speaker ids, 595 ja and 1,168 ko clips): same rule with clip-bootstrap CIs, reported as optimistic. A miss means the effect is dataset-dependent and the claim shrinks to the datasets where it replicated.
