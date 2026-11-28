# Preregistration: dose ladders for "confidence = sync x evidence x familiarity"

Written 28 Nov 2026 before any ladder score exists. Tasks: `hpcq/backlog/swarm_redteam.json`.
Data: TalkVid 577 / 604-clip judge sample (exploratory set; claims need a replication on the design
dev clips or VoxBlink2 before the paper).

## Ladders (same clip, timing unchanged by construction)
- Speed, processing-matched: r087, r099, r101, r115 (new, single RIFE pass + single atempo) plus
  existing r076, r132 (also single pass). r100 (untouched) and r1null (double-processed) are reported
  but not used in the slope.
- Mouth amplitude: k140 (exists), k170, k200 (new); null k1null.
- Image evidence: resolution 160/112/80/56/40 px, Gaussian blur sigma 1 to 4, x264 crf 28/34/40/46,
  frame rate 12.5/8.3/6.25 (frame hold); null v_null (crf 18 re-encode).
- Occlusion: grey patch over 25/50/75/100% of a fixed lower-face box; control v_occfh50 removes the
  same pixel count from the forehead.

## Primary quantities, per judge (11 judges) and ladder
1. Confidence slope: in-sync score (English-SD units) against dose, speaker-level mixed model or
   speaker-bootstrap OLS, B = 2000.
2. Discrimination at each dose: AUC of in-sync vs same-language swap (core judges) or vs +-5 frame
   shift (extra judges, speed ladder).
3. Calibration gap: change in confidence minus the change that would keep false rejects constant at
   the dose's own 1% false-accept threshold. Reported as false rejects at the fixed English r100/v_null
   1% FA threshold vs at the dose's own 1% FA threshold.

## Decision rules
- Evidence bias (per ladder, per judge) is supported if the confidence slope CI excludes 0 (Holm over
  judges x ladders) AND false rejects at the fixed threshold rise while AUC drops by less than 0.02 at
  the dose where false rejects first double. If AUC falls in step, report honest uncertainty, not bias.
- Speed causal claim: slope over r076 to r132 excluding r100 and r1null; r099 and r101 must agree
  with each other within 0.1 SD (processing null check), otherwise the ladder is read only for doses
  at least 13% away from 1.0.
- Occlusion: mouth-patch effect must exceed the forehead control at the same pixel count.
- Language interaction: the slope is compared between en and ja speakers; "same slope in every
  language" is supported if the en-ja slope difference CI lies within +-0.1 SD per unit dose.
- Kill: if no ladder shows bias for more than 2 judges, the general "evidence" claim is dropped and
  the paper stays with the training-language prior plus lip-speed association.

## Addendum, 28 Nov 2026 02:30 UTC (written before any ladder2 score)
The first speed ladder showed an asymmetric curve: slowing to 0.76x and 0.87x lowers confidence for all
three core judges, speeding to 1.15x and 1.32x does not raise it, and amplitude boosts (k140 to k200) do
nothing. Ladder2 (tasks rt-ladder2-*) tests the low-articulation side directly:
- Rates r050 and r062 (same single-pass RIFE + atempo path). Prediction: the slow-side penalty keeps
  growing (r050 below r062 below r076), AUC drop under 0.02 at r062.
- Mouth damping k070, k040, k000 (lip-aperture deviation scaled toward the clip mean; teeth and tongue
  texture are not removed, so k000 is "much less motion", not "no visible speech"). Prediction: confidence
  falls with damping. If k000 changes SyncNet by less than 0.1 SD, the warp is too weak to test amplitude
  and the k ladder is reported as uninformative, not as evidence that amplitude does not matter.
- Read: slope per judge on r050..r099 (log rate) and on k000..k1null, speaker bootstrap, language
  interaction as in the main rules.

## Addendum, 28 Nov 2026 04:20 UTC (before any VB2 extra-judge score)
VoxBlink2 replication of the training-language crossover (tasks rt-vb2-mat-*, rt-vb2-extra-*; v_null,
fps 8, crf 34, occ 75, forehead control; 578 dev clips). Prediction: at fps 8 the VoxCeleb and LRS3
AV-HuBERTs raise false rejects for ja and ko more than for en (difference CI above 0), and the
ja-trained AV-HuBERTs raise them for en more than for ja. Supported if both directions hold with
AUC drop <= 0.02; the forehead control must stay null.
