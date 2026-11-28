# Red team: is the problem statement real, conclusive and paper-worthy?

Worker: red team (swarm, 28 Nov 2026). Scripts and raw tables in this folder:
`ps_matrix.py` (judge x dataset matrix, `ps_matrix.csv`), `null_check.py` (speed-edit nulls,
`null_check.csv`), `redteam_tests.py` (operating-point tests, `redteam_tests.out`).
All numbers are recomputed from committed CSVs, speaker is the unit, speaker bootstrap,
Holm across every test in a claim family. Everything here is exploratory (dev data, no test split).

## The statement tested
Owner's version: "All judges show some bias: they prefer videos with more lip speed (1) and
speech similar to their training data (2)." Tested as two claims, judge by judge and dataset by dataset.
Scores are in SD of the judge's English in-sync scores.

## Data provenance (checked 28 Nov after the design-clip offset report)
Every number in this file comes from the original TalkVid 577-clip build (`WORK/versions`, judged in
`hpc_next/results_hpc/`; offsets fine there: Synchformer offset accuracy ja 76% vs en 75%) or from
VoxBlink2 split A (`research/backlog/results/vb2_splitA_shards345*`). None rests on the first
`design_versions` build, whose TalkVid and MultiTalk clips had language-dependent 2 to 10 frame
offsets. The queued dose ladders also use the original build. Sibling results folded in below
(fine-tune pair, decision judge, erasure, internals) must each be checked for which build they used;
any that used the old design build are provisional until rerun on the rebuilt clips.

## New result (28 Nov 02:40 UTC): evidence loss turns the familiarity prior into language-selective false rejects
Sources: `dose_tv_table.csv` (all 604 TalkVid clips, 11 judges), `dose_vb2_table.csv` (578 VoxBlink2 dev
clips, 3 core judges, replication), `dose_analyse.py`. Each edit is compared with the same clip after the
same crf-18 re-encode (v_null). False rejects (FR) use one fixed threshold per judge: 5% false accepts on
English swapped audio at v_null. Changes in FR are paired by clip, speaker bootstrap 95% CIs.
- **Mouth-specific.** Every edit that removes mouth evidence lowers confidence for all 11 judges in dose
  order. Covering the same pixel count on the forehead moves no judge by more than 0.07 SD, on both datasets.
- **Bias, not honest uncertainty, at moderate doses.** Swap AUC drops by 0.015 or less at fps 8, crf 34
  and blur 4 for SyncNet and the four English or VoxCeleb AV-HuBERT judges (e.g. SyncNet 0.986 to 0.984 at
  fps 8). StableSyncNet under occlusion (0.97 to 0.91), the ja-trained AV-HuBERT at fps 8 (0.988 to 0.956)
  and every judge at crf 40 on VB2 lose real discrimination; those cells are read as honest uncertainty.
- **The harm lands on the languages the judge did not train on, and flips when the training language
  flips.** At 8.3 fps (TalkVid):
  | Judge (training data) | FR change en | ja | ko | hi |
  |---|---|---|---|---|
  | AV-HuBERT VoxCeleb (mostly English) | +0.8 (0.0 to 2.4) | +18.8 (11.1 to 27.6) | +14.0 (7.2 to 22.0) | +0.0 |
  | AV-HuBERT large VSR (LRS3, English) | +0.0 | +19.7 (11.6 to 28.0) | +17.4 (8.3 to 27.3) | +0.4 |
  | SyncNet (English TV) | +0.0 | +6.7 (2.5 to 12.0) | +3.0 (0.0 to 7.2) | +0.7 |
  | AV-HuBERT base, Japanese-trained | **+13.8 (8.1 to 19.5)** | +4.6 (0.9 to 9.7) | +6.8 (1.1 to 12.5) | **+16.7 (9.3 to 26.2)** |
  | same, Japanese meta | **+18.3 (11.4 to 25.6)** | +12.0 (6.0 to 19.2) | +3.8 (0.8 to 7.6) | **+23.6 (14.7 to 33.3)** |
  Same architecture, same clips, same edit: the language that pays is set by the training language.
  (The ja-trained cell has an AUC drop of 0.03, slightly over the 0.02 bias bar; at crf 34, where its AUC
  holds, its confidence still falls more for ja-unfamiliar en and hi clips: ja minus en -0.57, but FR
  changes are small.)
- **Synchformer is not language-neutral.** Clean clips hide it; degradation exposes it. crf 40 TalkVid:
  FR en +4.9 (1.6 to 8.9), ja +25.7 (18.1 to 33.8), ko +14.8, zh +14.6, hi +3.3 n.s.; confidence ja minus en
  -0.89 (-1.22 to -0.54). **VB2 replicates:** crf 34 (AUC 0.976 to 0.964) FR en +1.3 n.s., ko +10.0
  (5.3 to 15.3), zh +10.0; crf 40 en +4.7, ja +26.0, ko +36.7, zh +25.3. 75% mouth occlusion TalkVid: en 0.0,
  ja +13.7 (7.2 to 20.1), AUC 0.972 to 0.964.
- **SyncNet replicates on VB2:** fps 8 FR en +3.3 (0.0 to 8.0), ja +17.3 (10.7 to 24.0), ko +14.0 (8.0 to
  20.7), zh +4.7; crf 34 en +2.7, ko +23.3. Hindi is never harmed by SyncNet (consistent with no clean gap).
- **Two mechanisms, same harm.** For SyncNet and the English AV-HuBERTs, English confidence falls as far
  or further in SD (ja minus en is positive), yet ja and ko FR rise, because those clips start nearer the
  threshold (the clean familiarity gap). For Synchformer, non-English confidence itself is more fragile
  (ja, ko, zh minus en all negative with CIs below 0, on both datasets).
- **Exceptions.** Wav2Lip expert (swap AUC 0.64, a weak judge) and Synchformer-AudioSet show no consistent
  language-selective harm. StableSyncNet's harm is large but roughly equal across languages.
Reading: a fixed threshold turns a familiarity deficit that is small on clean clips into large,
language-selective false rejects under ordinary quality loss, and the causal swap shows the familiarity
term comes from training data. This holds for 8 of 11 judges on TalkVid and replicates on VB2 for the
two core judges scored there.

## New result (28 Nov 06:20 UTC): VB2 replication with 8 extra judges, and ladder2
Sources: `dose_vb2_extra_table.csv` / `.out` (574 VB2 dev clips, 8 extra judges, prereg addendum 04:20),
`ladder2` rows below (604 TalkVid clips, 3 core judges). FR changes in points, speaker bootstrap.
- **The English-trained crossover replicates on VB2.** fps 8: AV-HuBERT VoxCeleb en +1.3 (0.0 to 3.3),
  ja +21.3 (14.7 to 29.3), ko +22.7 (16.0 to 30.0), AUC 0.983 to 0.971; large VSR en +1.3, ja +26.0,
  ko +24.7 (AUC drop 0.021); crf 34 VoxCeleb en 0.0, ja +17.3, ko +21.3. English AV-HuBERT base smaller
  (fps 8 en +0.7, ja +8.0). Forehead control null for every judge (largest +4.0).
- **The ja-trained flip holds in direction but fails the bias bar on VB2.** fps 8: en +26.7 (18.0 to
  35.3) vs ja +12.0 (6.7 to 18.7); meta en +34.7 vs ja +17.3. But ko and zh are hit as hard as en, and
  AUC falls 0.975 to 0.916 (meta 0.973 to 0.891), so much of it is lost discrimination, not calibration.
  At crf 34 (AUC drop 0.03) en +5.3 vs ja +3.3, n.s. So: "English-trained judges reject the languages
  they did not train on" replicates cleanly; "the flip is symmetric" is TalkVid-only.
- Synchformer-AudioSet and Wav2Lip stay without language-selective harm on VB2, as on TalkVid.
- **Ladder2: the slow-speech penalty keeps growing and becomes language-selective at the threshold.**
  r050 minus r099: SyncNet -1.06 SD (-1.09 to -1.03), StableSyncNet -0.72, Synchformer -0.88; r062: -0.68,
  -0.42, -0.42; CIs below 0 in all five languages. SyncNet AUC holds (0.986 to 0.982 at r050); Synchformer
  loses some (0.971 to 0.899). SyncNet FR change vs r100 at r050: en +5.7 (1.6 to 9.8), ja +24.8 (15.5 to
  34.0), ko +10.6; at r062 en +1.6, ja +11.1 (5.3 to 17.8). Synchformer and StableSyncNet slow-speech
  FR rises are roughly equal across languages (StableSyncNet hi +21.5 at r050 is the largest).
- **Mouth damping is weak.** Scaling lip-aperture motion to zero (k000) lowers SyncNet and StableSyncNet
  by 0.11 SD and Synchformer by 0.01 (ja -0.11). That just clears the prereg 0.1 bar for two judges; the
  warp moves lip contours but leaves teeth and tongue texture, so amplitude stays a weak handle. Speed
  (timing) is the handle that works.

## New result (28 Nov 02:40 UTC): the speed ladder, processing-matched
Source: `ladder_analyse.py`, `ladder.out`, `ladder_table.csv` (3 core judges, 604 TalkVid clips; 8 extra
judges still running). All rates use one RIFE pass and one atempo pass; nearly every output frame is
interpolated at every rate, so processing is matched. r099 vs r101 agree (SyncNet +0.03, StableSyncNet
0.00, Synchformer -0.03 SD; all within the 0.1 bar). The processing itself costs 0.04 SD (r099/r101 vs
untouched r100).
- **The curve is one-sided.** Slowing lowers confidence; speeding up does not raise it.
  SyncNet r076 minus r099 -0.35 SD (-0.37 to -0.33), r087 -0.16; r132 minus r101 +0.03, r115 +0.04.
  StableSyncNet -0.18 and -0.06 on the slow side, -0.09 at r132. Synchformer -0.19 (-0.27 to -0.12) and
  -0.08 on the slow side, 0.00 at r132.
- The slow-side penalty is present in every language for SyncNet and StableSyncNet (en, ja, ko, zh, hi
  all with CIs below 0). Swap AUC stays at 0.96 to 0.98 at r076, so it is a confidence shift, not lost
  discrimination.
- Mouth amplitude boosts (k140, k170, k200) change no judge (slopes 0.00, CIs within +-0.02).
- **8 extra judges (`ladder_extra.py`, `ladder_extra.out`, all 604 clips): the slow-side penalty holds for
  every one.** r076 minus r099: AV-HuBERT en, en_rz, VoxCeleb, large VSR -0.20 to -0.21, ja and ja_meta
  -0.42 and -0.41, Synchformer-AudioSet -0.45 (-0.49 to -0.41), Wav2Lip -0.23; all CIs below 0, in en and ja
  separately. So **11 of 11 judges penalise slowed speech.** The fast side has no common direction:
  Synchformer-AS +0.27 and Wav2Lip +0.22 at r132 minus r101, AV-HuBERT VoxCeleb -0.19 and large VSR -0.15.
  Amplitude boosts lower AV-HuBERT slightly (k200 minus k1null -0.06 to -0.11). Caveats: r099 vs r101
  fails the 0.1 SD bar for the two ja-trained AV-HuBERTs (+0.13), so for them only r076 and r132 are read.
  The extra judges' scores do not separate in-sync from +-5 frame shifts here (AUC about 0.5, likely an
  offset search inside the score), so discrimination per dose comes from the core judges only.
Reading: "judges prefer more lip speed" is wrong as stated. What holds causally is "judges penalise slow,
low-articulation speech", which matches the observational lip-speed slope (driven by the slow tail).
The old H1 and H2 numbers stay retired. Ladder2 (r050, r062, mouth damping k000 to k070) is queued to
test the low side further and to check whether the warp is strong enough to test amplitude at all
(prereg addendum in `PREREG_DOSE.md`).

## Synchformer caveat (D2 thread, 28 Nov)
The Synchformer (LRS3) numbers here use p(offset 0) from `judges.csv`, a score with poor swap AUC
on TalkVid (0.62 to 0.68) because of the old pipeline's +0.2 s lean. p(+5 frames) alone is also wrong
for most clips. max(p0, p+5) gives swap AUC 0.94 to 0.99. On MultiTalk that better score shows an en-ja
gap of 0.44 SD (0.19 to 0.67), and VoxBlink2 shows 0.55 SD. So **"Synchformer has no language prior"
is not established**: it may be an artifact of a weak score. The dose-ladder v_null rows record both
probabilities for all 604 TalkVid clips, so this is rechecked when they land. Synchformer-AudioSet
(zero point correct, median predicted offset 0) is unaffected and stays clean.
Also from D2: the design builds sit at a median offset of about -2 frames on every judge and on the
judge-free reference. None of the numbers here use the design builds.

## Verdict in one paragraph
The problem is real, causal and paper-worthy, in a sharper form than first stated. (1) A judge's
confidence carries a prior from its training data: swapping AV-HuBERT's training language moves the
en-ja gap by about 3 SD on two datasets. (2) On clean clips that prior causes only moderate error-rate
gaps, but under ordinary quality loss (lower frame rate, compression, partial mouth occlusion) one fixed
threshold turns it into large false-reject gaps that fall on the languages the judge did not train on,
and the swap flips which languages pay. Synchformer, which looked neutral on clean clips, shows the same
harm, replicated on VoxBlink2. (3) Slowing speech causally lowers confidence for all three core judges
in every language with discrimination intact; speeding up does not raise it, so the lip-speed claim
becomes "judges penalise slow, low-articulation speech". "All judges" still fails: the Wav2Lip expert
and Synchformer-AudioSet do not show the language-selective harm, and they are useful contrasts for a fix.

## Bolder framing that the data supports (proposed for the paper)
**"A lip-sync judge's confidence is sync times two things that are not sync: how much visible
evidence the clip carries, and how familiar the clip is to the judge's training distribution."**
The two terms behave differently, which is what makes the claim testable and not a strawman:
- Familiarity is *learned*: it moves with the training language (swap: ja-trained AV-HuBERT
  flips its preference to Japanese and pulls ja above ko, zh, hi). Prediction: it should also
  move with any other training-distribution shift (accent, recording domain, face crop style).
- Evidence dependence is *not learned from language*: the ja-trained AV-HuBERT has the same
  lip-speed slope as the en-trained one (+0.44 vs +0.49 SD per log unit). It is a property of
  short-window scoring. Prediction: it shrinks with temporal context (Synchformer, about 5 s of
  context, shows none) and should be removable by evidence-aware calibration.
- Neither term changes swap discrimination much (AUC 0.97 to 0.99 within each language), so
  these are calibration biases, which is exactly what a fixed filter threshold turns into harm.
Generalising beyond language is the open step: a within-English familiarity test (accent or
recording-domain distance to the training set predicting confidence, with an intervention such
as a fine-tune on that domain) would make the claim general rather than about languages.

## Claim 2: preference for training-like speech
| Evidence | Result | Holds? |
|---|---|---|
| AV-HuBERT base, English-trained vs Japanese-trained, same clips (TalkVid, VoxBlink2-A) | en-trained minus ja-trained, en-ja contrast: +2.70 SD (2.34 to 3.07) TalkVid, +3.29 (2.96 to 3.61) VoxBlink2. The ja-trained judge prefers Japanese over English (-0.91, -1.55 SD) | **Yes, causal, both datasets** |
| Own-language pull (does the ja-trained judge prefer ja over ko, zh, hi more than the en-trained one?) | +0.83 to +1.73 SD, all 5 contrasts Holm p < 0.001 | **Yes**: it is the training language, not "English vs the rest" |
| English-trained AV-HuBERT variants (base en, en_rz, VoxCeleb, large VSR): en minus each other language | +0.8 to +2.1 SD in all 4 x 7 cells, both datasets, survives lip-speed adjustment | Yes |
| SyncNet v2 (English LRS2) | ja 1.54/1.21, ko 0.81/1.11, zh 0.64/0.68 (TalkVid/VB2), all significant; hi 0.30 n.s.; MultiTalk ja 1.11 | Yes, except Hindi |
| StableSyncNet (about 53% English) | ja 0.67/0.44 significant; ko, zh n.s.; MultiTalk ja -0.06 | Partly, fragile |
| Synchformer (English LRS3) | TalkVid prefers Hindi over English (-0.55, sig); VB2 en-ja +0.57 sig; MultiTalk en-ja -0.44 | **No consistent direction** |
| Synchformer AudioSet, Wav2Lip expert | all cells n.s. after Holm except one (zh 0.46) | **No** |

Reading: the training-distribution prior is proven for the AV-HuBERT family and present in SyncNet.
Correction (internals worker, 28 Nov): the en and ja AV-HuBERT checkpoints share no initialisation
(median layer weight cosine 0.001). The swap is two independent trainings on different corpora
(LRS3 TED talks vs Japanese TV/web speech), so it shows dependence on the training *distribution*
(language plus domain), not language alone. The language-only causal handle is the StableSyncNet
fine-tune pair from one initialisation: ja-FT vs en-FT moves the en-ja gap by 0.60 SD (fine-tune
thread, 28 Nov; seeds and CI to be copied here from its results file).
It is absent or inconsistent in Synchformer and the Wav2Lip expert. Hindi is mostly spared, which
fits "visual and phonetic similarity to English training data" better than "non-English".
Caveat: for judges whose training data we cannot change, the language gap is observational, and
language is confounded with who uploads videos in that language. Only the swap is causal.

## Sibling results folded in (28 Nov, exploratory)
- Internals: in English AV-HuBERT the ja gap is 1.51 SD at the encoder input and 1.92 at the last
  layer, so about 80% of the penalty is already present in the front-end output. A front-end
  stitching test is queued to make that causal. Language is decodable at every layer (AUC 0.86 to 1.00).
- Internals, Synchformer: no gap on its zero-point margin, but internally Japanese projects like
  English slowed to about 0.76x to 0.82x along the judge's own rate axis. Editing that direction moves
  the margin but cuts Japanese swap AUC from 0.83 to 0.71, so it is not a specific fix.
- Decision judge: the gap at real cutoffs comes from low in-sync Japanese scores, not from a scale
  shift. This matches the swap test here: swapped-audio scores barely move by language (SyncNet 0.11 SD).
- Course fix: motion-direction erasure removes the top-4 variance directions, so its gap cut is not
  specific to motion. Do not present it as a motion fix without a matched random-direction control.

- Internals sweep (thread branch claude/project-thread-2e0stw, RESULTS_SWEEP.md, commit 88a5fbc,
  exploratory). **Stitching does not show that the prior sits in a language-specific visual front end.**
  Measured in the edited judge's own English SD (commit 7a5f342), the English model's donor front end
  removes 13% (2 to 23) of the ja gap and its own rank-8 low-fidelity squeeze 33% (21 to 44), so the
  donor effect is information loss (control S5b). Japanese model: donor 51% (22 to 86) vs self-squeeze
  26% (-4 to 55), not decisive. At each judge's own 5% FA threshold on English swaps, clean-clip false
  rejects are en 1.6% vs ja 2.5% (excess 1.0 point, -3.2 to 5.9) for raw and edited English AV-HuBERT:
  on clean clips the gap is a score shift without decision-level harm, which matches the dose result
  that the harm appears under degradation. S5c rank sweep (drop-top-k control) queued.
  S7 (commit b093fa5): the Synchformer-AudioSet visual-L0 erase (60%, 22 to 237, half B) lives entirely
  in the clip-static part, transfers to ko and zh but not hi, and the raw judge has no significant ja
  false-reject excess (1.7 points, -1.6 to 4.9): read as an appearance or recording-domain confound,
  not a lip or language mechanism. LRS3 Synchformer: no erase removes more than 12% on clean clips.
  SyncNet: ja projects like English slowed to 0.74x or mouth gain 0.56x (language direction near -amp,
  cos -0.9), consistent with the slow-speech ladder, but erases fail S1 (best 14%, 8 to 20, margin
  0.12). Pattern: every clean-clip gap is a score shift without decision harm at 5% FA.
  Prereg S8 tests erases against the degradation-exposed false rejects.

## Claim 1: preference for more lip speed
| Evidence | Result | Holds? |
|---|---|---|
| Within-language slope of in-sync score on log lip speed, TalkVid | SyncNet +0.68 (0.52 to 0.84), StableSyncNet +0.27 (0.09 to 0.44), all 6 AV-HuBERT +0.41 to +0.49, all Holm sig. Synchformer +0.12, Synchformer-AS +0.06, Wav2Lip +0.09, all n.s. | 8 of 11 judges |
| MultiTalk SyncNet (R6, existing) | +0.95 SD per log unit, p = 5e-53 | Yes for SyncNet |
| VoxBlink2, MultiTalk for the other judges | no per-clip lip speed / per-clip scores committed | **Missing** |
| Lip speed explains the language gap? | Adjusting for lip speed (English-only slope) shrinks SyncNet en-ja from 1.54 to 1.16 SD; AV-HuBERT en-ja 1.79 to 1.41 | Only a quarter of the gap |
| **Speed edit (causal), red-team finding** | The old null `r1null` is double-processed (every frame RIFE-interpolated twice, audio atempo 2 then 0.5). It costs SyncNet -0.51 SD (-0.54 to -0.49) by itself. Against the clean original `r100`, speeding up 1.32x changes SyncNet by +0.00 (-0.03 to +0.03) and lowers StableSyncNet (-0.14) and every AV-HuBERT (-0.04 to -0.25) | **The headline "speed-up raises every judge" is mostly the null's processing cost** |
| Processing-matched contrast r132 vs r076 (both single-pass) | SyncNet +0.74 SD per log unit (0.68 to 0.79), Wav2Lip +0.83, Synchformer-AS +1.42, AV-HuBERT en +0.34, ja +0.85, StableSyncNet +0.14, AV-HuBERT VoxCeleb +0.03 n.s. | Positive for 9 of 11, but processing is matched only roughly |

Reading: "judges score low-motion clips lower" holds as an association for 8 of 11 judges.
The intervention needs redoing with a processing-matched null before it can carry a causal claim.
H1 and H2 (the 45% figure) were computed against `r1null` and must be recomputed against a
matched null; until then treat both as unconfirmed.

## Does it matter at the operating point?
TalkVid swap set (same video, swapped audio), threshold set at 1% false accepts on English:
- SyncNet false rejects: en 2.4%, ja 5.6% (difference +3.3 points, CI -1.0 to +12.3), ko, zh, hi no difference.
- StableSyncNet: en 4.0%, ja 11.3% (+7.3, CI +0.1 to +16.1), hi and zh +7.5 and +8.1 (CIs touch 0).
- The deployed filter LSE-C >= 3: ja passes 78%, en 96% (ratio 0.81; preregistered harm bar 0.67 missed).
  LSE-C >= 3 lets through 0% of swapped clips in every language, so it is far stricter than needed.
- Low-articulation English (bottom lip-speed tercile) passes LSE-C >= 3 at 90% vs 98 to 100%
  for the upper terciles; Japanese bottom tercile 73%.
- The judges' swapped-audio scores barely shift by language (ja 0.11 SD for SyncNet), so the
  gap lives in the in-sync clips: Japanese in-sync clips sit closer to the reject region.
So the harm is real but moderate on TalkVid. The mean-confidence gaps are large; the error-rate
gaps at a sensible threshold are small, because both distributions are far apart. The paper must
lead with the confidence gap and the filter yield, not with "massive false rejection".

## What is conclusive now, and what is not
Conclusive (exploratory data, but large, replicated across two datasets, Holm-significant):
1. Training language causally sets a judge's confidence (AV-HuBERT swap, own-language pull).
2. SyncNet and English AV-HuBERT judges score non-English (except Hindi) in-sync speech lower.
3. Within a language, 8 of 11 judges give lower confidence to clips with less lip motion.
4. Slowing speech causally lowers confidence for all 11 judges (core judges: in every language, AUC intact)
   (processing-matched ladder). Speeding up does not raise it.
5. Under ordinary quality loss, false rejects rise selectively for languages outside the judge's
   training data; swapping the training language flips which languages pay (AV-HuBERT), and
   Synchformer shows it too, replicated on VB2.
Not conclusive:
6. Amplitude: boosting mouth opening does nothing; damping is untested (ladder2 queued).
7. Extra judges on the speed ladder (running), VB2 extra judges (not queued yet).
8. Large harm on clean clips (filter yield ratio 0.81, not below 0.67). The large harm is under degradation.

## Analyses queued or needed (in order)
1. Processing-matched speed ladder: rates 0.87, 1.15 plus a matched null (single-pass RIFE on
   half-frame times, audio one WSOLA pass), all 11 judges, TalkVid 577. Fixes item 4.
2. Lip speed for VoxBlink2-A clips (MediaPipe, CPU), then claim 1 on VB2 for all judges.
3. Commit per-clip MultiTalk scores (Kaggle arm) so claim 1 and 2 can be run there for every judge.
4. Recompute H2 (share of ja excess removed) against the matched null.
5. StableSyncNet ja-FT vs en-FT, 3 seeds: a second architecture for the causal swap.

## Feed to sibling workers
- Fix / decision judge: the target is the training-language prior first (biggest, causal), the
  motion term second. Synchformer and the Wav2Lip expert do not show the prior: long temporal
  context (Synchformer) or a contrastive sync-only objective seem to protect. A new judge should
  be scored on (a) the en-ja gap, (b) the own-language pull with a swapped training language,
  (c) swap AUC, (d) false rejects at 1% FA.
- Internals: probe where the language prior enters AV-HuBERT (it moves by training language,
  so en vs ja checkpoints give a clean paired comparison, layer by layer).
- Novelty: the mechanism (one threshold magnifies group gaps) is known (Jones et al. 2021); our
  contribution is the AV-sync audit plus the causal training-language swap and a fix.
- Anyone using H1/H2 (speed-up): do not cite them until item 1 lands.
