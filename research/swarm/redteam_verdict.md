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

## New result (interim, 28 Nov 01:00 UTC): evidence and familiarity compound
Source: `dose_interim_table.csv`, `dose_interim.out` (`dose_analyse.py` on rt-dose-core shards, about
520 of 604 TalkVid clips, 3 core judges; Synchformer scored as max(p0, p+5)). Each edit is compared with
the same clip after the same crf-18 re-encode (v_null). False rejects use a fixed threshold: 5% false
accepts on English swapped audio at v_null. Speaker bootstrap CIs.
- Every edit that removes visible evidence lowers confidence for all three judges, in dose order
  (resolution, blur, compression, frame rate, mouth occlusion). Covering the same number of pixels on
  the forehead does nothing (|change| <= 0.06 SD), so the occlusion effect is specific to the mouth.
- Sync information mostly survives moderate doses: swap AUC moves by 0.005 or less at fps 8, blur 4,
  crf 34 and 40 px resolution (SyncNet 0.985 to 0.980 to 0.984).
- **The same harmless edit raises false rejects for Japanese, not for English.** SyncNet at 8.3 fps:
  English +0.0 points (0.0 to 0.0), Japanese +6.7 (2.8 to 11.8). At 6.25 fps: English +1.6, Japanese
  +22 (15 to 31), AUC 0.985 to 0.975. Blur 4: English 0, Japanese +5.6 (1.4 to 11.1).
- **Synchformer, the judge that looks language-neutral on clean clips, is not.** Under degradation its
  Japanese confidence falls much further than its English confidence: crf 40, ja minus en -0.89 SD
  (-1.25 to -0.56); 6.25 fps -0.70 (-1.00 to -0.40); 75% mouth occlusion -0.55 (-0.83 to -0.27);
  40 px -0.38 (-0.55 to -0.21). English false rejects do not move; Japanese rise 6 to 26 points.
- For SyncNet and StableSyncNet the English confidence drop is as large or larger in SD; the Japanese
  false-reject rise comes from Japanese starting closer to the threshold. For Synchformer the Japanese
  confidence itself is more fragile. These are two different mechanisms with the same harm.
Reading: a fixed threshold turns a familiarity deficit that is invisible on clean studio-quality
clips into large, language-selective false rejects under ordinary quality loss. This is the
strongest and most general form of the claim so far, and it covers Synchformer. Still needed: all
clips, Korean, Chinese and Hindi, the 8 extra judges, and a second dataset (VoxBlink2 replication
queued, rt-vb2-dose-*).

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
Claim 2 is real and causal, but not for all judges. Claim 1 is real as an observational
association for most judges, but our causal evidence for it (the speed edit) is weaker than we
said, because the old null was itself degraded. "All judges" is false and must go. The
statement that survives: **a lip-sync judge's confidence carries a prior from its training
language, and short-window judges also carry an articulation-evidence term; the language prior
is causal (same architecture, swapped training language, two datasets) and large; Synchformer
and the Wav2Lip expert are the exceptions, which points at what a fix must change.** That is
paper-worthy for Interspeech as an audit with a causal swap plus a fix. It is not paper-worthy as
"judges are biased against Japanese".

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
Not conclusive:
4. That motion causes the confidence drop (speed edit null problem).
5. That any of this holds for Synchformer-class judges (it mostly does not).
6. Large downstream harm (filter yield ratio 0.81, not below 0.67).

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
