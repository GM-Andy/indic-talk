# Evidence-aware sequential judge: first result (27 Nov 2026, 23:10 UTC)

Prereg: `PREREG_EASJ.md` (with amendment 1). Code: `embed.py`, `easj.py`. Tables: `results/`.
SyncNet v2, frozen, 604 TalkVid clips, evaluation half 305 clips (en 64, hi 58, ja 66, ko 56,
zh 61). Thresholds from English calibration clips only. Rates with 95% speaker-bootstrap CIs.
FR = in-sync true pair rejected. FA = swapped audio (another speaker, same language) accepted.

## Headline
At 1% English false accepts:

| judge | en FR | ja FR | ja minus en | max FA in any language | swap AUC (all) |
|---|---|---|---|---|---|
| stock LSE-C | 5% [0, 11] | 15% [7, 24] | +10 pts | 2% | 0.98 |
| per-language threshold (uses labels) | 5% | 5% | 0 | **16% (zh)** | 0.98 |
| FairCal-style cluster calibration | 5% | 5% [0, 10] | 0 | 2% | 0.98 |
| **Z judge** (video-conditional null, fixed length) | 5% [0, 11] | 5% [0, 10] | 0 | 2% | 0.98 |
| **EASJ** (sequential, accept / reject / abstain) | 5% [0, 10] | 15% [7, 25] | +10 pts | 5% | n/a |

- Z judge rescues 7 of the 10 Japanese clips stock rejects and newly rejects none of them
  (paired sign test on clips, p = 0.016). It passes the preregistered rule (i) to (iii) for the
  fixed-length variant. But it ties the FairCal-style baseline, and it is cohort score
  normalisation (a known idea), so it is not a contribution on its own.
- **The preregistered sequential three-way judge fails rule (i).** Japanese hard rejects stay at
  15%, and almost nothing goes to "insufficient evidence" (abstain 0 to 2%). The capacity model
  (predicts the Z an in-sync clip should reach from video-only quantities) does not predict the
  lower Japanese Z, so Japanese clips are rejected as "had the evidence and showed no sync".
  The original per-look reject rule is worse (ja 29%).
- The sequential reader decides after 30% of the windows on average (compute saving), but at the
  cost above.
- Shift-only null (own audio shifted by >= 1 s, no external data): ja FR 12%. The gain comes from
  scoring the video against other speakers' audio, not from the clip's own audio.

## The finding that matters for the paper
The Z judge helps only at a lenient operating point. At stricter points the gap is untouched:

| operating point | stock en / ja FR | Z judge en / ja FR |
|---|---|---|
| 1% English false accepts | 5% / 15% | 5% / 5% |
| LatentSync filter LSE-C >= 3 (Z matched to the same English pass rate) | 6% / 23% | 8% / 18% |
| 10% English false rejects (prior-work convention) | 12% / 45% | 14% / 47% |

Swapped audio is accepted 0% of the time at the two strict points in every language, for both.
So at the thresholds people use, Japanese in-sync clips are rejected because their true-pair
scores are low, not because the null scale differs. Per-clip normalisation fixes false-accept
uniformity, but the gap lives in the in-sync score distribution (agreement quality). This
matches the internals sweep (signal size explains about 18% of the gap) and the red team's
"familiarity first" verdict. A fix has to change how well the judge matches Japanese audio to
Japanese lips, not how its score is scaled.

## Exploratory diagnostics (not preregistered; hypotheses only)

**Re-reading frozen SyncNet features with a multilingual head does not close the gap.**
`evhead.py`: per-window evidence head on frozen embeddings, trained on 60 English calibration
clips vs 60 clips balanced over five languages vs all calibration clips, 3 seeds each.
Japanese minus English FR at 10% English FR: stock 33 pts; English head 33 (30 to 36 over seeds);
balanced head 29 (27 to 33); all-language head 30 (27 to 33). Swap AUC unchanged (0.99 ja).
The seed ranges overlap, so a readout trained on Japanese speakers recovers little. Reading: the
deficit sits in the encoder's features, not in how they are read out. A fix must retrain or adapt
the encoder (the fine-tune arms), not add a head on top.

**Where the Japanese in-sync deficit sits, window by window** (`window_decomp.py`, all 604
clips, true pairs). Per window, margin = median distance over lags minus distance at the clip's
best lag. The en minus ja gap in mean margin (2.60) splits into:
- 27% [24, 30] fewer informative windows (81% of Japanese windows have a positive margin vs 91%
  of English),
- 73% weaker evidence in the informative windows (mean margin 4.9 vs 7.0).
Of the per-window strength deficit, 44% [31, 59] is predicted by articulation (English-only fit on
MediaPipe lip speed and embedding motion, applied to Japanese clips). The rest, roughly 40% of
the whole gap [estimate, combines two observational splits], is not predicted by how much the
lips move. That residual is the candidate familiarity effect, consistent with the AV-HuBERT
language swap. Korean and Chinese show the same pattern at about half the size (count share
13% and 17%; articulation share of strength 23% and 24%). Lip speed here is observational, not
an intervention.

**Independent agreement from the course arm** (`course/decide.py`, branch claude/project-thread-kcymlm,
`results/course_decide/`, 305 held-out clips, 3 seeds, its own English-trained evidence model):
evidence per window on true pairs is en 3.64 nats vs ja 0.75; SPRT accepts 52% of ja true pairs
vs 94% en at alpha 0.01; learned halting (PonderNet) closes the gap at the 10%-English bar
(ja 8% vs stock 44%) only by losing discrimination (ja swap AUC 0.994 to 0.96; seed 2 accepts 30%
of ja swaps). Two independent sequential designs fail the same way: a sequential reader cannot
add evidence the per-window features do not carry.

## StableSyncNet copy (HPC task sw-easj-stable, 28 Nov 00:00 UTC)
Same code on StableSyncNet per-frame embeddings (1 - cosine), same split, `results/stable/`.
- At 1% English FA, stock StableSyncNet already shows only a small gap: FR en 5% [0, 11],
  ja 8% [2, 15], zh 11% [5, 20]. Z judge: en 5%, ja 5%, zh 7%; swap AUC 0.98 both.
- The sequential three-way judge fails again: ja hard FR 15% [8, 23], abstain 0%.
- At the 10%-English-FR point the gap is ja 24% vs en 16% (stock) and Z does not help (ja 30%,
  en 23%). Same pattern as SyncNet: normalisation acts only near the swap tail.

## S1: slowed and sped versions, StableSyncNet (HPC task sw-easj-s1-stable)
r076 and r132 judged with the r100 thresholds (`results/stable_s1/`). Secondary outcome.
- Changing speed in either direction lowers in-sync scores a little against the clean r100
  (en mean LSE-like 0.357 at r100, 0.327 slowed, 0.325 sped). Speeding up does not raise them,
  which agrees with the red team's warning that the old H1 speed-up gain came from the
  double-processed r1null baseline.
- FR, en / ja: stock r100 5% / 8%, r076 9% / 11%, r132 5% / 9%. EASJ hard FR: r100 3% / 15%,
  r076 3% / 8% (abstain 5% / 3%), r132 6% / 12%.
- The one place the three-way judge acts as designed: slowed low-articulation clips. Low band
  stock FR 14%, EASJ hard FR 3% with 9% abstain. Small, secondary, one judge.
- Window decomposition on StableSyncNet r100: the en minus ja gap is 22% [14, 27] fewer informative
  windows and 78% weaker windows, the same structure as SyncNet (27% / 73%).

The SyncNet copy of S1 was not finished: the cloud container reset several times overnight and
stopped CPU extraction at 350 of 604 clips. StableSyncNet answers S1, so it was not restarted.

## What runs next
- Nothing queued from this lane. The useful next step for the paper is causal: change the
  judge's training language (the fine-tune arms) and rerun `window_decomp.py` to see whether the
  unexplained per-window strength deficit shrinks.
