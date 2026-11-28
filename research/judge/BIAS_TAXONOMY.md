# Where the language gap comes from: categories, evidence, what is proven

28 Nov 2026, 09:10 UTC. Corrected version. An earlier version (08:30) said the gap lives in LSE-C's lag contrast and that the distance at the correct lag is fair. That was wrong: it was driven by English TalkVid clips with real AV offsets (section 1). Scripts: `results/tv577/reconcile.py`, `lsec_split.py`, `motion_match.py`.

Gap = (English mean minus other-language mean) in English SD. FR gap = Japanese minus English false rejects at the threshold that rejects 10% of English in-sync clips. 95% speaker-bootstrap CIs.

## 1. The offset confound (TalkVid 577, r100, 604 clips)
- LSE-C's offset search finds the best lag outside the zero point +-1 for 34% of English clips but 22% of Japanese clips. The English clips gain 1.25 LSE-C units from the search, Japanese 0.31. If weak evidence caused this, Japanese would be off-zero more often, not less, so the English clips most likely carry real AV offsets (a data quirk of the TalkVid English sources [estimate]).
- Any fixed-lag score (distance at zero, PJ) punishes those English clips. That lowers the English mean and widens the English SD, so the Japanese gap looks small.
- On the clips whose best lag is at zero (en 83, ja 97):

| Score | All clips: ja gap / FR gap | Best lag at zero: ja gap / FR gap |
|---|---|---|
| LSE-C (offset search) | 1.48 / +49 | 1.41 / +45 |
| Distance at zero lag | 0.32 / -5 | 1.85 / +57 |
| PJ Granger z, 3 seeds | 0.37 / -1 | 1.14 / +48 |

So the Japanese deficit is present at the correct lag. The decision-judge thread's reading, that the deficit is in the features, holds. My lag-contrast explanation and PJ's TalkVid improvement were both artefacts of the offset clips. Caveat: selecting clips by LSE-C's own best lag is selection on a SyncNet output.

## 2. LSE-C components (exact SyncNetInstance rebuild, `lsec_split.py`)
Padding changes nothing (ja gap 1.48 vs 1.46 without padding). Removing the offset search drops the gap to 0.67, but by the section 1 mechanism, not because the search is biased. Cached-embedding LSE-C matches the official score (r = 0.9999), so extraction is ruled out.

## 3. VoxBlink2 design dev (the preregistered dev set, 75 speakers per language)
PJ does not beat SyncNet's own embeddings here. Japanese gap (z): SyncNet-emb 0.66 [0.40, 0.99], PJ 3 seeds 0.60 [0.30, 1.00]. FR gap +10 vs +8 points, both CIs include 0. Korean 0.52 vs 0.36, Chinese 0.23 vs 0.15. PJ swap AUC is higher (ja 0.97 vs 0.89). VoxBlink2 in-sync clips also show 31% to 45% off-zero peaks for both judges, so fixed-lag scoring is fragile on these clips too.

## 3b. Offset-searched scores (bk-pj-score-search, +-15 frames before the cohort z; `results/vb2/gate.py`)
Pooled FRR at 1% FAR on real swaps, Japanese gap in English SD, speaker bootstrap.
| Judge | VoxBlink2 dev: FRR / ja gap / AUC | TalkVid r100 (cohort swaps): FRR / ja gap |
|---|---|---|
| SyncNet embeddings, searched | 28.6% [18.6, 61.5] / 0.87 [0.61, 1.18] / 0.973 | 3.0% / 1.49 [1.13, 1.88] |
| PJ, English-only, 3 seeds | 3.8% [2.2, 5.7] / 0.84 [0.54, 1.26] / 0.992 | 3.1% / 1.02 [0.69, 1.54] |
| PJ, English plus Japanese (2x data) | 3.3% [1.6, 4.9] / -0.16 [-0.48, 0.22] / 0.992 | 2.3% / -0.18 [-0.48, 0.19] |
- With the offset search, PJ is much more accurate than the same SyncNet embeddings on VoxBlink2 (FRR 3.8% vs 28.6%) but no less biased (ja gap 0.84 vs 0.87). Its bias comes from training language, not architecture.
- The English-plus-Japanese arm removes the Japanese gap on both datasets. Still confounded by data size; the size-matched arms (bk-pj-lang-train) failed twice on the worker with no task log.
- The review's kill gate compares PJ with a size-matched multilingual SyncNet fine-tune, which this thread does not have. Against frozen SyncNet embeddings, PJ wins on FRR and ties on the gap.

## 3c. Smoothing dose (bk-pj-smooth, TalkVid r100, alignment kept)
Removing fast temporal structure from both streams lowers in-sync LSE-C steadily: English 6.63, 5.81, 4.65, 3.11, 1.58 at window 1, 3, 5, 9, 15 (Japanese 3.92 to 0.91). Video-only smoothing gives the same pattern. So LSE-C falls when evidence is removed even though the clip stays in sync, a dose-response that supports "judges measure evidence". The Japanese gap in English SD shrinks only slowly (1.48 to 1.25), so smoothing alone does not reproduce the language gap. Feature-space smoothing is not a pixel-level edit; the evidence-dose ladders own the pixel version.

## 4. What survives
- Motion explains part of LSE-C's gap: matching on embedding motion and lip speed halves the Japanese gap (1.49 to 0.79 [0.44, 1.07]) and removes most of StableSyncNet's (0.65 to 0.20). Observational.
- Training language moves the gap on two datasets. PJ trained on English plus Japanese, vs English only: TalkVid ja gap -0.32 vs 0.37; VoxBlink2 0.12 [-0.21, 0.53] vs 0.60; Korean also drops (VoxBlink2 0.00 vs 0.36). Confounded by twice the training data. The matched-size arms failed when their worker died and are requeued.
- Cohort normalisation only fixes the false-accept tail (decision-judge thread).

## 5. Categories (names our experiments support)
| Category | Status | Evidence | What would prove it |
|---|---|---|---|
| A. Training-language familiarity | Strongest candidate, replicated on 2 datasets, size-confounded | Section 4; decision-judge residual not explained by articulation; AV-HuBERT swap (other thread) | Matched-size PJ language arms (requeued) |
| B. Video-side articulation | Real difference (ja lip speed 0.42 vs en 0.61); explains about half of LSE-C's ja gap after matching | `motion_match.py` | An intervention that changes motion with alignment fixed |
| C. Operating point | Shown | Normalisation closes the gap at 1% FA only | Done for SyncNet and StableSyncNet |
| D. Data quirk: AV offsets differ by language | Found in TalkVid English (section 1) and in the first design build | Off-zero rates by language | Re-measure on the rebuilt clips; every fixed-lag judge must be checked |
| E. Edit artefacts in speed versions | Present | PJ slope -0.71 vs SyncNet-emb +0.62 | Natural-rate control |
| F. Score statistic (lag contrast) | Withdrawn as a cause | Section 1 | n/a |
| G. Network internals (norms) | Not causal | Dividing by norms moves the gap 1.49 to 1.41 | n/a |

## 6. Next
1. Matched training-language arms (bk-pj-lang-train, requeued).
2. Give PJ an offset search (max over lags, then cohort z) so it is not punished by offset clips; re-score TalkVid and VoxBlink2.
3. Smoothing test (bk-pj-smooth) is still useful for category B, read with section 1 in mind.
