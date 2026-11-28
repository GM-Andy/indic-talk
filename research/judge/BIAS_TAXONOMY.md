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
