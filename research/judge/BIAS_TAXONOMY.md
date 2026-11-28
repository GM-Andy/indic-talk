# Where the language gap comes from: categories, evidence, what is proven

28 Nov 2026, 08:30 UTC. TalkVid 577 r100 clips (604 clips, 435 speakers), exploratory set. Gap = (English mean minus Japanese mean) in English SD. "FR gap" = Japanese minus English false rejects at the threshold that rejects 10% of English in-sync clips. 95% speaker-bootstrap CIs. Script: `results/tv577/reconcile.py`.

## 1. The key decomposition (same clips, same SyncNet embeddings)
| Score | ja gap | FR gap |
|---|---|---|
| Official LSE-C (S3FD pipeline) | 1.49 [1.15, 1.89] | +49 pts [27, 67] |
| LSE-C rebuilt from cached embeddings (decision-judge thread) | 1.49 [1.14, 1.96] | +49 [28, 70] |
| Same, cohort z (decision-judge Z judge) | 1.15 [0.84, 1.56] | +40 [9, 58] |
| Raw distance at the fixed zero lag (no offset search, no median) | 0.32 [0.11, 0.60] | -5 [-10, 2] |
| PJ Granger head, z, 3 seeds | 0.37 [0.12, 0.71] | -1 [-8, 12] |

- Extraction is ruled out: cached-embedding LSE-C and official LSE-C correlate at r = 0.9999.
- Rescaling (cohort z) leaves most of the gap.
- What removes it is dropping the lag contrast: LSE-C = median over 31 lags minus the minimum. The distance at the correct lag is nearly fair.

## 2. Reconciling with the decision-judge thread
Both results hold. Their evidence head (`evhead.py`) is trained with wrong-lag negatives and scores a clip as max over lags minus median over lags, the LSE-C form. It keeps the lag contrast, so it keeps the gap. "The bias is in the features" should be narrowed: the features at the correct lag are close to fair; the contrast between the correct lag and the wrong lags is where Japanese clips lose. Their window split (73% weaker per-window margin, margin = median over lags minus best lag) measures the same contrast.

## 3. Why the contrast penalises Japanese (candidate mechanism, observational)
- LSE-C tracks visual motion, not agreement. Spearman with embedding motion: LSE-C 0.61, distance at zero 0.09. With MediaPipe lip speed: 0.44 vs 0.15.
- Japanese clips move less: lip speed 0.42 vs English 0.61; embedding motion 6.2 vs 7.1.
- A model fit on English clips only (lip speed, motion, embedding norms; R2 0.61) predicts Japanese LSE-C 4.42 against English 6.64 and actual 3.93. That is about 82% of the gap [estimate, observational].
- Motion-matched comparison is more conservative (`results/tv577/motion_match.py`; strata = embedding-motion quintile x lip-speed tercile, weighted to the Japanese mix). Japanese gap, raw then matched: LSE-C 1.49 then 0.79 [0.44, 1.07]; distance at zero 0.32 then 0.30 [0.02, 0.59]; PJ 0.37 then 0.16 [-0.25, 0.52]; StableSyncNet 0.65 then 0.20 [-0.20, 0.62]. Korean LSE-C 0.78 then 0.58; Chinese 0.65 then 0.52. So motion accounts for about half of LSE-C's Japanese gap and most of StableSyncNet's; LSE-C keeps a residual beyond matched motion that is still larger than the at-zero distance's. The 82% above uses norms too and is the upper bound.
- Plausible reason: when lips move slowly, neighbouring lags look alike, so median minus min is small even when the clip is perfectly in sync. LSE-C measures how distinctive the correct lag is, which is articulation.
- Embedding norm is lower for Japanese (10.0 vs 10.9) and correlates 0.63 with LSE-C, but dividing by the norm only moves the gap from 1.49 to 1.41. Not the cause.
- Cost of dropping the contrast: swap AUC of the at-zero distance is 0.92 to 0.97, below LSE-C's 0.97 to 1.00. PJ keeps 0.97 to 0.99 without the gap.

## 4. Categories (names our experiments support)
| Category | Status | Evidence | What would prove it |
|---|---|---|---|
| A. Score statistic: lag contrast acts as an articulation meter | Strong, observational on clips; the score swap is a direct manipulation | Table 1; section 3 | Intervene: temporally smooth English features (or slow motion with fixed alignment) and show LSE-C falls while at-zero distance does not; repeat on StableSyncNet and Synchformer |
| B. Operating point: normalisation fixes only the false-accept tail | Shown (decision-judge thread) | Z judge closes the gap at 1% FA, not at LSE-C >= 3 or 10% FR | Done for SyncNet and StableSyncNet |
| C. Training-language familiarity | Suggestive, confounded | PJ trained en+ja flips the ja gap (-0.32 vs 0.37) but has 2x data; about 40% of the per-window deficit not predicted by articulation (decision-judge); AV-HuBERT swap (other thread) | Matched-size PJ language arms (running) |
| D. Video-side articulation | Real difference in the data (ja lips move less) | Lip speed, motion | Category A shows how it reaches the score; speed edits are confounded by edit artefacts |
| E. Edit artefacts in speed versions | Present | PJ slope -0.71 vs SyncNet-emb +0.62; StableSyncNet drops in both directions | A natural-rate control (same speaker, fast vs slow passages) |
| F. Pipeline and data quirks | Found and fixed | First design build had language-dependent AV offsets; double-processed r1null baseline | Rebuild (in progress elsewhere) |
| G. Network internals | Weak so far | Lower norms for ja, not causal (section 3); erasure of top variance directions (other thread) | Patching the correct-lag vs wrong-lag distances, not norms |

## 5. Next
1. `bk-pj-lsec` (queued) splits padding, offset search and median on the cohort null.
2. Causal test for A: add a temporal smoothing intervention and a motion-matched cross-language subset.
3. Check whether StableSyncNet and Synchformer scores also use a lag contrast, and whether their gap tracks motion the same way.
