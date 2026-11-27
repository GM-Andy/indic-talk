# Novelty audit (26 Nov 2026)

## Candidate contribution (reframed)
Short-window audio-visual sync judges confuse synchrony with articulatory salience. On correctly synchronised speech their confidence tracks how much and how visibly the lips move, so languages and speaking styles with less visible articulation (strongest: Japanese) are scored as poorly synced. This is a calibration failure: offset estimation is unaffected. It shrinks with temporal context, and it propagates into talking-head training data through SyncNet-confidence filters. We measure it causally (within-clip speed and motion interventions, viseme-matched windows), across three judges and two datasets, and fix it with a judge whose confidence is invariant to salience but still rejects swapped audio.

## Queries
50 queries in `queries.log` (prefixes syncjudges, multilingual, novelty), including adjacent terms (fairness, calibration, dubbing, data filtering, viseme, McGurk).

## Three closest works and how we differ
1. **DH-FaceVid-1K (arXiv 2410.07151, Sec 2.3).** One sentence: LRW SyncNet "showed significant scoring deviations for non-English speech"; they retrain a SyncNet. No numbers, no validation of the retrained judge. We quantify, explain the mechanism, cover three judges, and validate a fix against swap negatives.
2. **Nayak et al., ICMI 2022.** Audits SyncNet against human judgement; reports lower LSE-C on German dubs than English (from an excerpt; full text unread). Dubbed audio is not in sync, so it cannot separate bias from real asynchrony. We use native, in-sync speech and separate confidence from offset.
3. **TalkVid (arXiv 2508.13618, Table 4).** Generated-video Sync-C falls en > zh > pl. Confounded by generator quality; no analysis. We audit judges on real video.

## Folklore (cannot claim)
- "English-trained SyncNet may be biased on other languages" and "retrain on the target language" are stated in the literature. We cannot claim first discovery of a language effect.
- Longer windows give better sync accuracy is textbook (SyncNet, VocaLiST tables).
- LSE-C correlates weakly with humans (THEval).

## What is new (defensible)
1. The failure is in confidence, not offset, and this is shown per language.
2. Causal evidence that confidence scales with lip-motion rate in every language (within-clip speed interventions), and that viseme-matched windows do or do not close the gap.
3. Window-length dose-response within one architecture, not only across judges.
4. Filter-yield audit: share of each language removed by LSE-C >= 3.
5. A salience-invariant judge or score, validated so it does not raise false accepts on swapped audio.

Re-read Nayak (ICMI 2022) and Oskooei (MDPI 2025) in full before any submission wording.
