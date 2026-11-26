# Project: sync judges confuse synchrony with articulatory salience

Target venue: Interspeech 2027 (main track); stretch: ICASSP/ACL-speech-track style analysis + method paper.
Protocol: tanmayBeginsJourney/autoresearch-lab (stages, cards, prereg, red-team). `researchctl` is not installed; the same artifacts live here by hand.

## Stage
2 literature review done (22 cards, 7 full, novelty audit). Now 3 reproduce.

## Problem
Lip-sync judges (SyncNet LSE-C, StableSyncNet, Synchformer) filter and evaluate talking-head data. On in-sync Japanese speech SyncNet gives low confidence (66% below the 10%-English cutoff in the lost 577-clip run). Claim to test: confidence measures lip-motion salience, not just synchrony, so it penalises low-salience languages and styles. See `lit/novelty.md` for what is and is not new.

## Current understanding (from 577-clip run, unverified on this account)
- Gap is in confidence, not offset. Gap shrinks with judge window (1.47, 0.70, 0.19 SD).
- Speeding clips raises confidence in every language; speeding Japanese removes ~45% of its excess rejection.
- Japanese does not speak slower (word rate).
- Japanese phonetic shares from `09_phonetic` are invalid (uroman reads kanji as Mandarin).

## Open questions
1. Do viseme-matched windows close the gap? (`PREREG_VISEME.md`)
2. Within Synchformer, does shortening the window reopen the gap? (other thread)
3. Does it replicate on MultiTalk?
4. Is the residual from English training (fine-tune test)?
5. Fix: salience-invariant confidence that still rejects swapped audio.

## Next steps
1. Rebuild env and clips on this account; reproduce the headline (`repro/headline/`).
2. Viseme smoke (3 clips), then full.
3. Synchformer zero-point check vs `example.py`; window sweep.
4. MultiTalk replication. 5. Fine-tune test (h200). 6. Architecture.

## Last two weeks
26 Nov: env rebuild on scratch (home over quota), lit review with 3 reader agents.
