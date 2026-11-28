# Project: sync judges measure evidence, not only synchrony

Target venue: Interspeech 2027 (draft 21 Dec, submission end of January 2027).
Protocol: tanmayBeginsJourney/autoresearch-lab (stages, cards, prereg, red-team). researchctl does not run
from the cloud; the hpc-queue workflow replaces it.

## Stage
6 experiment loop (exploratory) on dev, with the fix stage reopened. Literature done (140 cards, novelty audit
in research/lit/novelty.md). Gates: confirmatory pass only after PREREG_CONFIRMATORY.md and the owner's go.

## Problem, current understanding, next steps
See `START_HERE.md` (status, decisions, open items) and `research/lit/NARRATIVE.md` (argument and kill rules).
Withdrawn claims and parameter changes: `research/LEDGER.md`.

## Open questions
1. Does an evidence-conditioned three-way judge route unfamiliar and low-evidence in-sync clips to abstain
   without letting swaps through? (PREREG_SELECTIVE Part A)
2. Does dose-augmented multilingual training cut degraded-clip false rejects beyond plain multilingual
   training? (Part B)
3. Does PJ pass its kill gate?

## Last two weeks
21 to 26 Nov: 577-clip causal study, MultiTalk and VB2 replications, 11-judge tables.
27 Nov: dose ladders, training-language swaps, EASJ (failed), course fine-tunes and erasure.
28 Nov: lag-contrast withdrawn (offset confound), internals sweep, benchmark, lit sweep, methodology audit,
throughput switch, branch consolidation, fix prereg draft.
