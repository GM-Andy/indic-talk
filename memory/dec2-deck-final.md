---
name: dec2-deck-final
description: Final Dec 2 deck exports, voiceover, ablation/compute/accept-rule facts and how to re-export (1 Dec 2026)
metadata:
  type: project
---

Final deck (17 slides) is the Slides artifact https://claude.ai/artifact/FjaUvNSZKHYsuCTL3sJbzG; exports + voiceover in /mnt/project-files/dec2-deck/final/ and submission/dec2 deck/ (commit 9b449ad). Team on cover: Tanmay Mohan, Anahad Singh, Rohan Gupta, Rakshaan Thareja, Divyansh Pincha (Tanmay edited the cover in the artifact; always read the artifact before republishing, it gets page edits). Voiceover uses "we", 6:58 at 150 wpm, complements slides (Tanmay: muted viewer should miss half).

Facts added 1 Dec (all in REPORT on submission/dec2):
- Ablations (3 seeds, Split-B1 clean): no norm 6.0% FRR / 41% 200 ms shifts accepted, L2 4.9 / 44, ArticSync 11.3 / 29; single losses within seed noise; trade-off gone on 6 unseen langs and dev. Model not changed (would be test tuning).
- Synchformer accept rule: argmax==0 rejects 40% real (zero point between classes); argmax within 1 class accepts 81% of 5-frame shifts; p(offset=0) is the only calibratable rule.
- Compute (MIG 1g.24gb, 10 s clip): ArticSync 1.87 TFLOPs, 119 ms, 301M params run, 4.0 GB; Synchformer 11.4 TFLOPs, 475 ms, 232M, 2.4 GB. Training ~3 min/seed from cached features.

Local render gotcha: Source Serif 4 must be in render/fonts/local.css or exports silently fall back to Liberation Serif.

**Why:** Tanmay presents 2 Dec; work otherwise frozen until after.
**How to apply:** re-export with scratchpad export.sh pattern (Playwright page.pdf per slide + pypdf merge; PPTX = 2x PNG per slide + notes). Related: [[articsync-dec2-state]], [[dec2-study-guide]]
