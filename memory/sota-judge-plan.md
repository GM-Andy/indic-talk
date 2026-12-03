---
name: sota-judge-plan
description: Plan (1 Dec 2026) for a SOTA multilingual lip-sync judge for Interspeech 2027; deadline, design, gates, open decisions
metadata:
  type: project
---

Plan doc (Claude Doc): https://claude.ai/artifact/HpL8Fcu2ZePfjB5RwK9zWD. Plan only, no runs yet (as of 1 Dec 2026).

- Interspeech 2027 paper deadline looks like 9 Feb 2027 (update 16 Feb), NOT March; secondhand (OpenCurious, LINGUIST List), confirm on official site. Standards: prereg by 15 Dec, results frozen 12 Jan.
- Design: option C = frozen multilingual encoders -> stems -> correlation volume (time x delay, +-2 s, 20 ms) -> transformer over time -> offset, wrong-speaker, score. Rival B = cross-attention on raw features. D = language-adversarial ablation.
- Go/no-go 20 Dec on dev decides SOTA paper vs analysis paper.
- VGGSound-Sparse is out of scope (not talking faces); SOTA claim = LRS3 offset acc (released Synchformer 86.6 exact / 99.6 +-1 class) + multilingual sets.
- LRS3 official downloads are gone (Oxford/KAIST pages); only a gated unofficial HF mirror.
- Closest new work: Align Then Reason (Netflix, arXiv 2610.00825), PVSync (2610.09223). Neither measures language bias of sync judges.
- Tanmay approved all four on 1 Dec: Interspeech 9 Feb with 20 Dec go/no-go; Split-B2 split (1/3 confirm ArticSync, 2/3 sealed, grow with more bucket-3 speakers); unofficial LRS3 HF mirror, Tanmay files FakeAVCeleb form; ~300 H200-h.
- Work FROZEN until the coordinator says so after the 2 Dec talk: no runs, downloads or B2 unsealing before then.

**Why:** later threads that run the plan need the deadline, design and gates.
**How to apply:** check the doc for Tanmay's decisions before queueing phase 0. Related: [[articsync-dec2-state]], [[indic-talk-project-state]]
