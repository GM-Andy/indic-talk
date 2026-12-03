---
name: dec2-study-guide
description: Where the Dec 2 Q&A study guide for ArticSync lives and what must stay in sync with it (1 Dec 2026)
metadata:
  type: project
  modified: 2026-12-01T11:53:21.417Z
---

Study guide artifact for Tanmay's Dec 2 DL course Q&A: https://claude.ai/artifact/2kkR6axuU4i1Hz8hUycPkr (copy at /mnt/project-files/study-guide/articsync_study_guide.html). Built from submission/dec2 (GM-Andy/indic-talk). Beginner-first: basics, baselines (SyncNet, AV-HuBERT, Synchformer), metrics, data, ArticSync parts and losses, ablations, results, 104-question bank.

Facts confirmed from code on 1 Dec 2026 and fixed in REPORT (da250d6): training pixel aug (low_evidence_pixel_aug) includes blur, frame holds and a 45-80% mouth-box grey patch, so only H.264 compression is truly unseen; "VTP" is the English-trained 512-d front end inside MultiVSR, not a separate model. Baselines held-out are scored with shift_aware (best |d|>=4 minus best |d|<=2), Synchformer by p(zero). Training uses delta_in/out 1/3, scoring 2/4.

**Why:** examiners will feed the repo to ChatGPT; the guide must match REPORT and the deck.
**How to apply:** when REPORT or the deck changes (loss/normalisation ablations added 1 Dec: no-norm 6.0% FRR but 41% shifts accepted; kept design, choice made on tuning sets), update the guide by republishing the same file path or the artifact URL. Related: [[articsync-dec2-state]], [[course-presentation]]
