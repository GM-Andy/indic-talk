# START HERE (state as of 28 Nov 2026)

Single source of truth for status. The paper's argument lives in `research/lit/NARRATIVE.md`; every withdrawn
claim, closed direction and parameter change lives in `research/LEDGER.md`. If another file disagrees with these
three, these win. Old status: `archive/2026-11-28_superseded/START_HERE_26NOV.md` (do not take numbers from it).

## 1. The paper in one sentence
Sync judges measure evidence, not only synchrony: their confidence also reflects how much visible, familiar lip
evidence a clip carries, so a fixed threshold rejects in-sync slow, degraded and unfamiliar-language speech. We
show the cause with interventions, measure the harm as filters, and fix it by adding evidence (multilingual,
dose-augmented training) and by letting the judge say "not enough evidence".

## 2. The five deliverables (NARRATIVE s4) and where each stands

| # | Deliverable | Status (all dev, discovery) | Source |
|---|---|---|---|
| 1 | Evidence-dose ladders: slow speed, fps, crf, mouth occlusion vs forehead control; FRR rises while swap AUC holds | Done on TalkVid 604 (11 judges) and VB2 578 (3 + 8 judges). Harm only for non-training languages under moderate degradation; forehead null; slow speech penalised, fast flat. Independent SyncNet replication (S8, 5% FA): ja excess FRR r050 +17.0 [7.6, 27.4], crf40 +26.4, occ75 +27.2, fps8 +7.6; swap AUC holds for slow, crf34, fps8 | research/swarm/redteam_verdict.md, RESULTS_SWEEP.md (claude/project-thread-2e0stw) |
| 2 | Training-language swaps | AV-HuBERT en vs ja moves the en-ja gap +2.7 SD (TalkVid), +3.3 SD (VB2-A). Size-matched SyncNet en vs en+ja (3 seeds each): ja clean FRR -14 points (CI -19 to -10), but both above stock | redteam_verdict.md, results/course_ft_mt |
| 3 | Judge-as-filter benchmark + yield audit | FRR at 1% FAR pooled: AV-HuBERT base en 5.2%, SyncNet 8.8, Synchformer 12.1, StableSyncNet 26.2. D2: ja FRR gap +14 (SyncNet), +13 (Synchformer) in 3 datasets | research/benchmark/RESULTS.md, research/backlog/results/d2/ |
| 4 | Native AV offsets confound fixed-lag judges | About 1/3 of "in-sync" clips are >= 2 frames off; English TalkVid more than Japanese (34% vs 22%) | research/judge/RESULTS_TV577.md |
| 5 | Fix | Dev results in. Three-way judge XWC-M passes SJ-H1 to H3 (ja hard FRR 0.7%, swap FA <= 0.2%) but ja abstains twice as often as en, so filter yield gap stays. Dose-augmented fine-tune killed (EDA-H1 fail); all fine-tunes lose to stock SyncNet at 1% FAR. SJ-H4/H5 open | research/fix/RESULTS_DEV_28NOV.md |

Nothing is confirmatory yet (`research/audit/METHODOLOGY_AUDIT.md`). Confirmatory pass on VoxBlink2 split B
happens once, after `PREREG_CONFIRMATORY.md` is frozen and the owner says go. VividHead was used in exploratory
work on branch exp/phasesync-talkvid-vividhead (LEDGER D), so it is no longer a clean held-out set for those judges.

## 3. Decisions in force
- Clean-clip between-speaker gaps: 600 new speakers per language (en, ja, ko, zh); collection runs in the audit
  thread. Paired claims freeze 6 Dec; between-speaker gaps freeze early January. Paper due end of January 2027.
- 2 Dec course talk: paired experiments at current scale only.
- Scoring: FAST_JUDGES=1 for the three core judges (gpu_gb 4); FAST_SYNCNET off; SyncNet fine-tunes via
  speedup/train_fix_fast.py (gpu_gb 8).
- Synchformer score: zero-point-corrected class (+5 frames). Design data: design_versions_v2 only.
- Hold at most 5 RTX slices; leave 2 x 24 GB + 1 x 48 GB free for others.

## 4. Open items before the confirmatory prereg (expert review, 28 Nov)
1. Size-matched training-language arms (en, ja, en+ja, matched clips, 3 seeds) scored on clean clips AND on the
   dose ladders.
2. PJ kill gate: offset-searched PJ vs size-matched multilingual SyncNet (bk-pj-score-search).
3. Selective judge and EDA fine-tune per PREREG_SELECTIVE.md, after approval.
4. Wav2Lip expert: remove from the main benchmark table with the logged reason (LEDGER B), unless fixed cheaply.
5. MultiTalk replication CIs clustered on channel_id; confirm every dev number uses design_versions_v2.
6. 150-clip blinded human verification pack (TalkVid and VB2 accepted, rejected, natively off-zero), for
   Cohen's kappa. Clip IDs and a local player only; no videos in git.
7. Then write `PREREG_CONFIRMATORY.md` and stop for the owner's go.

## 5. Compute
Plaksha HPC through the queue (`hpcq/README.md`), Kaggle (2 GPU sessions), Colab (one L4). RTX slices by default.
H200 for jobs where it is the bottleneck fix (packed multi-seed fine-tunes, dose-ladder scoring sweeps,
AV-HuBERT sweeps); each H200 job still needs the owner's approval. Queue triage: `research/QUEUE_TRIAGE.md`.

## 6. Where things are
- Narrative, novelty, cards: research/lit/ (NARRATIVE.md, novelty.md, INDEX.md, cards/)
- Audit and pre-flight checklist: research/audit/METHODOLOGY_AUDIT.md
- Dose and red-team: research/swarm/ (redteam_verdict.md is the current verdict)
- Benchmark: research/benchmark/; D2 error rates: research/backlog/results/d2/
- Predictive judge: research/judge/; EASJ: research/swarm/decision_judge/; internals: research/swarm/internals/
- Course fix: course/ and results/course_*; speedup: speedup/
- Journal (append only): research/journal.md
