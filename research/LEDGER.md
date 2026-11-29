# Ledger: parameter changes, withdrawn claims, closed directions

This is the one canonical ledger for the lip-sync judge paper. Every change to a preregistered metric,
threshold, seed, hyperparameter, data split, `CLAUDE.md` rule or memory rule goes here, with date, reason
and where it came from. So does every withdrawn claim and every closed direction. Append new rows at the
bottom of each table; never delete a row (strike it through and add a row instead).

Status words: `adopted` (in force), `proposed` (waiting for the owner), `withdrawn`, `closed`.

## A. Withdrawn or narrowed claims

| Date | Claim as first stated | Status now | Why | Source |
|---|---|---|---|---|
| 26 Nov | Hindi is penalised | withdrawn | Viva 2: content artefact (voice-over clips); does not replicate outside MultiTalk | viva2/REPORT.md, D2_RESULTS.md |
| 27 Nov | H1/H2: speeding Japanese to English pace removes 45% of the excess rejection | withdrawn | r1null baseline is double-processed, so the speed edit was compared with an unmatched null | research/swarm/redteam_verdict.md |
| 27 Nov | Judges prefer more lip speed | narrowed | Fast side is flat in processing-matched ladders; claim is "penalise slow speech" | redteam_verdict.md |
| 27 Nov | Erasure removes "motion" directions (32% cut) | narrowed | motion_4 directions coincide with the top-4 embedding PCs; the motion part orthogonal to PCs does nothing | course/results/course_erase2 |
| 28 Nov | S5b: the AV-HuBERT visual front end carries the language prior | withdrawn | Stitching test confounded by information loss | research/swarm/internals/RESULTS_SWEEP.md |
| 28 Nov 09:10 | Lag-contrast "articulation meter" explains the gap | withdrawn | English TalkVid clips have more native AV offsets (34% vs 22% off zero), so fixed-lag scores looked falsely fair; at the correct lag the ja deficit is present | research/judge/RESULTS_TV577.md |
| 28 Nov 09:10 | PJ cohort normalisation closes the gap | withdrawn | Same offset confound | as above |
| 28 Nov | Synchformer-AudioSet erasable direction is a language mechanism | withdrawn | Clip-static, transfers to ko and zh but not hi; read as appearance or recording-domain confound | RESULTS_SWEEP.md (S7) |
| 28 Nov | Clean-clip score gaps are decision-level harm | narrowed | At 5% FA no clean-clip gap is a significant decision harm; harm appears under degradation | redteam_verdict.md, RESULTS_SWEEP.md |
| 28 Nov | Speech rate en 8.8 words/s | withdrawn | Implausible; Japanese phones read as Mandarin; rerun with fixed 09_phonetic | PREREG.md addendum |
| 28 Nov | All TalkVid 577 and VB2 split A results | labelled discovery | No verified in-sync truth, no confirmatory gate passed | research/audit/METHODOLOGY_AUDIT.md |
| 28 Nov | Plain en+ja SyncNet fine-tune works on clean clips (gap 1.02 to 0.70 SD) | narrowed | at 1% English FAR all 12 size-matched fine-tunes have higher FRR than stock SyncNet v2 in every language (ja clean 0.23 vs 0.18); the SD gap result does not carry over to filter FRR | research/fix/RESULTS_DEV_28NOV.md |
| 28 Nov | Degradation penalty runs through a linear articulation axis (SyncNet v2) | withdrawn | S8/S8b: no erase (lang, rate, amp, artic, any layer) cuts the ja excess false rejects; every CI and margin over controls includes 0; no articulation erase passes on r050 | RESULTS_SWEEP.md on claude/project-thread-2e0stw |

## B. Closed directions (do not requeue without a new prereg and the owner's OK)

| Date | Direction | Where it goes | Why | Source |
|---|---|---|---|---|
| 28 Nov | Lag-contrast story | dropped | withdrawn claim A6 | NARRATIVE.md s5 |
| 28 Nov | Cohort-Z as a standalone fix | baseline only | Fixes the 1% FA tail (ja 15% to 5%) but not LSE-C >= 3 or 10%-English FR; ties a FairCal-style baseline | research/swarm/decision_judge/RESULTS.md |
| 28 Nov | Mouth-amplitude warps | dropped | k = 1.4 gives only 1.11x opening; k000 damping -0.11 SD; weak handle | START_HERE (old) s2, redteam_verdict.md |
| 28 Nov | LEACE / linear erasure as a fix | appendix | Best erase removes 14% for SyncNet; AudioSet erase is a confound | RESULTS_SWEEP.md |
| 28 Nov | Hindi bias | appendix | does not replicate | D2_RESULTS.md |
| 28 Nov | EASJ video-only sequential abstention | negative result, appendix | abstain 0 to 2%, ja hard FR stays 15% | PREREG_EASJ.md, RESULTS.md |
| 28 Nov | PonderNet halting judge | appendix | Fair at fixed FAR but ja swap AUC 0.994 to 0.96; one seed accepts 30% ja swaps | course/results/course_decide |
| 28 Nov | Decision-model LLMs as judges | dropped | No audio or video input | /mnt/project-files/decision_models/VERDICT.md |
| 28 Nov | Cross-dubbing with LatentSync (bk-crossdub) | closed (owner approved 28 Nov) | Generator trained with StableSyncNet loss and English-heavy; cannot separate speech from generator under-articulation | PREREG_CROSSDUB.md, QUEUE_TRIAGE.md |
| 28 Nov | Low-rank visual bottleneck as a fix (AV-HuBERT stitch rank sweep, S5c) | closed | Ran before triage. Gap cut grows only as sync is destroyed: pc4 cuts 51% but ja FRR at 5% FA rises 2.5% to 9.3% | RESULTS_SWEEP.md (S5c) |
| 28 Nov | StableSyncNet linear erasure (internals sweep) | closed | Fails S1: raw gap 0.68 SD (0.44 to 1.00), FRR@5%FA excess n.s., no erase beats the PC1 control (lang margin -0.05). Internals verdict uniform over 4 judges: gap is spread through the sync code | RESULTS_SWEEP.md |
| 28 Nov | PJ (predictive judge) | on kill gate | Moves to appendix unless offset-searched PJ beats size-matched multilingual SyncNet on pooled FRR at 1% FAR and ja gap on VB2 dev | NARRATIVE.md s4.5 |
| 28 Nov 14:00 | PJ gate, first half | recorded | With offset search PJ is far more accurate than stock SyncNet (FRR at 1% FAR 3.8% vs 28.6%, AUC 0.992) but equally biased (ja gap 0.84 vs 0.87 SD): bias follows training data, not architecture. Comparison with the size-matched en+ja SyncNet fine-tune (results/course_ft_mt) still to run; size-matched PJ arms requeued (backlog-publish-cmee1) after they failed on an env-value check | research/judge/BIAS_TAXONOMY.md s3b |
| 28 Nov | Wav2Lip expert in main benchmark table | removed to appendix (owner approved 28 Nov) | AUC 0.608 is our crop/window pipeline, not the model; no deliverable depends on it | research/benchmark/RESULTS.md |
| 28 Nov | Evidence-dose-augmented fine-tune (PREREG_SELECTIVE Part B) | killed by prereg rule | EDA-H1 failed: ja held-out FRR +0.7 points (CI -0.1 to +1.5), needed -5; EDA-H3 failed | research/fix/RESULTS_DEV_28NOV.md |
| 28 Nov | Linear concept erasure as an explanation of the dose penalty (SyncNet) | dropped for SyncNet; Synchformer and StableSyncNet dose sweeps still running | S8/S8b null on every erase | RESULTS_SWEEP.md on claude/project-thread-2e0stw |

## C. Parameter and rule changes

| Date | What changed | From | To | Status | Why | Source |
|---|---|---|---|---|---|---|
| 29 Nov | New dev prereg PREREG_LAGJUDGE.md (learned head on frozen en+ja AV-HuBERT) | none | 9 arms x 3 seeds on FactorSync dev pairs | queued | Owner asked 29 Nov 09:37 UTC for a judge that beats English AV-HuBERT for the 2 Dec talk; discovery only | research/syncjudge/PREREG_LAGJUDGE.md |
| 26 Nov | Synchformer acceptance score | p at class 08_judges calls true | p at zero-point-corrected class (+5 frames, p_corr); for D2 max(p0, p+5) | adopted | Synchformer predicts +0.2 s late on our inputs | 54_design_core.py, d2-error-rates memory |
| 27 Nov | Design build of TalkVid and MultiTalk | design_versions | design_versions_v2 | adopted | First build was 2 to 10 frames misaligned, language-dependently | hpc-queue 27be4a2 |
| 27 Nov | Worker slice capacity | nvidia-smi memory.total (whole card) | nvidia-smi -L slice size; OOM auto-requeue at 1.5x | adopted | Packing bug caused e2e, obj, course OOMs | hpcq/worker.py (g8um1q) |
| 27 Nov | Slices held | up to 8 | 5 (leave 2x24 GB + 1x48 GB free) | adopted | owner request 23:20 UTC | hpc-slices-packing memory |
| 28 Nov 10:36 | Core-judge scoring | stock | FAST_JUDGES=1 (Synchformer visual cache), gpu_gb 4; FAST_SYNCNET off | adopted | 2.9x Synchformer, identical scores; fast SyncNet off by 5e-4 | speedup/README.md |
| 28 Nov 10:36 | Course SyncNet fine-tunes | course/train_fix.py | speedup/train_fix_fast.py, gpu_gb 8 | adopted | 1.5x, same val loss | speedup/README.md |
| 28 Nov | Clean-clip between-speaker gaps | current dev sets | 600 new speakers per language (en, ja, ko, zh) | adopted | Power: 2 to 8 point gaps need 500+ speakers/lang | METHODOLOGY_AUDIT.md s11 |
| 28 Nov | Freeze dates | tables 29 Nov, freeze 6 Dec | paired claims freeze 6 Dec; between-speaker gaps freeze early Jan | adopted | owner decision with the audit | methodology-audit memory |
| 28 Nov | Primary sync score for every judge | fixed lag | offset-invariant: max over +-3 frames | adopted in PREREG_SELECTIVE; elsewhere proposed | ~1/3 of clips have native offsets >= 2 frames | METHODOLOGY_AUDIT.md |
| 28 Nov | Negatives | 1 to 3 swaps per clip | 20 swap donors per clip + hard shifts | adopted in PREREG_SELECTIVE; elsewhere proposed | 1% FA cutoff rests on too few negatives | METHODOLOGY_AUDIT.md |
| 28 Nov | CLAUDE.md compute rule | "rtx 1g.24gb slices. Never the H200." | H200 allowed for bottleneck jobs; owner approval per job stays | adopted (owner approved 28 Nov) | Rule contradicted the project instructions; packed fine-tunes are faster on H200 | this PR |
| 28 Nov | MultiTalk replication CIs | clustered on video_id | clustered on channel_id | adopted (owner approved 28 Nov) | Same uploader across videos | expert review 28 Nov |

| 28 Nov 14:45 | Fix design | none | research/fix/PREREG_SELECTIVE.md frozen | adopted | owner approved | this file |
| 28 Nov 14:45 | Queue | QUEUE_TRIAGE keep/cancel list | 6 queued tasks moved to external (backlog-publish-cmee3); judges6-c left running (had run 7 h on an H200 when the cancel was sent) | adopted | owner approved | QUEUE_TRIAGE.md |

| 28 Nov 15:20 | PREREG_SELECTIVE B2 crf augmentation | precomputed variants | online libx264 re-encode of each 20-frame segment (ffmpeg pipe) | adopted | same codec and crf values; avoids a precompute job. First frame of a segment is an I-frame, unlike a full-clip encode | research/fix/eda_train.py |
| 28 Nov 15:20 | PREREG_SELECTIVE B2 slow augmentation | RIFE + atempo, precomputed, plus a 1.0x twin | online linear frame blending + ffmpeg atempo; 1.0x twin drawn as one of {0.8, 0.7, 1.0} | adopted | test ladders use RIFE, so the training pipeline differs from the test pipeline (stricter held-out test). 1.0x twin verified: video identical, MFCC corr 0.9999 | eda_train.py |
| 28 Nov 15:20 | PREREG_SELECTIVE A2 "English train" vs "calibration" | not specified | English calib == 1 speakers split 50/50 by md5(speaker) into train (fits g, T0, competence, typicality) and cal (conformal) | adopted | prereg named both sets without saying how to form them | research/fix/xwc_judge.py |
| 28 Nov 15:20 | PREREG_SELECTIVE A smoke | 100 clips | TalkVid 604 with 2 evidence bins, labelled pipeline check, no numbers reported | adopted | TalkVid alone has about 60 English calibration clips, too few for 6 bins at n >= 19; the dev run pools English calibration from TalkVid, MultiTalk v2 and VB2 split A | xwc_judge.py --smoke 1 |

| 28 Nov 15:50 | PREREG_SELECTIVE A2 English train set (dev run) | English calib == 1 half | up to 400 MultiTalk fine-tune tracks, one per speaker, minus dev speakers; all English dev calib == 1 speakers are calibration | adopted | dev English calibration is too small to split again (about 15 positives per bin) | hpc_next/71_xwc.sbatch |
| 28 Nov 15:50 | Dev calibration halves for Parts A and B | TalkVid calib column | calib = md5("cal:" + dataset:speaker) even, on the design dev split only | adopted | one rule for all three datasets; design test split never read | 71_xwc.sbatch, 72_eda_eval.sbatch |
| 28 Nov 15:50 | PREREG_SELECTIVE B3 test conditions | fps 8, crf 40, slow 0.62/0.5, mouth occlusion, forehead | as planned for all datasets, except slow (r062, r050, null r099) on TalkVid only, where RIFE ladders exist; TalkVid clean = original versions build | adopted | no RIFE ladder for MultiTalk or VB2 dev | 72_eda_eval.sbatch |
| 28 Nov 18:50 | PREREG_SELECTIVE addendum A1 (owner approved 16:38 UTC) | FactorSync discovery runs only (antigravity/factorsync-dec2) | frozen-backbone FactorSync head (LR_BACKBONE=0), en+ja, aug vs NO_AUG, seeds 0 to 4, 2000 steps; compared against delta_cos and stock SyncNet per research/fix/PREREG_SELECTIVE_ADDENDUM_A1.md | adopted, 10 tasks queued (backlog-publish-fsa1) | tests whether the FactorSync gain survives without fine-tuning the backbone | branch claude/fs-frozen-addendum b9e0049, hpc_next/81_factorsync_train.sbatch, hpcq/backlog/factorsync_a1.json |
| 28 Nov 20:10 | Part A analysis comparator and bootstrap size | routed vs g, B = 2000 | routed also reported against comparator (i) raw LSE-C as the prereg names it (0.704); B = 1000 (Part A) and 300 (Part B) for this discovery read; rerun at 2000 before any claim | not a metric change, both reported | runtime on the cloud box | research/fix/RESULTS_DEV_28NOV.md |
| 28 Nov 20:40 | Dose-harm reporting view for SyncNet | clean-English 10th-percentile threshold | 5% FA on clean English swaps | adopted | the 10th-percentile view is ill-posed for SyncNet (ja clean FRR already 66% there) | RESULTS_SWEEP.md on claude/project-thread-2e0stw |

## D. Disclosures for the paper

| Date | Item | Source |
|---|---|---|
| 27 Nov | Test split of the StableSyncNet fine-tune pairs was computed once by accident (output deleted, unused) | ft-pair-status memory |
| 28 Nov | VividHead was used in exploratory runs on branch exp/phasesync-talkvid-vividhead (460 clips, 7 languages). It is no longer an untouched held-out set for those judges | that branch, commit e2d5334 |
