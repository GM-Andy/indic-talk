---
name: encoder-design-2x2
description: Encoder-vs-design controlled experiment (prof feedback 2 Dec 2026): branch, arms, HPC tasks, decision rule
metadata:
  type: project
  modified: 2026-12-02T16:51:40.169Z
---

Started 2 Dec 2026 after the professor's criticism that ArticSync's low bias may come from big multilingual encoders.
Code + prereg on GM-Andy/indic-talk branch `claude/project-thread-msbdji` (based on archive tag of bqjhb9, which has hpcq/):
research/PREREG_ENCODER_DESIGN.md, scripts/extract_speech.py (English speech feats w2v2en = torchaudio
WAV2VEC2_ASR_LARGE_LV60K_960H, hubert_en = HUBERT_ASR_LARGE, layer 15, into articsync_v3/feats_speech/<enc>/<set>/),
scripts/train_sfhead.py + articsync/sfhead.py (Synchformer GlobalTransformer port, W=50, 31 offset classes),
arms BiEncoder-1D-SpEN/-AllEN/-AllEN-HuBERT, SF-ML/SF-AllEN(-HuBERT); tasks hpcq/backlog/encdesign.json,
part script hpc_next/95_encdesign_part.sbatch; H200 worker worker-h200-encd1.

Cells: {ArticSync head, Synchformer head} x {multilingual MultiVSR+MMS, English VTP+w2v2en}. Primary outcome:
non-English minus English FRR on Split-B1 clean; effect matters if CI excludes 0 and >= 3 pts. SF lr chosen on dev only.
Second wave built (f037b64): scripts/extract_synchformer_feats.py -> articsync_v3/feats_sf/{sf_lrs3,sf_as}/ (native layout, 768-d), arms BiEncoder-1D-SFEnc-{LRS3,AS}, SF-SFEnc-{LRS3,AS}; cfg key feats.
Tanmay rule (2 Dec): "our architecture is stronger" only with pretraining data matched per encoder set (primary: Synchformer's own encoders).
Bilingual: test_bilingual_a.csv = bil1/bil2 speakers in buckets 0/2 (never trained), built by scripts/build_bilingual_a.py; evaluate holdout scores bilingual_b1 + bilingual_a; LID filter at analysis. More downloads need VoxBlink2 meta (lost; Drive range trick).
PhaseSync thread (new architecture) builds on this branch; one joint paired held-out eval after both fix dev choices; tell it when SF lr selection is done.
Verified: MultiVSR trains on frozen VTP features (Prajwal et al. ICASSP 2025, sec IV).

Professor comparison (Tanmay 2 Dec 21:28, due ~10:00 UTC 3 Dec): ladder on the same multilingual encoders, tasks hpcq/backlog/encprof.json (CPU workers, priority 245-265): SN-ML (SyncNet-style head), SF-ML, SF-ML+LO (same weights, our log-odds), SF-ML-Obj (SF head + our clip-level objective), vs BiEncoder-1D. Analysis: scripts/analyze_ladder.py on clip_scores in results_encdesign/prof_prelim_<ds>. All SF/SN lrs now chosen by Split-A val loss (prereg amendment). Prelim = seeds 0-1, v_null, EN-only wrong-speaker pairs; B1 + six-language looked at once for this ladder.
Tanmay's bar (2 Dec): beat Synchformer fairly on pooled FRR and language bias, tie or beat on other (ideally its own published) benchmarks. PhaseSync thread does LRS3 (branch claude/project-thread-edne3d).
3 Dec first prelim (B1 clean, seeds 0-1): ArticSync FRR 10.9, G 3.9; SN-ML 18.8, G 10.3; SF heads ~90% FRR = artifact: heads trained on slices of one precomputed feature sequence learn a position shortcut (scripts/debug_sfhead.py). Fix: shift-then-encode training (scripts/extract_shifted_train.py -> feats_shift/mms, arms *-WS, tasks hpcq/backlog/encprof_ws.json, RES prof_prelim2). H200 worker runs them; report via login hpcq/login/ladder_report.sh (RES=...).
3 Dec prof doc done (https://claude.ai/artifact/8k8Q8bVW7vhSvjyE3XTbo7, results committed 5728213 results/encoder_design/): objective = main design effect (~85-91 pts FRR), architecture helps on six-lang (FRR -11.8, G -13.8) but ties on B1, our scoring rule = null (drop claim), encoders also matter. Caveat: ArticSync itself not yet trained shift-then-encode. Next: seed 2, degraded video, ArticSync-WS, English-encoder cells, external benchmarks.
3 Dec later: 96% FRR of the Synchformer head with its own objective is real, not a pipeline bug: trained only on right-speaker shifts, it predicts offset 0 for wrong speakers as often as for true clips (scripts/debug_sf_scores.py); encoding-pass shortcut and missing stage-1 contrastive (arm SF-ML-WS2) both ruled out. It is the best 200 ms shift detector in-domain (B1 sh5 FRR 16% vs ArticSync 78%: our weakness). Clean recipe = RES prof_prelim3 (all WS windows from one encoding pass, mms_0): ArticSync beats SF head+our objective by 4.8 (B1) / 5.6 (6-lang) FRR pts, G -7.7 on 6-lang. Doc rewritten (same artifact). Synchformer-own-encoder wave unblocked (removed encd-bil-man dep). H200 workers exit after IDLE_MIN idle: resubmit when backlog stalls.
**Why:** this is the experiment that decides the paper's contribution claim.
**How to apply:** collect via backlog_collect; next steps in the thread "Test whether encoders or design remove bias".
Related: [[articsync-dec2-state]], [[hpc-job-queue]]
