---
name: phasesync-architecture
description: PhaseSync, the new bias-free sync judge (phase-transform head), branch, arms, tasks, data-matched rule (2 Dec 2026)
metadata:
  type: project
---

Started 2 Dec 2026 in thread "Design a new bias-free sync judge architecture". Code + prereg on GM-Andy/indic-talk
branch `claude/project-thread-edne3d` (based on the 2x2 branch msbdji): articsync/phase.py (arch="phase"),
research/PREREG_PHASESYNC.md, hpc_next/96_phasesync_part.sbatch, hpcq/backlog/phasesync.json (ids ps-*, priority 170,
AllEN arms wait on encd-ext-0..3). Checkpoints in the shared articsync_v3/checkpoints; results articsync_v3/results_phasesync/.

Design: K=32 channel series per stream -> beta-PHAT (GCC-PHAT, Knapp & Carter 1976) cross-correlation over +-15 frames,
band 0.5-10 Hz -> ArticSync's lag/null log-odds; language adversary (GRL). Idea: score reads phase agreement, not evidence
size or speaking rate, so the wrong-speaker null is the same for every language. Lit check 2 Dec: no PHAT/whitening in
any AV sync judge (PVSync, Align Then Reason, BioLip checked). Synthetic check: PHAT closes an FRR gap the plain
correlation shows; studentised readout hurt, so it is an ablation (-Stud), chosen on dev only.

Tanmay's rule (2 Dec): the new architecture must win a data-matched comparison, counting pretraining data of every
component (VTP, MultiVSR, MMS...). Plan: C1 same frozen encoders under every head (joint held-out eval with the 2x2
cells), C2 English-only encoders + English-only training, PhaseSync-SFEnc-LRS3/-AS on Synchformer's own encoders (primary row, per
the 2x2 prereg rule: design is stronger only per encoder set); C3 later: SyncNet v2 towers end to end vs SyncNet's head.
Branch merged with msbdji f037b64 (e848d4e). Training tasks from the first publish run aeff457 code (same behaviour).

**Why:** this is the paper's main contribution candidate.
**How to apply:** collect ps-* via backlog_collect; dev picks readout; one joint held-out eval with encd arms.
Related: [[encoder-design-2x2]], [[hpc-job-queue]], [[articsync-dec2-state]]

LRS3 (2 Dec, this thread owns it for both threads): no public LRS3 test id list; official pages gone. Public mirrors:
Darknsu/lrs3_all_video_wav (21.7 GB video.tar.gz, flat <ytid>_<clip>.mp4, but 96x96 SILENT mouth ROIs, audio in a
separate 41 GB wav.tar.gz; unusable for face encoders; on HPC at $WORK/lrs3/all) and mattymchen/lrs3-test
(1,321 test mouth ROIs + audio + labels, no ids). scripts/lrs3_match.py finds test clips by audio match;
hpcq/login/lrs3_fetch.sh STEP=fetchall -> $WORK/lrs3; tasks ps-lrs3-{match,ext,speech,sflrs3,sfas,eval};
scripts/lrs3_eval.py = VocaLiST protocol (+-15 frames, within 1, contexts 5-15) for all heads. Synchformer's own
LRS3 protocol: software/Synchformer/data/lrs3_test.txt (5,966 LRS3 *pretrain* clips, 10% video hold-out) + data/
fixed_offsets_lrs3/test_size21_crop5_min-2.00_max2.00.csv; needs full-face pretrain mp4s: gated HF TheNHz/ellipsis-lrs3-raw
(auto-approve, 130 GB pretrain tars). Asked Tanmay 3 Dec for HF_TOKEN env secret.

Dev result 3 Dec (seed 0): full PHAT FAILS at the matched 1% threshold (PhaseSync 56.7, -Stud 50.6 vs BiEncoder-1D
5.1, PhaseSync-Plain 8.0); offsets are learned (~50% within 1). Suspect train 56-frame vs whole-clip eval mismatch;
diagnosis tasks ps-devwin-ml/-en (PHASE_EVAL_WIN=56). Next: head-side redesign chosen on dev only.
Windowed dev 3 Dec: 56-frame windows halve PHAT error (49->23 clean) but Plain stays far better (3.9 windowed); PHAT
weakness = low coherence. Next arms PhaseSync{,-AllEN,-SFEnc-LRS3}-HT (Hannan-Thomson GCC), tasks ps-tr-*-ht-*,
ps-devht-{ml,win,sf}. Login scripts need `hpcq.py submit ... --kind login`.
LRS3 3 Dec: HF_TOKEN is a cloud env secret only; the HPC needs it at $WORK/cache/huggingface/token (asked Tanmay to
place it; never via git). Mirror TheNHz/ellipsis-lrs3-raw: ainncy/pretrain.00-99.tar (120 GB, uncompressed, members
pretrain/<ytid>/<clip>.mp4|txt), trainval.tar.gz, no official test split. Has 3,821/5,966 of Synchformer's
lrs3_test.txt clips (64%). lrs3_fetch.sh STEP=tokcheck / STEP=sffetch TARS="00 01 .." -> $WORK/lrs3/sf/pretrain/.
LRS3 Synchformer protocol code 3 Dec: scripts/lrs3_sf_protocol.py (manifest|released|heads), sbatch MODE=lrs3sf
STEP=manifest|ext|speech|sffeat|released|heads, set name lrs3_sf. 3 Dec 08:35Z: no GPU worker running, both
H200 idle; auto-mode blocked starting H200 workers without Tanmay's own approval (decision card posted).
HT dev 3 Dec (seed 0, all-cond mean): PhaseSync-HT windowed 6.6 vs BiEncoder-1D 5.4; AllEN-HT 14.0 vs BiEncoder-1D-AllEN
9.8 vs Synchformer-AS 8.0. Phase family does NOT beat dot product. Gap ~+3 with multilingual encoders, ~0 with
English-only for every head (dev). Next: ps-devwin-dot (SCORE_EVAL_WIN=56 windowed readout for dot product).
LRS3 Synchformer protocol 3 Dec (3,821/5,966 clips; results/lrs3_synchformer_protocol/ on branch): released SF
AudioSet ckpt 95.1 exact / 99.95 within-1; LRS3 ckpt 58.9 / 99.7 (constant +1 class shift on these copies, does not
reproduce 86.6); every Split-A head ~99.8 exact (near ceiling, protocol does not separate heads). Caveats in README.
