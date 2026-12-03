---
name: extra-sync-judges
description: Six extra lip-sync judges (Wav2Lip expert, Synchformer AudioSet, AV-HuBERT en/vox/ja/large) prereg, code, HPC weight paths (26 Nov 2026)
metadata:
  type: project
  modified: 2026-11-26T17:21:12.743Z
---

26 Nov 2026: Tanmay asked for results on modern judges beyond SyncNet. Branch `claude/project-thread-t11g1y` of GM-Andy/indic-talk (stacked on PR #5 branch `claude/project-thread-jl5vpc`) has `hpc_next/PREREG_JUDGES.md`, `judges_extra.py`, `20_more_judges.{py,sbatch}`, `21_judges_extra_analyse.py`, `hpcq/login/judges_setup.sh`.

Judges: wav2lip_expert, synchformer_as (ckpt 24-01-04T16-39-21, MMAudio DeSync), avh_large_vsr (AVS_u, Yaman 2024), and an AV-HuBERT Base training-language trio: avh_base_en (LRS3), avh_base_vox, avh_base_ja (ReazonSpeech/enactic japanese-avhubert-base, Apache 2.0). VocaLiST dropped: its Google Drive weight folder is empty.

Weights on `hpc` account: /scratch/tanmay.mohan.ug24/indicsync_v2/software/judges (hf/, raw/, pylib/ with transformers 4.53.3 via PYTHONPATH only; shared venv untouched). Setup job judges-setup-1 passed. Jobs (rtx, --gres gpu:1): smoke-2 passed with NSHARDS=3; full-1 OOMed with NSHARDS=6 (24 GB slice), so use NSHARDS=3 (full-2, 27 Nov). `20_more_judges_h200.sbatch` is the H200 variant if rtx stays full. Jobs read versions from /scratch/rohan.gupta.ug24/indicsync_v2/versions via VERSIONS_DIR.

Gotchas: fairseq AV-HuBERT ckpts convert without fairseq (stub unpickler); ReazonSpeech modeling imports deepspeed so trust_remote_code fails, load it as a package instead; Wav2Lip audio.py breaks on librosa 0.10 (ported mel in judges_extra). $HOME on hpc is over quota: set MPLCONFIGDIR/HF_HOME/XDG_CACHE_HOME to scratch.

**Why:** later threads otherwise redo the survey and the weight setup.
**How to apply:** score with 20_more_judges.sbatch, analyse with 21_judges_extra_analyse.py. Related: [[indic-talk-project-state]], [[hpc-job-queue]]

27 Nov 2026 results (PR #13 merged): full run judges-extra-full-2 done; stats in hpc_next/results_hpc/JUDGES_EXTRA.md. J1: AV-HuBERT Large Japanese excess +23.5 pts, Wav2Lip and Synchformer AS no penalty (H5 window account failed). J2: Japanese AV-HuBERT Base minus English = +1.04 SD (CI 0.78 to 1.33), holds with ROI swap; Vox model equals English. J3 not positive for all judges.
