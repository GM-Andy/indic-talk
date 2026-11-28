# IndicSync: START HERE (state as of 26 Nov 2026)

This is the single source of truth. If any other file disagrees with this one, this one wins.
Older planning files were moved to `archive/` on 26 Nov because their numbers and plans are out of date.

## 1. The research question
Lip-sync "judges" (SyncNet and successors) are used to filter talking-head training data (LatentSync keeps a clip only if SyncNet confidence LSE-C ≥ 3). They reject good Japanese clips far more often than English ones. **Why, and how do we fix it?** Goal: a paper-quality causal answer, vetted by senior professors.

History in one line: Viva 1 asked whether SyncNet unfairly rejects Hindi. Viva 2 (`viva2/REPORT.md`) showed the Hindi gap was a content artefact (voice-over clips), and that the real disparity is **Japanese**. Since 13 Nov we have been testing whether Japanese "slow / small lip motion" causes it.

## 2. What we know (577-clip HPC run, 16 to 21 Nov; full slides in `docs/CAUSAL_STUDY_DECK_21NOV.html`)
Data: TalkVid clips, 577 usable of 615 sampled, 419 speakers, 41,538 scored judge rows (20,766 rate, 20,772 amplitude; filter and re-check in `hpc_next/results_hpc/HEADLINE_CHECK.md`). Languages en, ja, hi, ko, zh. Interventions are applied to each clip against itself, so speaker, camera and room cancel out. Pre-registered in `PREREG.md` (H1 to H5).

| Finding | Number | Status |
|---|---|---|
| SyncNet v2 (0.2 s window) rejects Japanese when the cutoff is set to reject 10% of English (LSE-C 4.57) | **66%** ja vs 15 to 20% hi/ko/zh | solid |
| StableSyncNet (0.64 s window, VoxCeleb2) at the same 10%-English bar | **19%** ja (≈ Hindi 20%) | solid |
| H1: speeding a clip up (1.32x, RIFE video + atempo audio) raises scores, **every judge, every language** | +1.23 SD per unit log lip speed (SyncNet, CI 1.16 to 1.30), p < 1e-200 | supported |
| H2: share of Japanese excess rejection removed by speeding Japanese to English pace | **45%** (95% CI 19% to 79%, p < 0.0005); 55% remains | supported |
| Mirror: slowing English to Japanese pace (0.76x) | +3% (CI -6% to +6%), flat | so speed is only part of it |
| Timing is fine: judges find the true offset (±1 frame) in Japanese as often as English | 59% vs 57% (1.0x); 84% vs 77% (1.32x) | the videos are in sync; the problem is **confidence calibration**, not timing |
| H5: English-minus-Japanese gap shrinks with judge window | 1.44 SD SyncNet → 0.68 SD StableSyncNet → 0.19 SD Synchformer (uncorrected; r1null, shifts pooled; Synchformer 0.11 SD at shift 0) | supported, provisional |
| H4 / mediation at 1.0x with full controls (lip speed, voice coupling, quality, face size, bitrate, fps, speech rate, sound mix, gender) | Japanese gap still -1.34 SD (MediaPipe) / -1.57 SD (FAN); lip speed mediates 21% / 4%; edited vs natural slopes match (p = 0.71) | provisional; Japanese viseme controls were wrong, rerun per `PREREG.md` addendum |
| Speech rate (word-level, fixed bug) | en 8.8, hi 11.2, **ja 8.7**, ko 11.4, zh 8.4 per s | **suspect**: 8.8 words/s is far above normal speech, and Japanese phones were read as Mandarin (see `PREREG.md` addendum 26 Nov); rerun with fixed `09_phonetic` |
| Judge training data (desk audit) | SyncNet: 100% English (LRS2, BBC). Synchformer ckpt: 100% English (LRS3, TED). StableSyncNet: ~53% English (VoxCeleb2 + HDTF) | no public Japanese sync judge exists |

Tool fixes already made (do not redo): mouth-warp triangle bug fixed (border anchors + identity fallback in `07_interventions.py`, old warp videos re-rendered in job 15387); speed edits verified exact; nominal warp k = 1.4 achieves only **~1.11x** lip opening; Synchformer predicts **+0.2 s (one class, +5 frames) too late** on our inputs, and subtracting it raises offset accuracy 3% → 67% (crops) / 20% → 53% (full frames); speech-rate bug fixed (job 14255); a silent SyncNet import-order error (jobs 14329/14330) fixed, so smoke tests now count valid rows per judge; `--export=VERSIONS=a,b,c` splits on commas, so use `--export=ALL` with exported env vars.

## 3. In flight as of 21 Nov (status must be checked; results may already exist on the HPC)
- Job **15388**: H3 mouth-only warp on triangle-free frames.
- Job **15411**: full 192-clip manipulation check (`13_manip_check.py`).
- **MultiTalk replication on a second dataset (27 Nov, PR #11)**: preregistered in `PREREG_REPLICATION.md`, results in `results/RESULTS_LATEST.md`. Full sample (1,756 clips, 20 languages): the SyncNet Japanese penalty replicates (ja 57% FRR, zh 35%, hi 35%, ja ranks 1 of 20), the StableSyncNet and Synchformer penalties do not, and offset accuracy differs (ja 26% vs en 44%), so R3 failed. HPC cross-check still to come.
- **Older MultiTalk sample**: equal test split, 127 clips per language (en, ja, zh, hi; MultiTalk has no Korean), clips ≥ 5.2 s, split by source video; download ran in tmux session `mtdl`; `16_chain.sh` auto-launches the fine-tune and replication jobs when the download finishes.
- **Fine-tune test** (`15_ft_prep.sbatch`, `15_ft_syncnet.sbatch`): StableSyncNet fine-tuned on Japanese (ja-FT) vs English (en-FT), 2,795 clips each, no SyncNet filter on the training data. Outcomes: A) only ja-FT shrinks the gap → training-language bias; B) both shrink it → domain mismatch (YouTube crops); C) neither → architecture or genuinely smaller visual cues.
- **Viseme-matched window test, exploratory (26 Nov):** 35 public and pilot clips (18 en, 13 ja speakers), Kaggle T4 and CPU. With MMS_FA phones the positive control failed. With Montreal Forced Aligner phones all controls pass. The en minus ja gap is +0.71 SD (+0.46 to +0.95), and 94% of it remains after content matching (G1 +0.67) and 85% after content plus lip motion (G2 +0.60, CI +0.39 to +0.83). The pre-registered rule reads this as HV2, not HV3 (judge-side residual), but it is exploratory only. Next: confirmatory run on the full en and ja set via `21_mfa_viseme.sh`. See `hpc_next/results/viseme_mfa/README.md`.
- **27 Nov merge:** all HPC code and results and 8 thread branches are now merged into `causal-study`. One-page summary of the new results: `results/UPDATE_27NOV.md` (MultiTalk and VoxBlink2 replication, eleven judges incl. the AV-HuBERT English vs Japanese swap, H3 warp, Synchformer D0, fixes, fine-tune status).

## 4. Supervisor meeting (26 Nov): the four directions
1. **Fewer visible lip movements / visemes in Japanese.** Quantify it and test whether it explains the remaining 55%.
2. **Underlying model bias.** Is the residual penalty caused by English-heavy judge training? (This is what the fine-tune test answers.)
3. **Speeding clips up improves scores in every language.** Treat this as a general property of the judges (confidence scales with motion rate), not a Japanese quirk, and test a fix.
4. **Try Synchformer properly.** Use the +0.2 s zero-point fix and run the full analysis with it.

## 5. Next steps, in priority order
**Step 0. Sync before anything else (≈30 min).**
- Find the HPC working copy (`find ~ /scratch/$USER -maxdepth 4 -name .git -path '*indic-talk*'`), commit all code plus `results_hpc/` CSVs, figures and handoff notes to `causal-study`, then `git pull --rebase` (this branch got doc-only changes on 26 Nov) and push. Never commit videos, crops, audio, weights, face frames or credentials.
- Copy anything irreplaceable from `/scratch` to `/home` (scratch is purged without notice).
- Check what finished: `sacct -u $USER -S 2026-11-20 --format=JobID,JobName%30,State,Elapsed,ExitCode`, `tmux ls`, and whether `16_chain.sh` fired. Check the remaining allocation (section 6) before queueing anything.

**Step 1. Harvest what already ran (CPU only).** H3 at the achieved 1.11x dose (default decision; recalibrate k only if H3 is inconclusive), the manipulation check, MultiTalk replication of every section-2 figure, and fine-tune outcome A, B or C. Write each into `results/RESULTS_LATEST.md` (create `results/` at the repo root) with numbers and CIs.

**Step 2. Direction 4: Synchformer done right.**
- First rule out a preprocessing cause of the +0.2 s shift: run the repo's own `example.py` on a clean English clip and our pipeline on the same clip. Check fps (25), audio rate (16 kHz), and the start-time convention.
- Then score all versions (r1null, r076, r132, warp k) with the corrected zero point. Report rejection at the 10%-English bar, AF (H2), offset accuracy, and the H5 gap with CIs, on TalkVid and on MultiTalk.

**Step 3. Direction 2: model bias.** If the fine-tune did not run or finish, run it, fitting the allocation:
- Same steps, same data size, at least 2 seeds, held-out speakers.
- Evaluate public vs ja-FT vs en-FT on the TalkVid 577 set and the MultiTalk test set.
- Metrics: Japanese rejection at the 10%-English bar, the en-ja gap in SD, offset accuracy, and swap AUC (so a "fix" that only inflates confidence is caught, as happened with head-only fine-tuning in Viva 2).

**Step 4. Direction 1: visemes (mostly CPU, high value).**
- From the forced alignments already computed (phonetic controls), measure per language: the viseme inventory and its entropy; the share of time in high-visibility visemes (bilabial closure p/b/m, labiodental f/v, rounded vowels); and lip aperture change per viseme (MediaPipe).
- Then do a **window-level matched test**. SyncNet scores 5-frame windows, so get per-window valley depth for each clip. Regress it on the visible-viseme content of that window, and compare English and Japanese windows **matched on viseme content**.
  - If the gap vanishes in matched windows, Japanese simply has fewer visible visemes (a content cause).
  - If it persists, it is judge bias.
- This is the cleanest test of direction 1.
- Ready to run (26 Nov): pre-registered in `PREREG_VISEME.md`; run `hpc_next/17_viseme_windows.sbatch` (smoke with `N_CLIPS=3`), then `python hpc_next/19_viseme_match.py`. Do not use `results/phonetic.csv` for viseme content: uroman reads Japanese kanji with Mandarin readings, so its Japanese labial and rounding shares are wrong.

**Step 5. Direction 3: speed as a general judge property, plus a fix (CPU).**
- Report the per-language dose-response slopes side by side.
- Test two cheap fixes on existing scores:
  - a motion-normalised confidence: residualise LSE-C on lip speed, fitted on English only;
  - per-language thresholds.
- For each fix, report Japanese and Hindi rejection at the 10%-English bar and check it does not raise false accepts on swapped-audio negatives.

Every step ends with: results file updated, figures saved, commit and push.

## 6. HPC facts (Plaksha guide https://hpc.plaksha.edu.in/, campus network or VPN only; job builder https://kestrel-lab.github.io/slurm-builder/)
- **Login:** `ssh <username>@10.1.45.201` (DNS name `hpc.plaksha.edu.in`, resolves only on the campus network or VPN). Username = Plaksha email alias. Earlier paths used `/scratch/anahad.singh.ug24`; confirm with `whoami`. The login node is for editing and short tests only; compute goes through Slurm.
- **GPUs:**

  | Request | Partition | Memory | Notes |
  |---|---|---|---|
  | `--gres=gpu:1g.24gb:1` | `rtx` | 24 GB slice | 4 on cn03, start here |
  | `gpu:2g.48gb:1` | `rtx` | 48 GB | 2 on cn02 |
  | `gpu:h200:1` | `h200` | 141 GB | faculty or paid only; **do not use** |

  The rtx slices are RTX PRO 6000 Blackwell; our jobs peak at 6.9 GiB GPU RAM.
- **Accounts and QoS:** set `--account` and `--qos` as a pair. Check yours with `sacctmgr show assoc user=$USER format=User,Account,QOS,DefaultQOS`.
  - **general**: up to 12 h, preemptible by course/faculty/paid jobs after 10 minutes, so checkpoint.
  - **course**: 4 h max, 1 GPU, 2 jobs, **30 GPU-hours per month**.
  - Monthly use: `sreport cluster UserUtilizationByAccount start=$(date +%Y-%m-01) end=$(date +%Y-%m-%d) -t hours users=$USER`.
  - Credit cost per hour: 24 GB slice 0.5, 48 GB slice 1.0, H200 5.25.
- **Storage:** `/home` is backed up but has a quota (code, final results). `/scratch/$USER` is large but **purged without warning** (videos, crops, checkpoints). Avoid hundreds of thousands of small files. Quota: `lfs quota -u $USER /home`.
- **Software:**
  - Modules: `module load python` (the HPC team's PyTorch is built for these GPUs; with a venv use `--system-site-packages` and don't pip-install torch), or `module load conda/miniforge3` (the existing `indicsync2` env). If you change the stack, verify the GPU inside a job.
  - Interactive debugging: `srun --partition=rtx --gres=gpu:1g.24gb:1 --cpus-per-task=8 --mem=32G --time=00:30:00 --pty bash`.
- **Job script template** (from the builder and guide):
  ```bash
  #!/bin/bash
  #SBATCH --job-name=NAME
  #SBATCH --account=general        # or course; must match --qos
  #SBATCH --qos=general
  #SBATCH --partition=rtx
  #SBATCH --gres=gpu:1g.24gb:1
  #SBATCH --cpus-per-task=8
  #SBATCH --mem=32G
  #SBATCH --time=04:00:00          # course max 4 h, general max 12 h
  #SBATCH --output=logs/%x-%j.out
  #SBATCH --error=logs/%x-%j.err
  set -euo pipefail
  mkdir -p logs
  nvidia-smi -L
  srun python script.py
  ```
  Create `logs/` before submitting. Check with `squeue -u $USER`, `sacct -j ID --format=JobID,State,Elapsed,MaxRSS,ExitCode`, `scancel ID`.
- **Known operational issues:** the VPN route to 10.1.45.201 dropped for 3 days (18 to 21 Nov). Long downloads run in tmux. Support: https://helpdesk.plaksha.edu.in; allocation requests go to hpc.admin@plaksha.edu.in (only Andrew sends these).

## 7. Rules for any agent
- Never ask for, print, store or commit passwords, tokens or keys. If something needs Andrew (password, VPN, helpdesk ticket, allocation request), stop and tell him exactly what to do.
- Never invent or round results toward the hypothesis. Report every pre-registered number, with 95% CIs and speaker-clustered bootstrap.
- Test every script on 3 clips before scaling. A job "done" message is not proof: count valid scored rows.
- Plain English in reports: short sentences, no em dashes.
- Commit and push at the end of every step.

## 8. File map
| Path | What |
|---|---|
| `START_HERE.md` | this file |
| `docs/CAUSAL_STUDY_DECK_21NOV.html` | latest results deck (16 slides) |
| `docs/DECK_EXPLAINABILITY_HANDOFF.md` | plain-English walkthrough of the 21 Nov 16-slide deck |
| `docs/FIVE_SLIDE_PLAN.html` | 5-slide action plan (review items, ablations and recommendations, 21 Nov) |
| `PREREG.md` | pre-registered hypotheses H1 to H5 |
| `hpc_next/` | all study scripts (HPC copy is newer until Step 0 is done) |
| `hpc_next/CAUSAL_STUDY_DESIGN.md` | why the intervention design is causal (design still valid) |
| `hpc_next/results/` | 48-clip Kaggle run of 14 Nov (superseded by the HPC `results_hpc/` once committed in Step 0) |
| `team_per_clip.csv`, `articulation/`, `annotation/`, `summaries/` | Viva 2 data and early observational lip analyses (236 clips) |
| `viva2/REPORT.md` | Viva 2 report (Hindi result, original Japanese discovery) |
| `archive/` | outdated plans and prompts; do not use for numbers |
