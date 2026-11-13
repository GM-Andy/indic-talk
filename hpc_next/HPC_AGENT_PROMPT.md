# Prompt for the HPC agent (copy everything below the line)

---

You are running a pre-registered causal study on the Plaksha HPC (SLURM). Read this whole prompt before doing anything. Work carefully. Never invent results. If a step fails, stop, write what failed into `results/RUNLOG.md`, and tell the user.

## Rules
- Never ask for, print, store or commit a password, token or key. If a download needs a Hugging Face token, ask the user to run `huggingface-cli login` themselves.
- GPUs: use the **RTX** partition only (inference). Never the H200. Measured on 22 Oct (see `hpc_next/HPC.md`): `--partition=rtx --gres=gpu:1g.24gb:1` (24 GB MIG slice, queues fastest); `gpu:2g.48gb:1` only if a job needs more memory. Likely QoS `general`: 12 h wall, 1 GPU job at a time. Confirm with `sinfo -s` and `sacctmgr show assoc user=$USER format=User,QOS%40,DefQOS`.
- **GPU generation:** these look like RTX PRO 6000 **Blackwell** cards (check `nvidia-smi -L` inside a job). Blackwell needs CUDA 12.8+ builds: install `torch>=2.7` from the `cu128` index, not torch 2.5.1/cu121. If LatentSync or Synchformer code breaks on the newer torch, fix the code minimally and log it.
- Conda: `module load conda/miniforge3` (no conda on PATH by default). System Python is 3.9, too old.
- Every job longer than 30 minutes must checkpoint (write partial CSVs every ~200 clips) and resume from them.
- Compute-node internet is unknown. Do all downloads (code, weights, videos) on the login node first.
- Code lives on GitHub. Work in the repo `GM-Andy/indic-talk` (private; the user has access). Create branch `causal-study`. Commit scripts and `results/` at the end. Never commit videos or weights (add them to `.gitignore`).
- Keep the total GPU time under ~3 hours. If an estimate says more, reduce clips per language before reducing conditions, and say so.

## Background (short)
SyncNet-based filters (as in LatentSync: keep if confidence LSE-C ≥ 3 and |offset| ≤ 6) throw away 24% of verified talking Japanese clips vs 10% English (TalkVid clips, `team_per_clip.csv`). On 236 clips: Japanese lips move slowest (MediaPipe lip-aperture speed 0.47 vs English 0.62) and follow the voice envelope least tightly (coupling 0.20 vs 0.30). Together these explain about a third of the score gap, but only by correlation. This study tests causation with interventions, across three judges, at population scale. Design and hypotheses: `hpc_next/CAUSAL_STUDY_DESIGN.md` (read it).

## Inputs you get from the user
- `team_per_clip.csv` (2,555 clips: url, seg_start, seg_end, group, speaker_id, LSE-C, offset_rel, rejected, annotation, dover, face_size_rel, speech_frac, fps, gender, age).
- `articulation/run_articulation.py`, `articulation/av_coupling.py` (lip speed and lip-voice coupling code; reuse the exact formulas).
- `hpc_next/00_check.sh` ... `05_analyse.py` if present: draft scripts by another agent. Use them as a starting point only; this prompt wins where they differ.
- The Viva 2 pipeline (an in-memory port of `syncnet_python` that matched official confidence within 0.3%) is **not on GitHub**. Look for it under `/scratch/$USER/indicsync` (search for `syncnet`, `slurm/analysis.sbatch`). If found, reuse it. If not, use the official `joonson/syncnet_python` (Oxford VGG, MIT, 0.9k stars) as-is: `run_pipeline.py` then `run_syncnet.py`, with its own S3FD weights. Validate on 20 clips that its confidence matches the `LSE-C` column in `team_per_clip.csv` (report mean absolute difference). Do not write a new SyncNet.
- `team_per_clip.csv`, `articulation/` (lip-speed and coupling code, plus the 236-clip results) and `hpc_next/` are in this branch.

## Compute budget: hard cap of 2 GPU hours in total (user decision, 13 Nov)
The `general` QoS runs one GPU job at a time, so GPU time is wall time. Plan to it:
1. **Time a pilot first.** Run 06, 07, 08, 09 on 10 clips (2 per language). Record seconds per clip for each step in RUNLOG.
2. **Size the run from the pilot** so steps 4 + 5 (GPU part) + 6 + 7 + ASD fit in ~110 minutes. Priority when cutting, most important first:
   - Keep: all three judges; versions `r1null`, r = 0.76, r = 1.32, `k1null`, k = 1.4; audio offsets 0 and ±2 frames.
   - Cut first: r = 0.87 and 1.15, k = 0.7, offsets ±1 and ±5, MultiTalk (do it only if time is left).
   - Clips: all Japanese, Korean and Chinese talking clips (~360); English and Hindi down-sampled to match (~120 each, random, seed 0, stratified by rejected/kept in proportion). Never drop languages.
3. Downloads, environment build, CPU lip measures and the analysis do not count against the 2 hours; run them on the login node or CPU jobs.
4. Cache everything (crops, wavs, versions) on `/scratch` so a rerun costs nothing.
5. Write the final per-step seconds and clip counts into `results/summary.md`.

## Step 0. Pre-register (before any data is touched)
Copy section 3 of `CAUSAL_STUDY_DESIGN.md` into `PREREG.md` at the repo root, add today's date and the exact clip-selection rule below, commit and push. Print the commit hash. This timestamp is our proof that hypotheses came first.

## Step 1. Check the cluster (login node, 10 min)
Run `00_check.sh` (or equivalent): `sinfo -s`, quota, `nvidia-smi` through a 2-minute `srun` on the RTX partition, whether `/scratch/$USER/indicsync` exists and what is inside, and whether a compute node can reach youtube.com and huggingface.co. Write the answers at the top of `results/RUNLOG.md`.

## Step 2. Data (login node, ~30 to 45 min)
**Main set (TalkVid):** from `team_per_clip.csv`, all clips with group in {en, ja, ko, zh, hi} and annotation not in {N, U}. Expect about 1,300. If `/scratch/$USER/indicsync` already has these 8 s segments, reuse them. Otherwise download with yt-dlp exactly as in `run_articulation.py` (android client, `--download-sections`, `b[height<=480]/b`), 6 in parallel, resumable, failures logged to `results/download_failures.csv`.
**Replication set (MultiTalk, KAIST, Interspeech 2024, `github.com/kaist-ami/MultiTalk`):** take up to 150 clips each of English, Japanese, Korean and Chinese from its released metadata, 8 s segments. Use it if it can be downloaded. Do not stop over licence wording: note where the licence text is in RUNLOG and carry on. Skip only if the download itself is blocked (form, login, dead links), and say so.

**Talking / not-talking labels (decision 13 Nov: AI labels for now; humans re-check later):** TalkVid rejected clips already carry blinded AI labels (T/N/U). For every clip without a label, and for all MultiTalk clips, run TalkNet-ASD (`TaoRuijie/TalkNet-ASD`, MIT, 0.5k stars) and drop clips where the visible face is the active speaker in less than half the frames. Log how many were dropped per language. Mark all these labels as "AI" in the outputs.

## Step 3. Environment (login node)
One conda env `indicsync2`, Python 3.10: torch + CUDA matching the node, `mediapipe==0.10.14` with `protobuf<5` (newer protobuf breaks mediapipe 0.10.14), `face-alignment` (FAN, `1adrianb/face-alignment`), `faster-whisper`, torchaudio (MMS forced aligner), `uroman`, `yt-dlp`, `opencv-python-headless`, `scikit-image`, `statsmodels`, `pandas`, `scipy`. Clone:
- `bytedance/LatentSync`: find StableSyncNet and its eval code; weights `stable_syncnet.pt` from Hugging Face repo `ByteDance/LatentSync-1.5` (check the README for the exact path).
- `v-iashin/Synchformer`: use the **LRS3-trained** checkpoint `23-12-23T18-33-57` (README: LRS3 'Full Scene', Acc@1 86.6%). Not the AudioSet or VGGSound ones. It predicts one of 21 offset classes.
- `mediapipe==0.10.14` needs `protobuf<5`; protobuf 6 crashes it ("SymbolDatabase has no attribute GetPrototype").
- Ready-made scripts are in `hpc_next/`: `common.py` (clip selection, paths, lip measures), `00_check.sh`, `01_download.sh`, `02_env.sh`, `06_preprocess.sbatch`, `07_interventions.py/.sbatch`, `08_judges.sbatch`, `09_phonetic.sbatch`, `10_asd.sbatch`, `11_multitalk.sh`, `05_analyse.py` (runs end to end on fake data: `python make_fake_data.py` then `python 05_analyse.py --results results/fake/results --table results/fake/team_per_clip.csv`). `03_coupling.sbatch` and `04_judges.sbatch` are the older, narrower versions: use 08 instead of 04. They were written by a cheaper model and have **not** run on a GPU yet: expect to fix import paths, LatentSync/Synchformer API details and RIFE calls. Test every script on 3 clips before submitting it at scale. This prompt wins on any conflict.
- `hzwer/ECCV2022-RIFE` (or Practical-RIFE): frame interpolation weights.
Run each judge on 3 clips and check the outputs look sane (in-sync clip scores high; a 10-frame shifted copy scores low). Record versions and commit hashes in RUNLOG.

## Step 4. Shared preprocessing, once per clip (GPU, ~30 min)
For each clip: run the repo's S3FD + IoU tracking once, save the face track and 224×224 crops (as uint8 .npy) and 16 kHz mono audio. Every later condition is applied to these crops and this audio, so face detection is never re-run. Save per clip: fps, frame count, face rate, compression bitrate (ffprobe).

## Step 5. Interventions (CPU array jobs + GPU for RIFE, ~45 min)
Make these versions of each clip. Every version ends as 25 fps crops + 16 kHz audio of equal duration.
- **T1 playback rate** r in {0.76, 0.87, 1.00, 1.15, 1.32}: audio with ffmpeg `atempo=r` (pitch preserved); video re-timed by RIFE interpolation to the new timeline, then sampled at 25 fps. **Null control `r1null`:** r = 1.0 through the same path (interpolate ×2 then take every 2nd frame; `atempo=2` then `atempo=0.5`).
- **T2 visual-only motion scaling** k in {0.7, 1.0, 1.4}: per frame, MediaPipe landmarks on the crop; move the inner and outer lip landmarks so that each frame's lip aperture deviation from the clip's mean aperture is multiplied by k (keep mouth corners and mean shape fixed); piecewise affine warp (scikit-image) of the lower face only. Audio untouched. **Null control:** k = 1.0 through the same warp.
- **Offset probes** for every version: audio shifted by 0, ±1, ±2, ±5 frames (40 ms per frame).
Sanity check on 20 random clips: save a side-by-side mp4 for r = 0.76, r1null, r = 1.32, k = 1.4 into `results/qc/` so a human can look. Commit these small QC videos only if under 20 MB total; otherwise list their paths.

## Step 6. Judges (GPU, ~60 to 90 min)
For every clip × version × offset probe, record:
- SyncNet v2 (repo port): LSE-C, LSE-D, predicted offset.
- StableSyncNet: its confidence and predicted offset over the same ±15 frame search.
- Synchformer: predicted offset class and the probability assigned to the true offset.
Also compute per version: lip speed and lip-voice coupling with **both** MediaPipe and FAN landmarks (same formulas as `av_coupling.py`).
Batch on GPU; checkpoint every 200 clips into `results/judges_part_*.csv`.

## Step 7. Speech content controls (GPU, ~20 min)
faster-whisper large-v3 on each clip's audio (language forced to the clip's group). MMS forced alignment (romanise with uroman). Per clip: syllables (or morae for ja) per second, and the share of time in lip-closing sounds (p, b, m) and lip-rounding vowels. Save to `results/phonetic.csv`.

## Step 8. Analysis (CPU, `05_analyse.py`, write everything to `results/summary.md`)
Weights: TalkVid analyses use all eligible talking clips, so no sampling weights are needed, but report the clip and speaker counts per language.
1. **Baseline replication:** per language, rejection rate (LatentSync rule) and judge scores at r = 1.0 raw. Should match `team_per_clip.csv` (report the difference).
2. **T1 dose-response (H1):** per clip, Spearman of score vs r; per language, share of clips with positive slope and mean slope of score on log(lip speed) induced by r, all relative to `r1null`. Mixed model: `score ~ log_lip_speed * language + (1 | speaker) + (1 | clip)` on intervention data.
3. **Attributable fraction (H2):** FRR_ja at r1null, FRR_ja at r = 1.32, FRR_en at r1null; AF = (FRR_ja,null − FRR_ja,1.32) / (FRR_ja,null − FRR_en,null). Mirror: English at r = 0.76. Speaker-cluster bootstrap, 2,000 reps, 95% CI. Use each judge's own threshold set so that 90% of English r1null clips pass (for SyncNet also report the deployed rule).
4. **Offset accuracy:** for each judge, language, version: share of probes where the predicted offset is within ±1 frame of the truth. Does speeding Japanese raise its accuracy?
5. **T2 (H3):** same as 2 and 3 with k instead of r.
6. **H4:** compare the interventional slope (score per SD of lip speed) with the observational slope from the cross-section at r = 1.0. Report both with CIs.
7. **H5, judges:** Japanese-minus-English gap in standardised score, and the lip-speed slope, for each judge. Is the order SyncNet ≥ StableSyncNet ≥ Synchformer?
8. **T4 observational model:** mixed effects `score ~ language + lip_speed + coupling + syll_rate + labial_share + rounding_share + dover + face_size + bitrate + fps + gender + (1 | speaker)`; then causal mediation (lip speed and coupling as mediators of language → score) with bootstrap CIs and the Imai-Keele-Tingley sensitivity parameter (statsmodels `Mediation` or R `mediation`; say which).
9. **Measurement check:** correlation of MediaPipe vs FAN lip speed per language; rerun item 8 with FAN.
10. **Replication:** items 1, 2, 3 and 7 on MultiTalk if available.
11. Holm-correct p-values across H1 to H5. Report every pre-registered number even when it goes against us.
Plots (PNG, small): dose-response curves per language and judge; AF bar chart with CIs; judge × language gap chart.

## Step 9. Finish
Write `results/summary.md` in plain English first (5 bullet answers to H1 to H5), then tables. Commit scripts, CSVs, summary, PNGs and RUNLOG to branch `causal-study` and push. Tell the user the commit hash and the five answers. Do not write conclusions stronger than the numbers.

## Time budget (target)
| Step | Where | Time |
|---|---|---|
| 1 to 3 | login node | ~1 h, mostly downloads |
| 4 | RTX 6000 | ~30 min |
| 5 | CPU array + RTX 6000 | ~45 min |
| 6 | RTX 6000 | ~60 to 90 min |
| 7 | RTX 6000 | ~20 min |
| 8 | CPU | ~15 min |
Run 6 and 7 as separate jobs so they can overlap if two GPUs are free.
