# IndicTalk: Plan to 8 March 2027

Companion to `RESEARCH.md` (read Section 0 there first). Working name "IndicTalk" is taken by a text corpus (arXiv 2607.23242); pick the final name in Week 1.

Deadlines (as given; re-check both calls for papers when they are published):
- **Interspeech 2027: Wednesday 10 Feb 2027** (end of Week 17)
- **ICCV 2027: Monday 8 Mar 2027** (start of Week 21)

Calendar weeks start on Mondays. Week 1 = Mon 19 Oct 2026. Weeks 7 and 8 (30 Nov to 13 Dec) are marked light in case they overlap end-semester exams; move them to match the Plaksha academic calendar.

---

## 1. Structure of the plan

Two papers come out of one pipeline, in this order:

1. **Interspeech (speech-community paper, ≤ 4 pages + references):** the scorer-bias audit (RESEARCH.md 3.3), the native-speaker rating protocol, and the code-switching analysis, on Hindi, Hinglish and Indian English (Tamil and Telugu included if their recordings are ready).
2. **ICCV (vision paper, 8 pages):** the full benchmark (5 tracks, 5 language conditions), all baselines, MuseTalk-Indic, the audio-encoder ablation, and the bilabial articulation metric.

**Dual-submission note.** CVF policy (ICCV) defines a prior "publication" as peer-reviewed work longer than four pages excluding references, and an Interspeech paper is four pages plus a references page, so it should not count. Interspeech's own policy forbids the same work being under review elsewhere. Keep the contributions distinct (Interspeech = metric audit; ICCV = benchmark and model), cite the Interspeech submission as anonymous concurrent work, and confirm both 2027 policies with faculty in Week 1.

### Critical path

```
IRB (W1-W5) -> Plaksha recordings (W5-W8) -> Tamil/Telugu recordings (W9-W11) -> test set v1.0 frozen (W12)
NPTEL download + pipeline (W1-W4) -> pilot eval (W3) -> IndicSync + bias tests (W6-W13) -> Interspeech (W17)
                                                    -> M1 MuseTalk-Indic (W9-W12) -> ablations (W12-W16) -> ICCV (W21)
```
Tamil and Telugu recordings are the slowest link. Start outreach in Week 1.

### Go / no-go gates

| Gate | When | Test | If it fails |
|---|---|---|---|
| G1 | end W03 | Pilot (50 Hindi + 50 Indian-English NPTEL clips, 4 pretrained baselines): is there any measurable Hindi gap (Sync-C, LMD or a 5-rater informal check)? | Shift weight to Tamil/Telugu and to the scorer audit; the benchmark still stands |
| G2 | end W06 | IRB approved and ≥ 20 Plaksha speakers recorded | Interspeech uses NPTEL bilingual professors only for the within-speaker test |
| G3 | end W12 | Tamil and Telugu test sets ≥ 150 clips each from ≥ 25 speakers each | Release as v0.9 for those languages, state it plainly, or narrow the ICCV scope |
| G4 | end W16 | M1 beats the best open real-time baseline on human lip-sync MOS in ≥ 3 of 5 conditions | Claim: LatentSync-Indic leads quality, MuseTalk-Indic leads the real-time category |

---

## 2. Week-by-week

| Week | Dates | Work | Deliverable |
|---|---|---|---|
| **W01** | 19 to 25 Oct | Send faculty one-pager (Section 5). Choose final name. Draft IRB packet (consent form from RESEARCH.md 2.6, protocol, data management plan). Inventory NPTEL natively-taught Hindi courses and professors who teach in both English and Hindi. Get cluster account, storage quota (≥ 4 TB), conda envs for each repo. Set arXiv alert. | Course inventory sheet; IRB draft; envs built |
| **W02** | 26 Oct to 1 Nov | Submit IRB. Email partner colleges in Tamil Nadu, Andhra Pradesh, Telangana (ask faculty for intros). Write phonetically balanced reading scripts with one native speaker per language. Start NPTEL downloads. Code pipeline stages 1 to 4 (re-encode, shots, face detection, tracking). | IRB submitted; scripts v1; `prep_*` stages 1 to 4 working on 10 videos |
| **W03** | 2 to 8 Nov | Code stages 5 to 8 (pose, mouth visibility, audio quality, sync offset). Run throughput probes for every model (`probe_*`). Pilot: 4 pretrained baselines (MuseTalk, LatentSync, Wav2Lip, Ditto) on 50 Hindi + 50 Indian-English clips. Pilot scorer test A on NPTEL bilingual professors. | Real seconds-per-step for each model; updated GPU budget; **Gate G1** |
| **W04** | 9 to 15 Nov | Full preprocessing run on NPTEL (job array). Human spot check of 100 borderline clips per filter (2 annotators, kappa). Code stages 9 to 13 (DOVER, CoTracker, ASR + CMI, MMS forced alignment, speaker-disjoint split). | NPTEL clip pool with per-filter pass rates by language |
| **W05** | 16 to 22 Nov | IRB decision expected. Build the rating web app (randomisation, catch trials, per-rater logs). Pre-register the bias-test decision rule and rater-exclusion rule on OSF. Start Plaksha recordings (Hindi, Hinglish, English). | Rating app; OSF pre-registration; first 10 speakers |
| **W06** | 23 to 29 Nov | Recordings continue. Train IndicSync (`s1_indicsync`) on train speakers available so far. Run bias tests A to C on consented + NPTEL data. | **Gate G2**; first bias numbers |
| **W07** | 30 Nov to 6 Dec | *Light week.* Background jobs: `e0_*` baseline evaluation on the Hindi/Hinglish/English test pool. | Baseline table v0 |
| **W08** | 7 to 13 Dec | *Light week.* Background: `s2_stablesyncnet`. Process Plaksha recordings. | Plaksha clips filtered |
| **W09** | 14 to 20 Dec | Tamil and Telugu recordings (trip or remote kits: phone tripod, clip mic, printed instructions, consent forms in the local language). Launch `m1_musetalk` on Hindi + Hinglish + English + NPTEL data. | Tamil/Telugu sessions under way; M1 running |
| **W10** | 21 to 27 Dec | Tamil/Telugu recordings continue. Freeze Hindi / Hinglish / English test set v1. | Test set v1 (3 conditions) |
| **W11** | 28 Dec to 3 Jan | Process Tamil/Telugu. Human rating round 1 (Hindi, Hinglish, English; pretrained baselines + M1 checkpoint). | Round 1 ratings |
| **W12** | 4 to 10 Jan | Freeze **test set v1.0** (all 5 conditions). Full `e0_*` on v1.0. Launch `m1b_seed2`, `m2_stage2only`. Re-train IndicSync on full train split. | **Gate G3**; v1.0 frozen and hashed |
| **W13** | 11 to 17 Jan | Interspeech experiments final: bias tests A to E; human-metric correlations; code-switching analysis (N5). Launch `l1_latentsync`. | All Interspeech tables and figures |
| **W14** | 18 to 24 Jan | Write Interspeech paper. Launch `m3_whisper_small`, `m4_indic_encoder`. | Interspeech draft v0 |
| **W15** | 25 to 31 Jan | Interspeech draft to faculty by Wed 27 Jan. Bilabial closure metric (BCA) and Indic viseme-pair benchmark (N3). | Faculty feedback; BCA code |
| **W16** | 1 to 7 Feb | Revise Interspeech. Set up human round 2 (all 5 conditions, final models). | **Gate G4**; Interspeech v1 |
| **W17** | 8 to 14 Feb | **Submit Interspeech (Wed 10 Feb).** Human round 2 runs. `e1_*` evaluation of fine-tuned models. | Interspeech submitted |
| **W18** | 15 to 21 Feb | ICCV analysis: all tables, per-language breakdowns, long-form drift (N8 if time), NPTEL dubbing track (N7). Re-run the "does a competing benchmark exist" search. | ICCV tables; related-work check |
| **W19** | 22 to 28 Feb | Write ICCV paper; full draft to faculty by Fri 26 Feb. | ICCV draft v0 |
| **W20** | 1 to 7 Mar | Revisions. Supplementary video (consented speakers only, tier D consent). Dataset card, licence, evaluation code cleaned. | Camera-ready-quality submission |
| **W21** | 8 Mar | **Submit ICCV.** | Submitted |

---

## 3. SLURM job list

Assumptions: A100-80GB nodes with 4 GPUs; partition names `gpu` (long) and `gpu-short` are placeholders; 72 h wall limit per job, so long runs checkpoint and requeue. Replace `#SBATCH --account` and partition names with the cluster's values.

### 3.1 Job table

| Job name | Purpose | GPUs | CPUs | RAM | Wall | Depends on | Week | A100-days |
|---|---|---|---|---|---|---|---|---|
| `prep_s1_reencode` (array) | ffmpeg 25 fps / 16 kHz, PySceneDetect | 0 | 16 | 32G | 12h × N shards | none | W02 to W04 | 0 |
| `prep_s3_face` (array) | RetinaFace detection + tracking + pose + mouth visibility | 1 | 8 | 32G | 6h × N | `prep_s1` | W03 to W04 | 3 |
| `prep_s7_audio` (array) | VAD, DNSMOS, diarisation | 1 | 8 | 32G | 4h × N | `prep_s1` | W03 to W04 | 1 |
| `prep_s8_sync` (array) | syncnet_python offset + confidence per window | 1 | 8 | 32G | 6h × N | `prep_s3`, `prep_s7` | W04 | 2 |
| `prep_s9_dover` (array) | DOVER on survivors | 1 | 8 | 32G | 4h × N | `prep_s8` | W04 | 2 |
| `prep_s10_cotracker` (array) | CoTracker motion ratio on survivors | 1 | 8 | 48G | 6h × N | `prep_s8` | W04 | 2 |
| `prep_s11_asr_align` (array) | Whisper/IndicConformer ASR, word LID, CMI, MMS_FA | 1 | 8 | 32G | 6h × N | `prep_s8` | W04 | 2 |
| `probe_<model>` (×6) | 2 h throughput probe: seconds/step, peak VRAM | 1 to 4 | 32 | 256G | 2h | env ready | W03 | 1 total |
| `pilot_eval` | 4 baselines × 100 clips | 1 | 8 | 64G | 12h | `probe_*` | W03 | 0.5 |
| `s1_indicsync` | Train SyncNet on IndicTalk-train speakers (scorer) | 2 | 32 | 256G | 36h | `prep_*` | W06, retrain W12 | 3 |
| `s2_stablesyncnet` | Fine-tune LatentSync StableSyncNet on Indic data (loss for L1) | 2 | 32 | 256G | 36h | `prep_*` | W08 | 3 |
| `e0_<baseline>` (×7) | Evaluate pretrained baselines on test v1 / v1.0 | 1 | 8 | 64G | 6h to 48h | test set | W07, W12 | 8 |
| `m1_musetalk_s1` | MuseTalk stage 1, bs 32 | 4 | 64 | 512G | 24h | `prep_*` | W09 | 4 |
| `m1_musetalk_s2` | MuseTalk stage 2, bs 1 × accum 16 | 4 | 64 | 512G | 24h | `m1_s1` | W09 to W10 | 4 |
| `m1b_seed2` (s1 + s2) | Second seed of M1 | 4 | 64 | 512G | 48h | `prep_*` | W12 | 8 |
| `m2_stage2only` | Stage 2 only from released weights | 4 | 64 | 512G | 24h | `prep_*` | W12 | 4 |
| `m3_whisper_small` (s1 + s2) | Audio encoder swap, whisper-small | 4 | 64 | 512G | 48h | `m1` config | W14 | 8 |
| `m4_indic_encoder` (s1 + s2) | Audio encoder swap, Indic SSL encoder | 4 | 64 | 512G | 48h | `m1` config | W14 | 8 |
| `l1_latentsync` | LatentSync 1.6 stage2_512 with `s2` SyncNet | 4 | 64 | 512G | 72h | `s2_stablesyncnet` | W13 | 12 |
| `w1_wav2lip` (optional) | Wav2Lip expert + HQ generator | 1 | 16 | 128G | 72h | `prep_*` | W13 | 3 |
| `d1_ditto` (optional) | Ditto motion DiT fine-tune | 2 | 32 | 256G | 36h | `prep_*` | W14 | 3 |
| `v1_vexpress` (optional) | V-Express with the TalkVid recipe | 4 | 64 | 512G | 72h | `prep_*` | W14 | 12 |
| `e1_<model>` | Evaluate every fine-tuned checkpoint | 1 | 8 | 64G | 6h to 24h | each training job | W17 | 3 |
| `metrics_bias` | Bias tests A to E (CPU-heavy, one GPU for SyncNet passes) | 1 | 32 | 128G | 12h | `s1`, `e0` | W13 | 0.5 |

GPU-day totals and bundles are in RESEARCH.md 4.3 (must ≈ 45, must + should ≈ 77, everything ≈ 103 A100-days, before 20% contingency). The probe, pilot and bias-metric jobs (~2 A100-days together) come out of the contingency. Preprocessing jobs fit on smaller GPUs (L4, A10, V100), so run them there if available and keep A100s for training.

### 3.2 Templates

Preprocessing shard array (one shard = one list of ~50 source videos):

```bash
#!/bin/bash
#SBATCH --job-name=prep_s3_face
#SBATCH --partition=gpu-short
#SBATCH --account=<ACCOUNT>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-199%20          # 200 shards, at most 20 at once
#SBATCH --output=logs/%x_%A_%a.out

source ~/miniconda3/etc/profile.d/conda.sh && conda activate indictalk-prep
SHARD=$(printf "shards/shard_%04d.txt" "$SLURM_ARRAY_TASK_ID")
python -m prep.stage3_face --list "$SHARD" --out data/stage3 --min-face 192 --max-yaw 30 --max-pitch 25
```

Multi-GPU training with checkpoint-and-requeue (MuseTalk stage 2 shown):

```bash
#!/bin/bash
#SBATCH --job-name=m1_musetalk_s2
#SBATCH --partition=gpu
#SBATCH --account=<ACCOUNT>
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600       # 10 min warning before the wall limit
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out

source ~/miniconda3/etc/profile.d/conda.sh && conda activate musetalk
cd $HOME/indic-talk/third_party/MuseTalk
trap 'echo "requeue"; scontrol requeue $SLURM_JOB_ID' USR1
# configs/training/stage2.yaml edited: data.train_bs=1, solver.gradient_accumulation_steps=16,
# data paths -> IndicTalk train split, resume_from_checkpoint=latest
sh train.sh stage2 &
wait
```

Dependency chain submission:

```bash
S1=$(sbatch --parsable jobs/m1_musetalk_s1.sbatch)
S2=$(sbatch --parsable --dependency=afterok:$S1 jobs/m1_musetalk_s2.sbatch)
sbatch --dependency=afterok:$S2 jobs/e1_musetalk_m1.sbatch
```

---

## 4. Budget summary

| Item | Amount | Basis |
|---|---|---|
| GPU, must bundle | ~45 A100-days | RESEARCH.md 4.3 |
| GPU, recommended (must + should) | ~77 A100-days (~92 with contingency) | RESEARCH.md 4.3 |
| GPU, Interspeech-only path | ~12 A100-days | RESEARCH.md 4.3 |
| Storage | ~4 TB working, ~300 GB release | RESEARCH.md 2.5 |
| Recording participants | ~240 speakers × ₹700 ≈ ₹1.7 lakh **[estimate]** | 80 Plaksha (Hindi/Hinglish/English), 80 Tamil, 80 Telugu |
| Raters | Round 1: 3 conditions × 25 × ₹500; Round 2: 5 × 25 × ₹500 ≈ ₹1.0 lakh **[estimate]** | RESEARCH.md 3.2 |
| Recording kits | 3 × (tripod + clip mic) ≈ ₹15,000 **[estimate]** | |
| **Total cash** | **≈ ₹2.8 lakh [estimate]** | |

---

## 5. One-page summary for faculty (email body)

**Subject:** Supervision request: open benchmark for lip-synced talking heads in Indian teaching speech (Interspeech Feb / ICCV Mar 2027)

Dear Prof. [Name],

I am [Name], a 3rd-year CSAI student. I would like to ask whether you would supervise (or co-supervise with Prof. [Name]) a research project I have scoped over the past weeks, aimed at Interspeech 2027 (10 Feb) and ICCV 2027 (8 Mar).

**Problem.** AI systems that generate a talking face from speech (used for lecture dubbing, tutoring avatars, and accessibility) are trained and tested almost entirely on English and Chinese. Nobody can currently measure how they perform in Indian languages: no benchmark covers Tamil, Telugu or Hindi-English code-mixed speech, and the closest datasets hold only a few dozen Hindi test clips. Worse, the standard lip-sync score (SyncNet) was trained on English television, and a 2026 study found it agrees with human judgements at only Spearman 0.34 even in English. We do not know whether it is fair to Indian languages at all.

**What I propose.**
1. **A benchmark** of 1,500 clips across Hindi, Hinglish, Tamil, Telugu and Indian English, drawn from NPTEL lectures (CC BY-NC-SA) and consented recordings, with five tracks including NPTEL's own English-to-Indic dubbing use case.
2. **A scorer-bias audit:** a within-speaker test (the same people speaking English and their first language) of whether the standard lip-sync metric penalises Indian languages, plus a calibrated alternative. This is the Interspeech paper.
3. **A blind native-speaker rating protocol** (25 raters per language, catch trials, pre-registered analysis).
4. **A fine-tuned open real-time model** (MuseTalk, MIT licence, 30 fps on a V100) that we expect to lead the benchmark, with an ablation of whether English-only audio encoders explain the gap. This plus the benchmark is the ICCV paper.

**Why it is feasible.** The pipeline reuses published filtering recipes (TalkVid, CVPR 2026 Findings). The core compute is ~45 A100-days (~77 for the full set of ablations). I have a week-by-week plan with go/no-go checks at weeks 3, 6, 12 and 16, and an Interspeech-only fallback that needs ~12 A100-days.

**What I would need from you.**
- Supervision: ~30 minutes per week, plus draft reviews on 27 Jan and 26 Feb.
- Sponsorship of the IRB application (consent form drafted, with opt-in tiers for public release and synthetic-video use, compliant with the DPDP Act 2023).
- Access to ~45 to 80 A100-days on the university cluster, and ~₹2.8 lakh for participant and rater payments (or advice on a grant to apply to).
- Introductions to faculty at colleges in Tamil Nadu and Andhra Pradesh / Telangana for recording Tamil and Telugu speakers.

The full literature review and plan are in the project repository: [link]. I would be glad to walk you through it in 15 minutes this week.

Thank you for considering this.

[Name]
[Roll number] · [email] · [phone]
