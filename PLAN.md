# Plan: zero-budget lip-sync language audit

Version 2, 19 Oct 2026. **Status: awaiting approval. Nothing gets built until this file is approved.**
Superseded funded plan: `archive/PLAN_funded_v1.md`. Background and evidence: `RESEARCH.md`.

---

## 1. What we will produce

| Deliverable | Venue | Content |
|---|---|---|
| **Paper 1** (main) | Interspeech 2027, deadline **Wed 10 Feb 2027** (as given; re-check the call for papers) | RQ1 judge audit + calibrated score, RQ2 encoder probes, one small validation figure from RQ3 |
| Paper 2 (stretch) | A later vision or multimedia venue (deadline to confirm with faculty) | RQ3 generator audit + RQ4 MuseTalk fine-tune |
| Open release | GitHub + Hugging Face | Code, clip-ID lists per language, per-clip scores. No re-hosted faces |

**Out of scope:** new recordings, paid raters, new datasets, deepfake detection, streaming distillation.

## 2. Resources

**Plaksha HPC** (from the IT announcement): 2 × RTX 6000 (48 GB), 2 × H200 (141 GB), many CPU cores. SSH login `<username>@hpc.plaksha.edu.in`; SLURM scheduler; IT links a SLURM script builder at https://kestrel-lab.github.io/slurm-builder/.

**Measured 22 Oct 2026 (full detail in `HPC.md`):** partitions `rtx` (default) and `h200`. The RTX cards are exposed as slices: `gpu:1g.24gb` (4 on cn03), `gpu:2g.48gb` (2 on cn02), one whole card `gpu:1` (cn04); H200 is `gpu:nvidia_h200_nvl` (2 on cn01). QoS `general` allows 12 h and 1 GPU per user. Data goes in `/scratch/$USER` (200 TB free). Conda via `module load conda/miniforge3`. Login node reaches Hugging Face.

**Still unknown:** this account's QoS, per-user quota, internet from compute nodes.

GPU assignment rule:
- `rtx`, `gpu:1g.24gb:1` (24 GB slice): default for scoring, feature extraction, ASR, alignment.
- `rtx`, `gpu:2g.48gb:1` (48 GB slice): MuseTalk / LatentSync / Wav2Lip / Ditto inference if 24 GB is not enough.
- `h200`: only jobs that need > 48 GB (Live Avatar 14B offline, MuseTalk stage-2 fine-tune).
- Every job must fit in 12 h (QoS `general`), so long stages are split into array tasks of ≤ 6 h.

## 3. Compute budget [estimate]

| Stage | GPU type | GPU-days |
|---|---|---|
| Landmarks (MediaPipe, mostly CPU) on ~3,000 test clips + ~15 h probe data | CPU / RTX 6000 | 1 |
| Transcripts (Whisper large-v3) + forced alignment (MMS_FA) | RTX 6000 | 0.5 |
| SyncNet + StableSyncNet: 21 offsets + 2 corruptions per clip | RTX 6000 | 1 |
| Encoder features: ~10 encoders, all layers | RTX 6000 | 1 |
| Probes and statistics | CPU | 0 |
| **Paper 1 total** | | **≈ 3.5 to 5** |
| RQ3 generation, 6 models × ~1,000 clips | RTX 6000 + H200 | 6 to 10 |
| RQ4 MuseTalk fine-tune | 2 × H200 | 6 to 8 |

Basis: all Paper 1 stages are single forward passes over ~25 h of audio-video **[estimate]**. Week 1 includes a throughput probe that replaces these numbers with measured ones.

## 4. Data pull

| Set | What we take | How | Disk |
|---|---|---|---|
| MAVOS-DD `*/real/` | 300 clips per language (8 languages) for RQ1; all Hindi real for T3/T5 | HF token after accepting terms | ≈ 20 to 40 GB **[estimate]** |
| VividHead | All Hindi, Urdu, Tamil, Telugu, Malayalam clips; ~2,000 English; ~300 each of Chinese, Russian, Spanish, German, French, Arabic | **Stream each tar and extract only listed members** (no need to store 262 GB) | ≈ 15 GB **[estimate]** |
| TalkVid-Bench | All 500 clips | HF | < 5 GB |
| Model weights | SyncNet, StableSyncNet, 10 audio encoders, MediaPipe, Whisper large-v3, MMS_FA | HF / GitHub | ≈ 30 GB |

## 5. SLURM job list (Paper 1)

Partition and `gres` names are now real (see `HPC.md`). Wall times capped at 12 h by QoS `general`; J3 and J5 are split into ≤ 6 h array tasks.

| # | Job | Resources | Wall | Depends on | Output |
|---|---|---|---|---|---|
| J0 | `env_check`: `nvidia-smi -L`, conda module, HF reachability from compute node, quota | `rtx`, 1g.24gb, 15 min | 0:15 | none | `logs/env_check.txt` |
| J1 | `throughput_probe`: SyncNet, Whisper, MediaPipe, 2 encoders on 50 clips | `rtx`, 1g.24gb | 1:00 | J0 | measured seconds per clip, updated budget |
| J2 | `dl_mavos_real` | CPU, 4 cores | 6:00 | J0 | `data/mavos/{lang}/real/` |
| J3 | `dl_vividhead_select` (array, one task per tar or half-tar, streamed extraction) | CPU, 4 cores | 6:00 each | J0 | `data/vivid/{lang}/` |
| J4 | `prep_landmarks` (array over shards) | CPU 16 cores or `rtx`, 1g.24gb | 6:00 | J2, J3 | per-frame lip geometry `.npz` |
| J5 | `prep_asr_align` (array over shards) | `rtx`, 1g.24gb | 6:00 each | J2, J3 | transcripts, LID, phone timings |
| J6 | `score_sync` (array over languages) | `rtx`, 1g.24gb | 8:00 each | J4 | LSE-C/D per offset, per corruption |
| J7 | `feat_encoders` (array over 10 encoders) | `rtx`, 1g.24gb | 4:00 each | J2, J3 | layer-wise features `.npy` |
| J8 | `probes` | CPU 32 cores | 6:00 | J4, J7 | R², transfer gaps, bilabial AUC |
| J9 | `stats_rq1` (T1 to T6, cSync) | CPU 8 cores | 2:00 | J5, J6 | tables and figures |

Template (real names; QoS line to confirm):

```bash
#!/bin/bash
#SBATCH --job-name=score_sync
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --qos=general             # confirm with sacctmgr show assoc
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-7               # one task per language
#SBATCH --output=logs/%x_%A_%a.out
module load conda/miniforge3 && conda activate lipaudit
LANGS=(en hi ar de zh ro ru es)
python -m audit.score_sync --lang ${LANGS[$SLURM_ARRAY_TASK_ID]} --offsets -10:10 --corruptions shift5,swap
```

Paper 2 jobs (later): `gen_<model>` arrays on RTX 6000, `gen_liveavatar` on 1 H200, `ft_musetalk_s2` on 2 H200.

## 6. Timeline (week 1 starts Mon 19 Oct 2026)

| Week | Dates | Work | Exit check |
|---|---|---|---|
| W1 | 19 to 25 Oct | Plan approval. Faculty email. HPC: password change, J0, J1. Accept MAVOS-DD terms | Measured throughput; budget confirmed |
| W2 to W3 | 26 Oct to 8 Nov | J2, J3 downloads; build per-language clip lists; re-run language ID; J4, J5 | Balanced test pool frozen and hashed |
| W4 to W6 | 9 to 29 Nov | J6, J9: tests T1 to T6, cSync | **Gate A:** language effect present? If null, reframe as validation; RQ2 becomes the lead |
| W7 to W8 | 30 Nov to 13 Dec | Light weeks (exams). J7 runs in the background | Features extracted |
| W9 to W11 | 14 Dec to 3 Jan | J8 probes, layer curves, bilabial AUC | **Gate B:** clear encoder ranking by transfer gap |
| W12 to W13 | 4 to 17 Jan | Mini-RQ3: MuseTalk (whisper-tiny) vs FlashHead (English wav2vec2) on ~100 clips per language | One validation figure |
| W14 to W16 | 18 Jan to 7 Feb | Write 4 pages + references. Faculty review by Wed 27 Jan. Release code | Draft approved |
| W17 | 8 to 14 Feb | **Submit Interspeech, Wed 10 Feb** | Submitted |
| after | Feb onwards | RQ3 full + RQ4 for Paper 2 | |

## 7. Decision rules (fixed in advance)

- **Bias declared** for a language only if T3's coefficient has a 95% CI excluding 0 **and** T1 or T2 is worse than English by more than its bootstrap CI.
- **Language label kept** only if Whisper large-v3 and MMS-LID agree.
- **Dravidian** results reported pooled unless a single language has ≥ 150 clips.

## 8. Approval checklist

- [ ] Direction approved (judge audit + encoder probes, Interspeech first)
- [ ] Data sources approved (VividHead, MAVOS-DD, TalkVid-Bench; NPTEL only if YouTube downloads are allowed)
- [x] HPC details supplied (22 Oct 2026, `HPC.md`; QoS and quota still to confirm)
- [ ] Faculty adviser informed
