# Handoff

Last updated: 19 Oct 2026. Branch: `claude/exciting-goldberg-2yq8sn`. Results branch (written by the HPC runner): `hpc-results`.

## Status

- **Plan:** PLAN.md v4 approved 19 Oct 2026: test whether SyncNet is fair to Hindi (Phase A), find out why (Phase B, Hinglish code-switch test), build an open Hindi/Hinglish benchmark (Phase C), optional LatentSync fine-tune and a 5-person A/B check (Phase D).
- **Code (done, tested):** `lipaudit/` (decoding, S3FD face crops in syncnet_python geometry, SyncNet embeddings, offset recovery, discrimination, speaker-bootstrap stats), `scripts/` (data prep, embedding, analysis, regression, plots, Whisper word timestamps, code-switch analysis), `hpc/` (GitHub-mailbox runner), `jobs/queue/` (j000 to j007). `python tests/test_offsets.py` and `bash tests/runner_sim.sh` pass.
- **Pilot (done in the cloud, CPU):** TalkVid-Bench, 195 clips, 15 languages, 0 failures. See `results/pilot_talkvid_bench/` and the summary below.
- **HPC:** not yet connected. Waiting for the owner's one-time runner setup (hpc/README.md). The cloud container cannot reach the HPC (re-tested 19 Oct: no route, no ssh client) or download from YouTube. Claude never logs in with the owner's password; the runner is the only path.
- **Cluster facts (admin's Slurm reference, from the owner, 19 Oct):** owner is on the general tier: partition `rtx`, GPU slices `gpu:1g.24gb` (4 on cn03) and `gpu:2g.48gb` (2 on cn02), 12 h per job, 1 GPU, 2 running jobs, preemptible by higher tiers. No h200 access. `runner.conf.example` is pre-filled with these values.
- **Not yet built:** the StableSyncNet second judge (PLAN A4; needs LatentSync's InsightFace alignment, to be set up as an HPC job after Phase A), Phase C generator runs.
- **Literature:** LITERATURE.md (prerequisites, reading order, gap analysis, nuances, tools).

## Pilot result (TalkVid-Bench, 12 Hindi vs 15 English clips)

Full write-up: `results/pilot_talkvid_bench/README.md`.
- English has the highest SyncNet confidence (Sync-C 7.51) of all 15 languages; 12 of 14 others are significantly lower on real, in-sync speech.
- Hindi: Sync-C 5.89 (−1.6 vs English; −1.8 after face-size and voicing controls, CI −3.0 to −0.6). Timing is nearly intact (1 s windows: offset found 0.99 vs 0.98). So the Hindi gap sits in the confidence scale.
- Japanese, French, German and Chinese also lose timing accuracy on 0.5 s windows.
- At a Sync-C ≥ 4 filter: English 93% kept, Hindi 83%, Japanese 33% (only Japanese significant at this sample size).
- Pilot only: 10 to 15 clips per language. Gate A is decided on the TalkVid run (j005/j007).

## Next 3 steps

1. **Owner:** do the runner setup in `hpc/README.md` (deploy key, `bash hpc/install.sh`, one cron line). About 15 minutes.
2. **Claude, as soon as `hpc-results` shows j000:** read `results/j000-env-check/env_check.txt` (quotas, internet, software), fix anything that breaks j001, and watch j001 to j003.
3. **Claude, after j005 / j007:** Phase A on ≈ 2,400 Hindi and English TalkVid clips, Gate A decision, then j006 (Hinglish code-switch test).

## Open questions (for the owner)

1. Tell me if `scrontab` and `crontab` are both disallowed on the login node.
2. If YouTube blocks the HPC as well, a cookies file is needed (hpc/README.md step 5).
3. Which 5 native Hindi speakers could do a 15-minute A/B task in week 5? (Phase D, optional.)
4. Phase D (fine-tune) on the general tier means 12 h chunks on a 48 GB slice at 256 px. Is there a faculty member who could grant faculty QoS for an H200 run? Only needed in week 5.

## Files

| File | Purpose |
|---|---|
| `PLAN.md` | v4 plan (approved) |
| `RESEARCH.md` | Evidence: overlap checks, who does Hindi lip-sync, TalkVid counts, older audit research |
| `LITERATURE.md` | Reading guide and literature review |
| `hpc/README.md` | How the runner works and the owner's setup steps |
| `results/` | Small result files from cloud runs (pilot) |
| `archive/` | Earlier plans (v1 funded, v2 Interspeech, v3 course) |

## Links

- Data: [TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid) · [MAVOS-DD](https://huggingface.co/datasets/unibuc-cs/MAVOS-DD) · [VividHead](https://huggingface.co/datasets/Soul-AILab/VividHead)
- Judge and models: [syncnet_python](https://github.com/joonson/syncnet_python) · [LatentSync](https://github.com/bytedance/LatentSync) · [MuseTalk](https://github.com/TMElyralab/MuseTalk) · [Wav2Lip](https://github.com/Rudrabha/Wav2Lip)
- Closest papers: [PVSync 2610.09223](https://arxiv.org/abs/2610.09223) · [AV-sync metric audit 2608.25157](https://arxiv.org/abs/2608.25157) · [MuEx 2510.06612](https://arxiv.org/abs/2510.06612) · [TalkVid 2508.13618](https://arxiv.org/abs/2508.13618)
- Repo: https://github.com/GM-Andy/indic-talk/tree/claude/exciting-goldberg-2yq8sn
