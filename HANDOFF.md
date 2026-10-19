# Handoff

Last updated: 19 Oct 2026. Branch: `claude/exciting-goldberg-2yq8sn`.

## Status

- **Phase:** plan re-scoped, **waiting for approval of `PLAN.md` v3** (checklist in Section 9). No code or jobs yet.
- **Direction:** 6-week Deep Learning course project (19 Oct to 29 Nov 2026): a Hindi and Hinglish teaching test set (100 to 150 clips), zero-shot Wav2Lip, MuseTalk 1.5 and LatentSync 1.6 on RTX 6000, a Hindi-aware sync judge (StableSyncNet fine-tune + viseme head), a LatentSync stage-2 fine-tune on one H200, and Sync-C, LSE-D, FVD plus 10 native-speaker ratings.
- **Compute estimate:** RTX 6000 ≈ 30 to 57 GPU-hours, H200 ≈ 24 to 48 GPU-hours, before a 25% margin **[estimate]**; per-stage table in PLAN.md Section 6.
- **Overlap check (RESEARCH.md Section 0):** PVSync (2610.09223) is an English-only learned judge with viseme scoring; it overlaps in method, not in language or data, and has no code yet. TalkVid-Bench has 12 Hindi clips (counted): use for de-duplication and an out-of-domain check only.
- **Paused:** the Interspeech audit plan, in `archive/PLAN_interspeech_v2.md`. The test set, offset tests and Hindi judge are reusable for it.
- **HPC context:** `~/.claude/context/hpc.md` now exists (admin note of 19 Oct 2026) and is the source for HPC rules. CLAUDE.md summarises it.

## Rethink in progress (19 Oct 2026, second session)

Owner's feedback: 4 to 6 weeks is fine, show something early; downloads of NPTEL / CC BY lectures permitted; doubts about the rating study; wants Claude to run HPC jobs without the owner in the loop; asked whether this is a real gap.

- **Gap check** (RESEARCH.md 0.3b): Sarvam, NeuralGarage and TrueFan ship closed Hindi lip-sync; AI4Bharat has nothing for lip-sync. Generation is largely handled; an open, neutral Hindi lip-sync benchmark and a fairness check of the SyncNet judge are missing.
- **Proposed reframe (awaiting owner decision):** lead with the open benchmark + judge-fairness test; demote the LatentSync fine-tune to a stretch goal. First result in week 1: SyncNet offset recovery on real Hindi vs English MAVOS-DD clips (≈ 1 to 2 RTX 6000 hours [estimate], no generation, no raters).
- **HPC autonomy design (awaiting approval, no code yet):** this cloud container cannot reach `hpc.plaksha.edu.in` (proxy returns 502). Use GitHub as the mailbox: Claude pushes job files to a queue folder; a small runner on the HPC login node (cron or scrontab, every 5 min) pulls, checks an allowlist and resource caps, runs `sbatch`, and pushes logs and results back. A fine-grained GitHub token for this repo only lives on the HPC. Optional: `claude remote-control` in tmux on the login node for interactive debugging.

## Next 3 steps (after approval)

1. **W1, HPC probe:** `env_check` and `throughput_probe` (all three models on 10 clips, 50 LatentSync fine-tune steps on H200); replace the Section 6 guesses with measured speeds.
2. **W1 to W2, test set:** shortlist Hindi-medium NPTEL and CC BY lectures, cut 5 to 10 s face-visible clips, label Hindi vs Hinglish (CMI + owner check), de-duplicate against TalkVid IDs, freeze and hash the list.
3. **W2 to W3, training pool and zero-shot:** pull MAVOS-DD Hindi real and VividHead Hindi, run LatentSync filters, then the zero-shot runs and metrics.

## Open questions (for the owner)

1. **Course:** final deadline, report format and length, team size, and whether the course allows the same work to go into a later paper.
2. **Test-set source:** may we download NPTEL lectures and CC BY YouTube lectures, and from where (laptop or HPC login node)? Do you know Hindi-medium NPTEL courses or teachers to start the shortlist?
3. **Raters:** can you find 10 native Hindi volunteers for two 30-minute sessions in W5? Who is the faculty contact to ask about IRB for a volunteer rating study?
4. **HPC unknowns** (from hpc.md): max job length, home and scratch quotas, internet on compute nodes, containers. Please paste the output of `sinfo -o "%P %G %l %D %c %m"` and `df -h ~ /scratch 2>/dev/null` from the login node. Never paste your password.
5. **Hugging Face:** accept MAVOS-DD terms at https://huggingface.co/datasets/unibuc-cs/MAVOS-DD and store a read token on the HPC in `~/.cache/huggingface/token` (never in this repo).

## Files

| File | Purpose |
|---|---|
| `PLAN.md` | v3 plan to approve: deliverables, test set, protocol, ratings, GPU hours, timeline, decision rules |
| `RESEARCH.md` | Section 0: PVSync and TalkVid-Bench overlap, facts for v3. Sections 1 to 8: paused audit research |
| `CLAUDE.md` | Working rules for any agent in this repo |
| `archive/` | Paused Interspeech plan (v2), funded v1 research and plan, first zero-budget draft |

## Links

- Overlap: [PVSync 2610.09223](https://arxiv.org/abs/2610.09223) · [TalkVid 2508.13618](https://arxiv.org/abs/2508.13618) · [TalkVid on HF](https://huggingface.co/datasets/FreedomIntelligence/TalkVid)
- Models: [LatentSync](https://github.com/bytedance/LatentSync) · [MuseTalk](https://github.com/TMElyralab/MuseTalk) · [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) · [syncnet_python](https://github.com/joonson/syncnet_python)
- Data: [MAVOS-DD](https://huggingface.co/datasets/unibuc-cs/MAVOS-DD) · [VividHead](https://huggingface.co/datasets/Soul-AILab/VividHead) · [NPTEL](https://nptel.ac.in)
- HPC: [SLURM script builder](https://kestrel-lab.github.io/slurm-builder/)
- Repo: https://github.com/GM-Andy/indic-talk/tree/claude/exciting-goldberg-2yq8sn
