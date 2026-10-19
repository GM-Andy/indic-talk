# Handoff

Last updated: 19 Oct 2026. Branch: `claude/indic-talk-research-p1r2gp`.

## Status

- **Phase:** research done, plan written, **waiting for approval of `PLAN.md`**. No code or jobs yet.
- **Direction:** zero-budget audit paper for Interspeech 2027 (10 Feb): (1) is the lip-sync judge (SyncNet) fair across languages, (2) which talking-head audio encoders carry lip information that transfers to Hindi and Dravidian speech. Uses only public data (VividHead, MAVOS-DD, TalkVid-Bench) and the Plaksha HPC.
- **Superseded:** funded IndicTalk benchmark plan (needed ≈ ₹2.8 lakh). Kept in `archive/`.
- **HPC context file:** `~/.claude/context/hpc.md` was requested but **does not exist in this cloud container**. HPC facts come from the IT announcement screenshot: 2 × RTX 6000 48 GB, 2 × H200 141 GB, login `hpc.plaksha.edu.in`, SLURM.

## Next 3 steps (after approval)

1. **HPC check (W1):** run `env_check` and `throughput_probe` (PLAN.md J0, J1); replace the compute estimates with measured numbers.
2. **Data pull (W2 to W3):** MAVOS-DD real clips and selected VividHead clips via streamed tar extraction; build and hash per-language clip lists; re-run language ID.
3. **RQ1 first results (W4 to W6):** SyncNet offset recovery and discrimination per language (tests T1, T2), then T3 to T6 and the calibrated score.

## Open questions (for the owner)

1. HPC details: please run on the login node and paste the output:
   `sinfo -o "%P %G %l %D %c %m"` · `sacctmng show qos` (or the user-guide limits) · `df -h ~ /scratch 2>/dev/null` · `curl -sI https://huggingface.co | head -1` · `module avail 2>&1 | head -40` · `which conda`
   Or recreate `~/.claude/context/hpc.md` with partition names, gres names, time limits, quotas, scratch path, and whether compute nodes have internet.
2. Hugging Face: create an account (if needed), accept MAVOS-DD terms at https://huggingface.co/datasets/unibuc-cs/MAVOS-DD, and put a read token in `~/.cache/huggingface/token` on the HPC. Never commit tokens or the HPC password to this repo.
3. Storage: is ≈ 100 GB of working space available (home or scratch)?
4. Faculty: who is the adviser, and can they confirm that public-data-only work needs no IRB?
5. Venue: confirm Interspeech 2027 as the first target.
6. NPTEL: is downloading from YouTube allowed on the HPC? (Optional data; skip if unsure.)

## Files

| File | Purpose |
|---|---|
| `PLAN.md` | Plan to approve: deliverables, compute, data, SLURM jobs, timeline, decision rules |
| `RESEARCH.md` | Evidence: whitespace check, data inventory with counts, hypotheses, metrics |
| `CLAUDE.md` | Working rules for any agent in this repo |
| `archive/` | Funded v1 research and plan, first zero-budget draft |

## Links

- Datasets: [VividHead](https://huggingface.co/datasets/Soul-AILab/VividHead) · [MAVOS-DD](https://huggingface.co/datasets/unibuc-cs/MAVOS-DD) · [TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid)
- Closest prior work: [AV-sync metric audit 2608.25157](https://arxiv.org/abs/2608.25157) · [PVSync 2610.09223](https://arxiv.org/abs/2610.09223) · [SSL articulatory probing 2606.31527](https://arxiv.org/abs/2606.31527) · [From Tokens to Faces 2606.13630](https://arxiv.org/abs/2606.13630) · [MAVOS-DD paper 2505.11109](https://arxiv.org/abs/2505.11109)
- Tools: [syncnet_python](https://github.com/joonson/syncnet_python) · [LatentSync](https://github.com/bytedance/LatentSync) · [MuseTalk](https://github.com/TMElyralab/MuseTalk) · [SLURM script builder](https://kestrel-lab.github.io/slurm-builder/)
- Repo: https://github.com/GM-Andy/indic-talk/tree/claude/indic-talk-research-p1r2gp
