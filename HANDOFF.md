# Handoff

Last updated: 22 Oct 2026. Branch: `claude/beautiful-hopper-3h0pfy`.

## Status

- **Phase:** research done, plan written, **waiting for approval of `PLAN.md`**. No code or jobs yet.
- **Direction:** zero-budget audit paper for Interspeech 2027 (10 Feb): (1) is the lip-sync judge (SyncNet) fair across languages, (2) which talking-head audio encoders carry lip information that transfers to Hindi and Dravidian speech. Uses only public data (VividHead, MAVOS-DD, TalkVid-Bench) and the Plaksha HPC.
- **Superseded:** funded IndicTalk benchmark plan (needed ≈ ₹2.8 lakh). Kept in `archive/`.
- **HPC facts measured 22 Oct 2026:** see `HPC.md`. Partitions `rtx` (default, GPUs exposed as 24 GB and 48 GB slices) and `h200`; QoS `general` = 12 h, 1 GPU per user; data in `/scratch/$USER`; conda via `module load conda/miniforge3`; login node reaches Hugging Face. PLAN.md Sections 2 and 5 updated with real names.
- **Remote access:** `hpc.plaksha.edu.in` resolves only inside campus, so cloud agents cannot SSH in. Owner is installing the Termalin agent rootless (`~/.local/bin/termalin-agent`, run in `tmux` session `termalin`) so agents can run commands through the Termalin connector. The official installer needs root and was not used. Never commit Termalin tokens.

## Next 3 steps (after approval)

1. **HPC check (W1):** run `env_check` and `throughput_probe` (PLAN.md J0, J1); replace the compute estimates with measured numbers.
2. **Data pull (W2 to W3):** MAVOS-DD real clips and selected VividHead clips via streamed tar extraction; build and hash per-language clip lists; re-run language ID.
3. **RQ1 first results (W4 to W6):** SyncNet offset recovery and discrimination per language (tests T1, T2), then T3 to T6 and the calibrated score.

## Open questions (for the owner)

1. HPC: mostly answered (`HPC.md`). Still needed: this account's QoS and per-user quota (three commands at the end of `HPC.md`), and internet from compute nodes (J0).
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
| `HPC.md` | Measured cluster facts: partitions, GRES names, QoS limits, storage, modules |
| `CLAUDE.md` | Working rules for any agent in this repo |
| `archive/` | Funded v1 research and plan, first zero-budget draft |

## Links

- Datasets: [VividHead](https://huggingface.co/datasets/Soul-AILab/VividHead) · [MAVOS-DD](https://huggingface.co/datasets/unibuc-cs/MAVOS-DD) · [TalkVid](https://huggingface.co/datasets/FreedomIntelligence/TalkVid)
- Closest prior work: [AV-sync metric audit 2608.25157](https://arxiv.org/abs/2608.25157) · [PVSync 2610.09223](https://arxiv.org/abs/2610.09223) · [SSL articulatory probing 2606.31527](https://arxiv.org/abs/2606.31527) · [From Tokens to Faces 2606.13630](https://arxiv.org/abs/2606.13630) · [MAVOS-DD paper 2505.11109](https://arxiv.org/abs/2505.11109)
- Tools: [syncnet_python](https://github.com/joonson/syncnet_python) · [LatentSync](https://github.com/bytedance/LatentSync) · [MuseTalk](https://github.com/TMElyralab/MuseTalk) · [SLURM script builder](https://kestrel-lab.github.io/slurm-builder/)
- Repo: https://github.com/GM-Andy/indic-talk/tree/claude/indic-talk-research-p1r2gp
