# hpc_next: causal test of "slow lips cause the Japanese penalty"

Start here:
1. Humans: `HPC_CONNECT.md` (how to log in and start the agent on the HPC).
2. Agent: `HPC_AGENT_PROMPT.md` (the full run spec; it wins on any conflict).
3. Why this design: `CAUSAL_STUDY_DESIGN.md`. Cluster facts: `HPC.md`.

Run order (details in the prompt): 00_check → 02_env → 01_download → 10_asd → 06_preprocess → 07_interventions → 08_judges → 09_phonetic → 11_multitalk (optional) → 05_analyse.

Inputs at the repo root: `team_per_clip.csv` (2,555 audited clips) and `articulation/` (Experiments 2 and 3 code and results on 236 clips).
Hard cap: 2 GPU hours in total. Partition `rtx`, GPU slice `gpu:1g.24gb:1`. Never the H200.
