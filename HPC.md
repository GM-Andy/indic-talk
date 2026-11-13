# Plaksha HPC facts

Source: owner ran `sinfo`, `sacctmgr`, `df`, `curl`, `module avail` on the login node `master1`, 22 Oct 2026. Lines marked [estimate] are my reading of that output, not confirmed.

## Nodes and partitions

| Node | Partition | GRES (as SLURM names it) | CPUs | RAM |
|---|---|---|---|---|
| cn01 | `h200` | `gpu:nvidia_h200_nvl:2` | 128 | 770 GB |
| cn02 | `rtx` (default) | `gpu:2g.48gb:2` | 128 | 512 GB |
| cn03 | `rtx` (default) | `gpu:1g.24gb:4` | 128 | 512 GB |
| cn04 | `rtx` (default) | `gpu:1` (no type name) | 128 | 384 GB |

Partition time limit is 7 days on both. Effective limit comes from the QoS (below).

Reading of the GRES names [estimate]: `2g.48gb` and `1g.24gb` are MIG slice names, so the "RTX 6000" cards are likely 96 GB RTX PRO 6000 (Blackwell) GPUs split into 48 GB and 24 GB slices; cn04 is one unsplit card. Confirm with `nvidia-smi -L` inside a job.

## QoS (limits per user)

| QoS | Max wall | Max GPUs per user |
|---|---|---|
| `general` | 12:00:00 | 1 |
| `course` | 1-12:00:00 | 1 |
| `scavenger` | 04:00:00 | not set |
| `rfphd` | 5 days | 4 |
| `faculty` | 5 days | 8 |
| `paid` | 7 days | 8 |
| `normal` | 00:00:00 (shown as zero) | not set |

Which QoS this account may use is **not yet known**. Most likely `general` (12 h, 1 GPU at a time) [estimate].

## Storage

| Path | Size | Free | Notes |
|---|---|---|---|
| `/home` | 48 TB | 39 TB | Lustre (`o2ib`) |
| `/scratch` | 223 TB | 200 TB | Lustre; use `/scratch/$USER` for data |

Per-user quota: `quota` printed nothing. Check with `lfs quota -h -u $USER /home` and `/scratch`. Purge policy for scratch unknown.

## Software

- No conda on PATH. Modules available: `conda/miniforge3`, `python/3.15.5`, `cmake/4.3.2`, `spack/1.1.1`, `jupyter/shared`, GNU 15 + OpenMPI 5.
- System Python 3.9.21 (too old; use the conda module).
- Internet from the login node: `huggingface.co` returns HTTP 200. Compute nodes: unknown.

## Consequences for PLAN.md

1. Use `--partition=rtx --gres=gpu:1g.24gb:1` for almost all Paper 1 jobs. 24 GB fits SyncNet, Whisper large-v3, MediaPipe and every audio encoder in the plan [estimate]; cn03 has 4 such slices, so these jobs queue fastest.
2. Use `gpu:2g.48gb:1` only when a job needs more than 24 GB; use `h200` only for jobs needing more than 48 GB.
3. Under `general`, each job must finish in 12 h and only 1 GPU job runs at a time. Array jobs will run one task after another. Paper 1's 3.5 to 5 GPU-days becomes about 4 to 6 calendar days of queue time [estimate].
4. Jobs planned at 12:00 (J3, J5) must be split into shorter array tasks (target 6 h each) so they never hit the wall limit.
5. Downloads (J2, J3) can run on the login node or a CPU job if compute nodes lack internet.

## Still to check (one paste, owner)

```bash
sacctmgr show assoc user=$USER format=User,Account,Partition,QOS%40,DefQOS
lfs quota -h -u $USER /home; lfs quota -h -u $USER /scratch
scontrol show partition rtx | grep -E "QoS|AllowQos|DefaultTime"
```

After PLAN.md approval, J0 (`env_check`) covers the rest: `nvidia-smi -L` on a slice and internet access from a compute node.
