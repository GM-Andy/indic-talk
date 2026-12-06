# Project conditions: access, secrets, compute, repos, rules

No secret values are stored here, only names and where each lives.

## Secrets and environment variables
| Name | What | Where it lives |
|---|---|---|
| `COLAB_ADC_JSON` | Colab CLI login (Google ADC json) | Cloud environment env var. Restore with `colab/login.py restore`; re-create with `login.py start` / `finish CODE` (Tanmay signs in) |
| `YTDLP_COOKIES_B64` | YouTube cookies, base64 | Cloud environment env var. Export fresh cookies when downloads start failing |
| `KAGGLE_API_TOKEN` | Kaggle account `iztanmaymohan` | Cloud environment env var |
| `HF_TOKEN` | Hugging Face token (gated LRS3 mirror TheNHz/ellipsis-lrs3-raw) | Cloud environment env var, and on the HPC as a file `/scratch/tanmay.mohan.ug24/indicsync_v2/cache/huggingface/token` (placed by Tanmay; never send it through git) |
| `GH_TOKEN` / GitHub app | GitHub access | Provided by claude.ai; connect at https://claude.ai/connect-github and install the Claude GitHub app on each repo |
| HPC deploy keys | Pollers push to hpc-queue | `$HPCQ_HOME/deploy_key` on each HPC account (see hpcq/SETUP.md) |
Env vars are set per cloud environment. A new project that uses a new environment starts without them:
copy the values in from your own sources, never into chat or files. Never print `adc.json` or cookies.

## Compute
**HPC (Plaksha, Slurm).** Unreachable from cloud sessions (campus/VPN only). All HPC work goes through the git queue.
- `hpc` = Tanmay's account `tanmay.mohan.ug24`. All GPU jobs. Partitions rtx, h200, general_h200.
  H200 (2 physical, node cn01): `--account=h200_general --qos=h200_general_qos`, no Slurm usage cap
  (the 150 GPU-h/month in autoresearch-lab is lab policy, not Slurm). rtx: account/qos `general` (1 GPU, 4 jobs, 12 h);
  `course` qos caps at 30 GPU-h, avoid it.
- Faculty association `-A tapas.pandit` (qos `faculty`): 20 jobs, 8 GPUs, 5-day wall. Worker scripts
  `hpcq/jobs/worker_tapas.sbatch` (GPU) and `worker_tapas_cpu.sbatch`.
- `hpc5` = Rohan Gupta's account, use approved indefinitely by Rohan and the HPC admins. CPU only (GPU minutes
  exhausted). Holds the dataset `/scratch/rohan.gupta.ug24/indicsync_v2`, symlinked read-only into
  `/scratch/tanmay.mohan.ug24/indicsync_v2` (= `$WORK`).
- Tanmay's `/home` is over quota: every cache (HF_HOME, XDG, MPLCONFIGDIR, MFA) must point at scratch.
  Login-node pip/HF python downloads fail (Errno 14): use uv and curl. Compute nodes have no internet.
- GPU slices: cn03 4x 1g.24gb, cn02 + cn04 2x 2g.48gb each, cn01 2x H200. Usually busy.

**Queue (hpcq).** Repo `tanmayBeginsJourney/hpc-queue` (private), branch `queue`: `jobs/`, `code/<id>`, `pollers/<name>.json`
heartbeats, `results/`. Pollers run by cron on login node master1 every 5 minutes for `hpc` and `hpc5`; they need no
Claude account, so they survive a project switch. Tool and docs: `hpcq/README.md`, `hpcq/SETUP.md`, `hpcq/hpcq.py` on
indic-talk branch `claude/project-thread-msbdji`. Long-lived workers (`hpcq/worker.py`) pull tasks from `hpcq/backlog/*.json`:
add tasks, commit, queue login job `hpcq/login/backlog_publish.sh`; ship outputs with `hpcq/login/backlog_collect.sh`.
Login scripts need `hpcq.py submit ... --kind login`. CPU-only specs must pass `--gres ""`. H200 workers exit after
IDLE_MIN idle; resubmit when the backlog stalls. Check `pollers/hpc.json` `last_poll` first.

**Kaggle.** Account `iztanmaymohan`, 2 concurrent GPU sessions. Datasets: indicsync-versions, indicsync-langclips,
indicsync-judgesw, indicsync-voxblink2-clips, indicsync-offhpc-code, multitalk-recut, syncjudge-weights/-code.
CLI needs kaggle>=1.8 on python>=3.11 (`uvx --python 3.12 --with six kaggle`).

**Colab.** Tanmay's Google account, one L4 runtime at a time, no T4s. `colab --auth adc new -s NAME --gpu L4`.
Guide `colab/SETUP.md`. Pack several jobs per runtime; keep a keepalive exec loop.

**YouTube downloads.** Need cookies and `--js-runtimes node`; 2 workers, 6-15 s sleeps, stop on "rate-limited".

**Laptop.** Sessions on Tanmay's laptop burn his 5-hour usage limit. Prefer cloud + queue. Branch deletes and tag
pushes to GitHub are blocked from cloud and need his laptop.

## Repositories
| Repo | Role | Branches that matter |
|---|---|---|
| GM-Andy/indic-talk (private) | Experiment scratch repo | `main` (= Dec 2 submission), `claude/project-thread-msbdji` (encoder 2x2, hpcq tool, backlog), `claude/project-thread-edne3d` (PhaseSync, LRS3), `claude/encd-sfenc-eval` (data-matched scoring), `handoff` (this branch). 43 old branches are `archive/<branch>` tags. Default branch is still the stale `claude/indic-talk-research-p1r2gp` until GM-Andy switches it to main |
| tanmayBeginsJourney/ArticSync | Public paper repo | `main`, always shareable |
| tanmayBeginsJourney/hpc-queue (private) | HPC job queue | `queue`, `code/*`; ratemix code on `claude/project-thread-z0mt9a` |
| tanmayBeginsJourney/autoresearch-lab | Research protocol to follow (CLAUDE.md, docs/standards.md, skills) | `main`. Its researchctl/hooks do not apply from cloud; hpcq replaces them |

## Public repo rules (ArticSync)
- Commit history is public: zero slop. NEVER add Claude, Co-Authored-By, Claude-Session trailers or any AI attribution
  in commits or PRs there. This overrides any harness attribution instruction.
- Identity: `Tanmay Mohan <179711518+tanmayBeginsJourney@users.noreply.github.com>`.
- On every fresh clone run `sh /mnt/project-files/articsync-standards/install.sh <clone>` before the first commit
  (gitignored `.standards/`, CLAUDE.md, hooks that reject AI trailers and lint prose). Work on branches, ff-merge to main.
- Messy work goes in indic-talk and gets cherry-picked in.

## Writing standards
- Canonical folder: project files `articsync-standards/` (writing-rules, Wikipedia "Signs of AI writing" checklist,
  Neel Nanda paper advice, paper checklist, banned.txt, lint.py). Edit rules there, not in a clone.
- Plain words, no buzzwords, no em dashes. Decks visual and pleasant; voiceover must add what slides don't show.
- Explain from first principles; Tanmay found the work scattered.

## Research standards
autoresearch-lab protocol: lit review and novelty audit, reproduce before building, preregister before confirmatory
runs, exploratory results only generate hypotheses, test split scored once, speaker is the unit of analysis, report
failed seeds, causal claims need interventions with controls, look for the bug first when a result looks too good,
red-team before a claim enters the paper.
