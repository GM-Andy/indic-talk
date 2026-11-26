# Connect to the Plaksha HPC and start the agent (15 minutes, one time)

The plan: run Claude Code **on the HPC login node itself**, inside `tmux`. The agent then has a normal shell there: it can run `sbatch`, read logs and push to GitHub. `tmux` keeps it running after you close your laptop.

You type everything below. The agent never sees your password.

---

## Terminal 1: your laptop (PowerShell or Windows Terminal)

```bash
ssh firstname.lastname@hpc.plaksha.edu.in
```
Use your HPC username (sometimes with a batch suffix, for example `.ug24`). Type your password when asked. You are now on the login node (`master1`).

## Same terminal, now on the HPC

**1. Start a session that survives disconnects**
```bash
tmux new -s indicsync
```
(If `tmux` is missing, use `screen -S indicsync` instead.)

**2. Give the HPC write access to the repo (once)**
```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C plaksha-hpc
cat ~/.ssh/id_ed25519.pub
```
Copy the line it prints (it is a public key, safe to share). In your browser: github.com/GM-Andy/indic-talk → Settings → Deploy keys → Add deploy key → paste → tick **Allow write access** → Add.

```bash
ssh -T git@github.com
```
Type `yes` if asked. Success: "You've successfully authenticated".

**3. Get the code**
```bash
cd /scratch/$USER
git clone git@github.com:GM-Andy/indic-talk.git
cd indic-talk
git checkout causal-study
```

**4. Install Claude Code (once)**
```bash
curl -fsSL https://claude.ai/install.sh | bash
source ~/.bashrc
claude --version
```

**5. Start the agent**
```bash
claude
```
First time only: it asks you to log in. It prints a link. Open that link in your laptop's browser, approve, and paste the code back if asked.

**6. Give it the job.** Paste this as the first message:
```
Read hpc_next/HPC_AGENT_PROMPT.md and hpc_next/HPC.md and follow the prompt exactly. Start with Step 0. Stop and tell me before anything that needs my password or a token.
```

**7. Leave it running:** press `Ctrl+b`, then `d`. You can close the laptop.

**8. Come back later**
```bash
ssh firstname.lastname@hpc.plaksha.edu.in
tmux attach -t indicsync
```

---

## If something goes wrong

| Problem | Fix |
|---|---|
| `Permission denied (publickey)` on git | The deploy key was not added, or "Allow write access" was not ticked |
| `claude: command not found` | Run `source ~/.bashrc`, or open a new tmux window (`Ctrl+b`, then `c`) |
| Install script blocked | Run `module load nodejs` if it exists, then `npm install -g @anthropic-ai/claude-code` |
| Jobs stay `PENDING` for long | Normal under the `general` QoS (1 GPU job at a time). Check with `squeue -u $USER` |
| You lost the session | `tmux ls` lists sessions; `tmux attach -t indicsync` |

## What the agent will do on its own
Check the cluster, load `module load conda/miniforge3`, build the environment, download clips on the login node, submit GPU jobs to `--partition=rtx --gres=gpu:1g.24gb:1`, watch them with `squeue`, and push results to the `causal-study` branch. You only step in when it asks.
