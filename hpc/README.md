# HPC runner: how Claude runs jobs on the Plaksha HPC without you in the loop

## Why it works this way

The cloud session where Claude runs cannot reach `hpc.plaksha.edu.in` (tested 19 Oct 2026: the proxy returns 502). So the two sides never talk directly. GitHub sits in the middle as a mailbox:

```
Claude (cloud)                         GitHub                          HPC login node
--------------                         ------                          --------------
writes jobs/queue/<id>.sbatch  --push-> code branch  --pull every 5 min--> runner.sh
                                                                           | checks policy
                                                                           | sbatch (or runs login job)
reads status/ and results/  <--pull--  hpc-results  <--push------------- copies small result files
```

Each job id runs once. A job is a normal SLURM script with two extra comment lines:

```bash
# lipaudit: kind=rtx            # login | cpu | rtx | h200_training
# lipaudit: after=j001-setup-env  # optional: wait until these jobs COMPLETED
#SBATCH --gres=@RTX_GRES@       # placeholders are filled from your runner.conf
```

## What the runner refuses

- jobs without `kind`, without `--time`, or with `--wrap`, `--uid`, `--gid`, `--exclusive`
- more than `MAX_GPUS` GPUs, more than `MAX_ACTIVE` jobs at once
- GPU jobs over `MAX_HOURS_RTX`; H200 jobs unless `kind=h200_training` and under `MAX_HOURS_H200` (hpc.md: H200 only for real training)
- anything at all while `~/.lipaudit/STOP` exists (your kill switch) or `jobs/STOP` exists in the repo (Claude's)

It copies back only small text, CSV, JSON and image files (under 2 MB each, never videos or embeddings), and redacts anything shaped like a GitHub or Hugging Face token before pushing.

**Trust boundary, stated plainly:** a job is code that runs under your HPC account. Anyone who can push to the code branch can run code there. Keep write access to the repo limited to yourself (Claude pushes through your GitHub connection).

## One-time setup (about 15 minutes)

1. **Log in and get the code**
   ```bash
   ssh <username>@hpc.plaksha.edu.in
   git clone https://github.com/GM-Andy/indic-talk.git ~/indic-talk-setup
   cd ~/indic-talk-setup && git checkout claude/exciting-goldberg-2yq8sn
   ```

2. **Give the HPC push access to this one repo only.** Recommended: a deploy key (it works for this repo and nothing else).
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/lipaudit_deploy -N "" -C "plaksha-hpc-runner"
   cat ~/.ssh/lipaudit_deploy.pub
   ```
   On GitHub: repo `GM-Andy/indic-talk` → Settings → Deploy keys → Add deploy key → paste the `.pub` line → tick **Allow write access**. Then on the HPC:
   ```bash
   cat >> ~/.ssh/config <<'EOF'
   Host github-lipaudit
     HostName ssh.github.com
     Port 443
     User git
     IdentityFile ~/.ssh/lipaudit_deploy
     IdentitiesOnly yes
   EOF
   ssh -T github-lipaudit   # should greet you; port 443 works even where port 22 is blocked
   ```
   The private key stays on the HPC. Never paste it anywhere.

3. **Install the runner**
   ```bash
   bash hpc/install.sh
   nano ~/.lipaudit/runner.conf
   ```
   In `runner.conf` set `REPO_URL="github-lipaudit:GM-Andy/indic-talk.git"`, and set `WORK_DIR` to scratch if home is small (data, weights and caches go there; about 60 GB at full size [estimate]).

4. **Run it once by hand, then schedule it**
   ```bash
   bash ~/.lipaudit/runner.sh; tail ~/.lipaudit/runner.log
   scrontab -e    # or: crontab -e   and add the line below
   */5 * * * * bash $HOME/.lipaudit/runner.sh
   ```
   The first run starts `j000-env-check` (a read-only survey of partitions, GPU names, limits, quotas and internet access), then `j001-setup-env` (installs Python, packages, weights and the open data). Claude reads the survey from the `hpc-results` branch and writes the exact `GPU_PARTITION`, `RTX_GRES` and `H200_GRES` lines for you in HANDOFF.md. **GPU jobs wait until `RTX_GRES` names a GPU type** (for example `gpu:rtx6000:1`), so nothing can land on an H200 by accident. Paste those lines into `~/.lipaudit/runner.conf` once; that is the only follow-up edit.

5. **Optional, only if YouTube blocks the HPC:** export YouTube cookies from your browser to `~/.lipaudit/youtube_cookies.txt` (chmod 600). Never commit it.

## Day to day

- Stop everything: `touch ~/.lipaudit/STOP`. Resume: `rm ~/.lipaudit/STOP`.
- See what happened: `tail ~/.lipaudit/runner.log`, or the `hpc-results` branch on GitHub.
- The installed runner is a copy (`~/.lipaudit/runner.sh`). Updates to `hpc/runner.sh` in the repo take effect only when you re-run `bash hpc/install.sh`, so Claude cannot loosen its own policy.

## Files

| File | Purpose |
|---|---|
| `runner.sh` | The runner |
| `runner.conf.example` | Config template: repo, branches, work dir, partitions, GPU names, caps |
| `install.sh` | One-time setup on the login node |
| `../tests/runner_sim.sh` | Offline test with a fake GitHub and fake SLURM (passes in the cloud session) |
| `../jobs/queue/` | Job files; each id runs once |
