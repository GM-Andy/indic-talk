# hpcq one-time setup (owner, about 15 minutes)

You do this once per HPC account. After that, cloud sessions run jobs without your laptop.

## 1. GitHub (browser)

1. Create an **empty private** repo `tanmayBeginsJourney/hpc-queue` (no README, no license):
   https://github.com/new
2. Give the Claude GitHub app access to it:
   https://github.com/apps/claude/installations/select_target (Configure, add `hpc-queue`).
3. Add `hpc-queue` to the project's repositories in Claude, then tell the thread. Claude pushes
   the `queue` branch with the tool (`tool/hpcq.py`) and a README.

Why a separate repo: `GM-Andy/indic-talk` belongs to Andrew, so only he can add deploy keys
there, and GitHub cannot limit a key to one branch. A deploy key on `hpc-queue` can touch only
that repo, so the HPC never holds a credential for the main repo.

## 2. HPC, account `hpc5` (terminal on your laptop, on campus or VPN)

```bash
ssh hpc5
export HPCQ_HOME=$HOME/.hpcq
mkdir -p $HPCQ_HOME && chmod 700 $HPCQ_HOME
ssh-keygen -q -t ed25519 -N "" -C "hpcq-$USER" -f $HPCQ_HOME/deploy_key
cat $HPCQ_HOME/deploy_key.pub
```

Copy the printed line to https://github.com/tanmayBeginsJourney/hpc-queue/settings/keys/new.
Title `hpcq hpc5`, tick **Allow write access**, Add key. Then, in the same HPC shell:

```bash
export GIT_SSH_COMMAND="ssh -i $HPCQ_HOME/deploy_key -o IdentitiesOnly=yes -o UserKnownHostsFile=$HPCQ_HOME/known_hosts -o StrictHostKeyChecking=accept-new"
git clone -q --branch queue git@github.com:tanmayBeginsJourney/hpc-queue.git /tmp/hpcq-src-$USER
python3 /tmp/hpcq-src-$USER/tool/hpcq.py install --name hpc5
rm -rf /tmp/hpcq-src-$USER
python3 $HPCQ_HOME/bin/hpcq.py doctor
python3 $HPCQ_HOME/bin/hpcq.py poll
python3 $HPCQ_HOME/bin/hpcq.py schedule cron
```

Paste the output of `doctor` into the thread if any line says FAIL.

- **If the clone hangs or says "Connection refused"** (port 22 blocked), use port 443: replace
  `git@github.com:tanmayBeginsJourney/hpc-queue.git` with
  `ssh://git@ssh.github.com:443/tanmayBeginsJourney/hpc-queue.git` in the clone, and set the
  same URL as `queue_remote` in `$HPCQ_HOME/config.json`.
- **If `schedule cron` is refused**, run `schedule scron` instead. scrontab jobs run on a compute
  node, so they need internet there; check `/scratch/$USER/hpcq/poll.log` after 10 minutes.
- **If neither is allowed**, run the loop in tmux on the login node (it stops on a reboot):
  `tmux new -d -s hpcq "while true; do python3 $HPCQ_HOME/bin/hpcq.py poll >> /scratch/$USER/hpcq/poll.log 2>&1; sleep 300; done"`
- `WORK` for jobs defaults to `/scratch/$USER/indicsync_v2`. If the dataset on this account
  lives elsewhere, edit `job_env` in `$HPCQ_HOME/config.json`.

## 3. HPC, account `hpc` (optional, same steps)

Your `/home` is over quota, so put everything on scratch: use
`export HPCQ_HOME=/scratch/tanmay.mohan.ug24/.hpcq`, title the key `hpcq hpc`, and run
`install --name hpc`. `schedule` writes `HPCQ_HOME` into the cron line for you.
Scratch can be purged; if the poller stops, re-run this section.

## Day to day

- **H200 jobs** wait as `held`. To allow one: `ssh hpc5 python3 ~/.hpcq/bin/hpcq.py approve ID`.
- **Policy** (allowed scripts, partitions, size caps, `max_active`) is in
  `$HPCQ_HOME/config.json` on the HPC. Nothing pushed to GitHub can change it.
- **Updating the tool** is manual on purpose: re-run the clone and `install` lines above. The
  poller never updates itself from git.
- **Stop it**: `crontab -e` (or `scrontab -e`) and delete the `hpcq.py poll` line. To revoke
  access completely, delete the deploy key on GitHub.
- Logs: `/scratch/$USER/hpcq/poll.log`. Job run dirs: `/scratch/$USER/hpcq/runs/<id>/`
  (not deleted automatically; delete old ones when scratch gets tight).
