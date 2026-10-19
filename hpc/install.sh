#!/usr/bin/env bash
# One-time setup on the HPC login node. Run from a clone of this repo:  bash hpc/install.sh
# It creates ~/.lipaudit/, a config from the example, an env snippet, and prints the cron line.
# It does not touch credentials: set up git push access yourself (see hpc/README.md, step 2).
set -euo pipefail

STATE="$HOME/.lipaudit"
mkdir -p "$STATE"
HERE="$(cd "$(dirname "$0")" && pwd)"

if [[ ! -f "$STATE/runner.conf" ]]; then
  cp "$HERE/runner.conf.example" "$STATE/runner.conf"
  echo "created $STATE/runner.conf (edit WORK_DIR if home is small)"
fi
# shellcheck source=/dev/null
source "$STATE/runner.conf"
mkdir -p "$WORK_DIR"

if [[ ! -f "$STATE/env.sh" ]]; then
  cat > "$STATE/env.sh" <<EOF
# Sourced by every job. Add 'module load ...' lines here if the cluster needs them.
export LIPAUDIT_WORK="$WORK_DIR"
export HF_HOME="$WORK_DIR/hf_cache"
export PIP_CACHE_DIR="$WORK_DIR/pip_cache"
export UV_CACHE_DIR="$WORK_DIR/uv_cache"
[[ -f "$WORK_DIR/venv/bin/activate" ]] && source "$WORK_DIR/venv/bin/activate"
EOF
  echo "created $STATE/env.sh"
fi

cp "$HERE/runner.sh" "$STATE/runner.sh"
chmod 700 "$STATE" "$STATE/runner.sh"

echo
echo "Test once by hand:   bash $STATE/runner.sh && tail $STATE/runner.log"
echo "Then schedule it. Preferred (SLURM's own cron, if enabled):"
echo "  scrontab -e     and add:   */5 * * * * bash $STATE/runner.sh"
echo "Otherwise user cron on the login node:"
echo "  crontab -e      and add:   */5 * * * * bash $STATE/runner.sh"
echo "Stop everything at any time:   touch $STATE/STOP"
