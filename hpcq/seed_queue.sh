#!/usr/bin/env bash
# Seed an empty queue repo: create the `queue` branch with README and tool/hpcq.py.
# Run once from a cloud session after the owner creates the repo (SETUP.md step 1).
# Usage: hpcq/seed_queue.sh <queue repo url>
set -euo pipefail
url=${1:?queue repo url}
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
git init -q -b queue "$tmp"
mkdir -p "$tmp/tool" "$tmp/jobs" "$tmp/status" "$tmp/results" "$tmp/cancel" "$tmp/pollers"
cp "$here/hpcq.py" "$tmp/tool/hpcq.py"
cp "$here/README.md" "$tmp/README.md"
for d in jobs status results cancel pollers; do touch "$tmp/$d/.keep"; done
git -C "$tmp" add -A
git -C "$tmp" commit -qm "hpcq: seed queue branch"
git -C "$tmp" push -q "$url" queue
echo "seeded $url (branch queue)"
