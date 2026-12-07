#!/bin/bash
# Login node: move backlog tasks stuck in running/ with no live worker lane to failed/, then requeue them
# with this commit's code. A task is orphaned when its worker file has exited or no longer lists it
# or its Slurm job is not RUNNING (e.g. preempted and requeued: the restarted worker starts with empty lanes).
# Usage: reclaim_orphans.sh TASK_ID [TASK_ID ...]   (only the named ids are touched)
set -u
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}
ok=()
for id in "$@"; do
  r=$B/running/$id.json
  [ -f "$r" ] || { echo "$id: not in running ($(ls $B/*/$id.json 2>/dev/null | xargs -n1 dirname 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' '))"; continue; }
  verdict=$(python3 - "$B" "$id" <<'PY'
import json, sys
B, i = sys.argv[1:]
t = json.load(open(f"{B}/running/{i}.json")); w = str(t.get("worker", ""))
try: s = json.load(open(f"{B}/workers/{w}.json"))
except Exception: s = {}
import subprocess
st = subprocess.run(["squeue", "-h", "-j", w, "-o", "%T"], capture_output=True, text=True).stdout.strip() if w else ""
live = "exited" not in s and i in s.get("running", []) and st == "RUNNING"
print(("live" if live else "orphan"), "worker", w, "started", t.get("started"), "worker_updated", s.get("updated"), "exited", s.get("exited"), "slurm", st or "gone")
PY
)
  echo "$id: $verdict"
  echo "   task.log: $(tail -c 300 $B/out/$id/task.log 2>/dev/null | tr '\n' '|')"
  case "$verdict" in orphan*)
    python3 - "$B" "$id" <<'PY'
import json, os, sys, time
B, i = sys.argv[1:]
t = json.load(open(f"{B}/running/{i}.json")); t.update(exit_code=-1, note="orphaned running claim, reclaimed", finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
json.dump(t, open(f"{B}/failed/{i}.json", "w"), indent=1); os.remove(f"{B}/running/{i}.json")
PY
    ok+=("$id");;
  esac
done
if [ ${#ok[@]} -gt 0 ]; then
  REQUEUE=$(IFS=,; echo "${ok[*]}") bash "$(dirname "$0")/backlog_publish.sh" 2>&1 | grep -E "requeued|snapshot|tasks added"
fi
