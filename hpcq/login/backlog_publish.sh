#!/bin/bash
# Login node: publish this commit's hpcq/backlog/*.json tasks to the worker backlog on scratch.
# Snapshots the code once per commit (no .git) under BACKLOG/code/<sha>, then writes
# BACKLOG/todo/<id>.json for each task id not seen before (todo, running, done or failed).
# Env: REQUEUE=id1,id2 moves those tasks (failed or done) back to todo with this commit's code.
#      STOP=jobid|all writes a stop marker (worker stops taking tasks); START=jobid|all removes it.
set -euo pipefail
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}
mkdir -p "$B"/{todo,running,done,failed,out,runs,stop,workers,code,collected}
CODE=$HPCQ_CODE; sha=$(git -C "$CODE" rev-parse --short=12 HEAD 2>/dev/null || basename "$CODE")
snap=$B/code/$sha
if [ ! -d "$snap" ]; then
  mkdir -p "$snap.tmp" && tar --exclude=.git -C "$CODE" -cf - . | tar -xf - -C "$snap.tmp" && mv "$snap.tmp" "$snap"
fi
echo "code snapshot: $snap ($(du -sh "$snap" | cut -f1))"
[ -n "${STOP:-}" ] && touch "$B/stop/$STOP" && echo "stop marker: $STOP"
[ -n "${START:-}" ] && rm -f "$B/stop/$START" && echo "removed stop marker: $START"
python3 - "$B" "$snap" "$CODE/hpcq/backlog" "${REQUEUE:-}" <<'PY'
import glob, json, os, sys
B, snap, src, requeue = sys.argv[1], sys.argv[2], sys.argv[3], [x for x in sys.argv[4].split(",") if x]
states = ("todo", "running", "done", "failed")
def where(i):
    return [s for s in states if os.path.exists(f"{B}/{s}/{i}.json")]
n = 0
for f in sorted(glob.glob(f"{src}/*.json")):
    t = json.load(open(f))
    tasks = t if isinstance(t, list) else [t]
    for t in tasks:
        i = t["id"]; w = where(i)
        if w and not (i in requeue and set(w) <= {"done", "failed"}):
            print(f"{i}: already {w[0]}"); continue
        for s in w:
            os.remove(f"{B}/{s}/{i}.json")
        t["code"] = snap
        json.dump(t, open(f"{B}/todo/{i}.json.tmp", "w"), indent=1)
        os.replace(f"{B}/todo/{i}.json.tmp", f"{B}/todo/{i}.json")
        print(f"{i}: queued" + (" (requeued)" if w else "")); n += 1
print(f"{n} tasks added; todo now {len(os.listdir(B + '/todo'))}")
PY
