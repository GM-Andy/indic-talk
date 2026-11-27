#!/bin/bash
# Login node: publish this commit's hpcq/backlog/*.json tasks to the worker backlog on scratch.
# Snapshots the code once per commit (no .git) under BACKLOG/code/<sha>, then writes
# BACKLOG/todo/<id>.json for each task id not seen before (todo, running, done or failed).
# Env: FRESH=id1,id2 also moves those tasks' old out/<id> aside so the rerun starts clean (scripts resume from their outputs).
# Env: REQUEUE=id1,id2 moves those tasks (failed or done) back to todo with this commit's code.
#      REPLACE=id1,id2 overwrites those tasks while still in todo (not yet started); REPLACE=ALL does it
#      for every task in the files. Tasks whose script a worker may not run (login scripts) are skipped.
# Tasks carry "on": "hpc" (default) or "hpc5"; each account publishes only its own.
#      EXTERNAL=id1,id2 moves those tasks from todo to external/ (claimed by Kaggle or Colab; workers skip them).
#      STOP=jobid|all writes a stop marker (worker stops taking tasks); START=jobid|all removes it.
set -euo pipefail
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}
mkdir -p "$B"/{todo,running,done,failed,out,runs,stop,workers,code,collected,external}
CODE=$HPCQ_CODE; sha=$(git -C "$CODE" rev-parse --short=12 HEAD 2>/dev/null || basename "$CODE")
snap=$B/code/$sha
if [ ! -d "$snap" ]; then
  mkdir -p "$snap.tmp" && tar --exclude=.git -C "$CODE" -cf - . | tar -xf - -C "$snap.tmp" && mv "$snap.tmp" "$snap"
fi
echo "code snapshot: $snap ($(du -sh "$snap" | cut -f1))"
[ -n "${STOP:-}" ] && touch "$B/stop/$STOP" && echo "stop marker: $STOP"
[ -n "${START:-}" ] && rm -f "$B/stop/$START" && echo "removed stop marker: $START"
python3 - "$B" "$snap" "$CODE/hpcq/backlog" "${REQUEUE:-}" "${REPLACE:-}" "${EXTERNAL:-}" "${FRESH:-}" <<'PY'
import fnmatch, glob, json, os, sys
B, snap, src = sys.argv[1:4]
requeue, replace, external, fresh = ([x for x in a.split(",") if x] for a in sys.argv[4:8])
on = "hpc5" if os.environ.get("USER") == "rohan.gupta.ug24" else "hpc"
states = ("todo", "running", "done", "failed", "external")
for i in external:
    if os.path.exists(f"{B}/todo/{i}.json"):
        os.replace(f"{B}/todo/{i}.json", f"{B}/external/{i}.json"); print(f"{i}: moved to external")
    else:
        print(f"{i}: not in todo, left as {[s for s in states if os.path.exists(f'{B}/{s}/{i}.json')]}")
def where(i):
    return [s for s in states if os.path.exists(f"{B}/{s}/{i}.json")]
n = 0
for f in sorted(glob.glob(f"{src}/*.json")):
    t = json.load(open(f))
    tasks = t if isinstance(t, list) else [t]
    for t in tasks:
        i = t["id"]; w = where(i)
        if t.get("on", "hpc") != on:
            continue
        if not any(fnmatch.fnmatch(t.get("script", ""), p) for p in ("hpc_next/*.sbatch", "hpcq/jobs/*.sbatch")):
            print(f"{i}: skipped, workers cannot run {t.get('script')} (queue it as its own hpcq job)"); continue
        if "ALL" in replace:
            replace = replace + [i]
        if w and not (i in requeue and set(w) <= {"done", "failed", "external"}) and not (i in replace and w == ["todo"]):
            print(f"{i}: already {w[0]}"); continue
        for s in w:
            os.remove(f"{B}/{s}/{i}.json")
        if i in fresh and os.path.isdir(f"{B}/out/{i}"):      # scripts resume from their output files: a rerun after a bug must start clean
            os.rename(f"{B}/out/{i}", f"{B}/out/{i}.old{int(__import__('time').time())}"); print(f"{i}: old output moved aside")
        if i in fresh and os.path.exists(f"{B}/collected/{i}"):
            os.remove(f"{B}/collected/{i}")
        t["code"] = snap
        json.dump(t, open(f"{B}/todo/{i}.json.tmp", "w"), indent=1)
        os.replace(f"{B}/todo/{i}.json.tmp", f"{B}/todo/{i}.json")
        print(f"{i}: queued" + (" (requeued)" if w else "")); n += 1
print(f"{n} tasks added; todo now {len(os.listdir(B + '/todo'))}")
PY
