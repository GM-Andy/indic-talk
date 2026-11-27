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
#      STOP=jobid[,jobid]|all writes stop markers (worker stops taking tasks, finishes its lanes, exits);
#      START=jobid[,jobid]|all removes them.
#      DRAIN=jobid[,jobid] frees those worker jobs now: stop marker, SIGTERM to each running lane, wait
#      until the worker records the lane as failed, then move it back to todo with its own code and
#      definition (scripts resume from their outputs). The worker then exits and releases its GPU.
#      RETRY_OOM=1 moves failed tasks whose task.log shows CUDA out of memory back to todo with their own
#      code and OOM_BUMP x gpu_gb (default 1.5; once per task; the fixed worker does this itself from now on).
#      Use OOM_BUMP=1 for failures caused by the pre-fix worker overbooking MIG slices (not the task's fault).
#      PUBLISH=0 skips adding tasks from this commit's backlog files (use with STOP/DRAIN/RETRY_OOM).
set -euo pipefail
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}
mkdir -p "$B"/{todo,running,done,failed,out,runs,stop,workers,code,collected,external}
CODE=$HPCQ_CODE; sha=$(git -C "$CODE" rev-parse --short=12 HEAD 2>/dev/null || basename "$CODE")
snap=$B/code/$sha
if [ ! -d "$snap" ]; then
  mkdir -p "$snap.tmp" && tar --exclude=.git -C "$CODE" -cf - . | tar -xf - -C "$snap.tmp" && mv "$snap.tmp" "$snap"
fi
echo "code snapshot: $snap ($(du -sh "$snap" | cut -f1))"
S=${STOP:-}; D=${DRAIN:-}; R=${START:-}
for j in ${S//,/ } ${D//,/ }; do touch "$B/stop/$j" && echo "stop marker: $j"; done
for j in ${R//,/ }; do rm -f "$B/stop/$j" && echo "removed stop marker: $j"; done
if [ -n "${DRAIN:-}" ]; then
  python3 - "$B" "$DRAIN" <<'PY'
import json, os, subprocess, sys, time
B, jobs = sys.argv[1], [j for j in sys.argv[2].split(",") if j]
def rd(p):
    try: return json.load(open(p))
    except Exception: return None
lanes = {}
for f in os.listdir(f"{B}/running"):
    t = rd(f"{B}/running/{f}") if f.endswith(".json") else None
    if t and str(t.get("worker")) in jobs:
        lanes[t["id"]] = str(t["worker"])
print("drain", jobs, "lanes:", lanes or "none")
for tid, j in sorted(lanes.items()):
    sh = ('for p in /proc/[0-9]*; do if tr "\\0" "\\n" < $p/environ 2>/dev/null | grep -qx "HPCQ_ID=$1"; then '
          'pg=$(ps -o pgid= -p ${p#/proc/} | tr -d " "); [ -n "$pg" ] && kill -TERM -- -$pg && echo "pgid $pg" && break; fi; done')
    r = subprocess.run(["srun", f"--jobid={j}", "--overlap", "-N1", "-n1", "bash", "-c", sh, "_", tid],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)
    print(f"{tid} on {j}: sigterm {r.stdout.strip()[-200:]}")
deadline = time.time() + 600
pending = dict(lanes)
while pending and time.time() < deadline:
    for tid in list(pending):
        f = rd(f"{B}/failed/{tid}.json") or rd(f"{B}/done/{tid}.json")
        if f is None or os.path.exists(f"{B}/running/{tid}.json"):
            continue
        if os.path.exists(f"{B}/done/{tid}.json"):
            print(f"{tid}: finished before the signal, left in done"); del pending[tid]; continue
        for k in ("exit_code", "finished", "started", "minutes", "errors"):
            f.pop(k, None)
        f["requeued_by"] = "drain"
        json.dump(f, open(f"{B}/todo/{tid}.json.tmp", "w"), indent=1)
        os.replace(f"{B}/todo/{tid}.json.tmp", f"{B}/todo/{tid}.json"); os.remove(f"{B}/failed/{tid}.json")
        print(f"{tid}: back in todo (gpu_gb {f.get('gpu_gb')})"); del pending[tid]
    time.sleep(10)
print("not yet reaped (requeue later with RETRY or REQUEUE):", sorted(pending) or "none")
PY
fi
if [ "${RETRY_OOM:-0}" = 1 ]; then
  python3 - "$B" <<'PY'
import json, os, re, sys
B = sys.argv[1]
rx = re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|cudaErrorMemoryAllocation|out of memory on device")
n = 0
for f in sorted(os.listdir(f"{B}/failed")):
    if not f.endswith(".json"): continue
    tid = f[:-5]
    try:
        t = json.load(open(f"{B}/failed/{f}"))
        with open(f"{B}/out/{tid}/task.log", "rb") as fh:
            fh.seek(0, 2); fh.seek(max(0, fh.tell() - 65536)); txt = fh.read().decode("utf-8", "replace")
    except Exception:
        continue
    if not rx.search(txt) or t.get("retry_oom_done") or float(t.get("gpu_gb", 0)) <= 0:
        continue
    if any(os.path.exists(f"{B}/{s}/{tid}.json") for s in ("todo", "running", "done")):
        continue
    g0 = float(t.get("gpu_gb", 8))
    for k in ("exit_code", "finished", "started", "minutes", "errors"):
        t.pop(k, None)
    t.setdefault("gpu_gb_history", []).append(g0)
    bump = float(os.environ.get("OOM_BUMP", "1.5"))
    t["gpu_gb"] = float(min(-(-g0 * bump // 2) * 2, 130)) if bump != 1 else g0
    t["retry_oom_done"] = 1; t["requeued_by"] = "retry_oom"
    json.dump(t, open(f"{B}/todo/{tid}.json.tmp", "w"), indent=1)
    os.replace(f"{B}/todo/{tid}.json.tmp", f"{B}/todo/{tid}.json"); os.remove(f"{B}/failed/{f}")
    print(f"{tid}: OOM, back in todo, {g0:.0f} -> {t['gpu_gb']:.0f} GB"); n += 1
print(f"{n} OOM failures requeued")
PY
fi
if [ "${PUBLISH:-1}" = 0 ]; then
  echo "PUBLISH=0: no tasks added from this commit"
  python3 - "$B" <<'PY'
import json, os, sys, collections
B = sys.argv[1]
for s in ("todo", "running", "failed", "done", "external"):
    print(s, len([f for f in os.listdir(f"{B}/{s}") if f.endswith(".json")]) if os.path.isdir(f"{B}/{s}") else 0)
by = collections.defaultdict(list)
for f in os.listdir(f"{B}/todo"):
    try: t = json.load(open(f"{B}/todo/{f}"))
    except Exception: continue
    by[(t.get("gpu", "any"), t.get("gpu_gb"))].append(t["id"])
for k in sorted(by, key=str): print("todo", k, len(by[k]), " ".join(sorted(by[k])[:6]))
PY
  exit 0
fi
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
