#!/bin/bash
# Login node: ship finished backlog task outputs through hpcq, and report backlog state.
# Copies BACKLOG/out/<id>/ of done and failed tasks not shipped yet into HPCQ_OUT/<id>/
# (allowed text formats only, CSVs over 4 MB split into partNN files with the header),
# up to ~22 MB per run; the rest goes next run. Requeues tasks left in running/ by a worker
# that has exited. Writes HPCQ_OUT/backlog_state.json.
set -uo pipefail
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}
python3 - "$B" "$HPCQ_OUT" <<'PY'
import glob, json, os, shutil, sys, time
B, OUT = sys.argv[1], sys.argv[2]
EXT = (".csv", ".tsv", ".json", ".jsonl", ".md", ".txt", ".log", ".out", ".yaml", ".yml", ".png", ".svg", ".pdf")
budget, used = 22e6, 0
ld = lambda d: sorted(f[:-5] for f in (os.listdir(f"{B}/{d}") if os.path.isdir(f"{B}/{d}") else []) if f.endswith(".json"))
workers = {f[:-5]: json.load(open(f"{B}/workers/{f}")) for f in os.listdir(f"{B}/workers") if f.endswith(".json")}
import subprocess
try:                              # workers whose Slurm job is gone but never wrote "exited" (killed, cancelled) count as exited
    q = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%i"], capture_output=True, text=True, timeout=60)
    alive = {x.strip().split("_")[0] for x in q.stdout.split()}
    if q.returncode == 0 and alive:
        for j, w in workers.items():
            if "exited" not in w and str(w.get("job", j)) not in alive:
                w["exited"] = time.strftime("%Y-%m-%dT%H:%M:%S%z") + " (job not in squeue)"
                json.dump(w, open(f"{B}/workers/{j}.json", "w"))
                print("worker job gone, marked exited", j)
except Exception as e:
    print("squeue check skipped", e)
for i in ld("running"):          # orphaned by a worker that has exited
    t = json.load(open(f"{B}/running/{i}.json"))
    w = workers.get(str(t.get("worker")), {})
    lost = "exited" not in w and "running" in w and i not in w["running"] and os.path.getmtime(f"{B}/running/{i}.json") < time.time() - 900
    if "exited" in w or lost:      # lost: worker is alive but no longer lists it (worker job restarted)
        t.pop("started", None); t["requeued_orphan"] = t.get("worker")
        json.dump(t, open(f"{B}/todo/{i}.json", "w"), indent=1); os.remove(f"{B}/running/{i}.json")
        print("requeued orphan", i)
shipped = []
for st in ("done", "failed"):
    for i in ld(st):
        mark = f"{B}/collected/{i}"
        if os.path.exists(mark) and os.path.getmtime(mark) >= os.path.getmtime(f"{B}/{st}/{i}.json"):
            continue                 # already shipped since this task last finished (a requeued rerun ships again)
        files = [p for p in glob.glob(f"{B}/out/{i}/**/*", recursive=True) if os.path.isfile(p) and p.endswith(EXT)]
        size = sum(min(os.path.getsize(p), 4.9e6 * 20) for p in files)
        if used + size > budget and shipped:
            continue
        dst = f"{OUT}/{i}"; os.makedirs(dst, exist_ok=True)
        shutil.copy(f"{B}/{st}/{i}.json", f"{dst}/_task_{st}.json")
        for p in files:
            rel = os.path.relpath(p, f"{B}/out/{i}").replace("/", "__")
            if p.endswith(".csv") and os.path.getsize(p) > 4e6:
                with open(p) as fh:
                    hdr = fh.readline(); k, part, n = 0, None, 0
                    for line in fh:
                        if part is None or n > 3.9e6:
                            part and part.close()
                            part = open(f"{dst}/{rel[:-4]}.part{k:02d}.csv", "w"); part.write(hdr); k += 1; n = 0
                        part.write(line); n += len(line)
                    part and part.close()
            elif os.path.getsize(p) <= 4.9e6:
                shutil.copy(p, f"{dst}/{rel}")
            elif p.endswith((".log", ".txt", ".out")):
                with open(p, "rb") as fh:
                    fh.seek(-2000000, 2); open(f"{dst}/{rel}", "wb").write(fh.read())
        used += size; shipped.append(i); open(mark, "w").close()
state = {s: ld(s) for s in ("todo", "running", "done", "failed", "external")}
state["workers"] = workers; state["shipped_now"] = shipped
json.dump(state, open(f"{OUT}/backlog_state.json", "w"), indent=1, sort_keys=True)
print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in state.items()}))
print("shipped:", shipped)
PY
