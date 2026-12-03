#!/bin/bash
# Read-only: backlog snapshot. Counts per state, every running task with start time and limit, todo tasks with
# priority and unmet dependencies (filter by PREFIX, default all), and live workers.
B=${BACKLOG:-/scratch/$USER/hpcq/backlog}
python3 - "$B" "${PREFIX:-}" <<'PY'
import glob, json, os, sys, time
B, pre = sys.argv[1:3]
st = {s: {os.path.basename(f)[:-5]: f for f in glob.glob(f"{B}/{s}/*.json")} for s in ("todo", "running", "done", "failed", "external")}
print("counts:", {s: len(v) for s, v in st.items()})
for s in ("todo", "running", "done", "failed"):
    print(f"{s} with prefix '{pre}':", sum(1 for i in st[s] if i.startswith(pre)))
now = time.time()
print("== running")
for i, f in sorted(st["running"].items()):
    t = json.load(open(f)); m = os.path.getmtime(f)
    print(f"  {i:45s} worker={t.get('worker','?')} started={time.strftime('%m-%d %H:%M', time.gmtime(m))}Z hours={t.get('hours')} gpu={t.get('gpu')}")
print("== todo (prefix)")
done = set(st["done"])
for i, f in sorted(st["todo"].items()):
    if not i.startswith(pre): continue
    t = json.load(open(f)); un = [a for a in t.get("after", []) if a not in done]
    print(f"  {i:45s} pri={t.get('priority')} gpu={t.get('gpu')} hours={t.get('hours')} waits_on={len(un)} {un[:4]}")
print("== failed (prefix)")
for i in sorted(st["failed"]):
    if i.startswith(pre): print("  ", i)
print("== workers")
for f in glob.glob(f"{B}/workers/*"):
    print("  ", os.path.basename(f), time.strftime('%m-%d %H:%M', time.gmtime(os.path.getmtime(f))) + "Z", open(f).read()[:200].replace("\n", " ") if os.path.isfile(f) else "")
PY
