#!/usr/bin/env python3
"""hpcq worker: hold one GPU allocation and run backlog tasks in it, side by side.

A task is a JSON file in BACKLOG/todo/ (put there by hpcq/login/backlog_publish.sh):
  {"id": "yield-score-0", "script": "hpc_next/20_rep_judges.sbatch", "args": [],
   "env": {"SHARD": "0/4"}, "gpu_gb": 8, "cpus": 6, "hours": 3.0, "priority": 50,
   "gpu": "any" | "h200" | "slice" | "none", "mem_gb": 16, "on": "hpc" | "hpc5", "needs": ["/abs/path/that/must/exist"],
   "after": ["other-task-id"], "code": "/scratch/.../backlog/code/<sha>"}
gpu "none" tasks run only on CPU workers (no GPU, or CPU_WORKER=1), and CPU workers run
nothing else. mem_gb is checked against the allocation (default 4 GB for CPU tasks).
Env values and args may use {run}, {out} and {code} (task run dir, output dir, code snapshot).
The worker claims a task with an atomic rename (todo -> running), so several workers can
share one backlog. A task starts only when its GPU memory, CPUs and hours fit what is free
in this allocation, its `needs` paths exist and its `after` tasks are done. Same policy as
the poller: script must match hpc_next/*.sbatch or hpcq/jobs/*.sbatch inside the snapshot,
args and env values use the safe character set, env keys avoid the deny list.
Finished tasks move to done/ or failed/ with a status record; outputs stay in BACKLOG/out/<id>/
until hpcq/login/backlog_collect.sh ships them. A task that fails with CUDA out of memory goes
back to todo with 1.5x its gpu_gb (at most OOM_RETRIES times). On a MIG slice the capacity is the
slice size from `nvidia-smi -L`, not the whole card. Create BACKLOG/stop/<SLURM_JOB_ID> (or
BACKLOG/stop/all) to stop taking new tasks. The worker exits after IDLE_MIN minutes with
nothing running and nothing runnable, or when the walltime left is under 10 minutes.
Stdlib only, Python 3.6+.
"""
import fnmatch, json, os, re, subprocess, sys, time

SAFE_RE = re.compile(r"^[A-Za-z0-9_./=:,+@%{}-]*$")
ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
ENV_DENY = {"PATH", "HOME", "USER", "SHELL", "ENV", "BASH_ENV", "PROMPT_COMMAND", "IFS",
            "PYTHONSTARTUP", "PYTHONHOME", "GIT_SSH_COMMAND", "SSH_AUTH_SOCK"}
ENV_DENY_PREFIX = ("LD_", "BASH_FUNC", "SLURM_", "SBATCH_", "HPCQ_", "GIT_")
ALLOWED = ("hpc_next/*.sbatch", "hpcq/jobs/*.sbatch")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
MIG_RE = re.compile(r"MIG\s+(\d+)g\.(\d+)gb")
OOM_RETRIES = int(os.environ.get("OOM_RETRIES", "2"))

B = os.environ.get("BACKLOG", "/scratch/%s/hpcq/backlog" % os.environ.get("USER", "me"))
JOB = os.environ.get("SLURM_JOB_ID", "local")
IDLE_MIN = float(os.environ.get("IDLE_MIN", "90"))
MARGIN_H = 10 / 60
for d in ("todo", "running", "done", "failed", "out", "runs", "stop", "workers"):
    os.makedirs(os.path.join(B, d), exist_ok=True)


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def gpu_info():
    """(name, GB) of the GPU this job sees. On a MIG slice nvidia-smi --query-gpu reports the whole
    card (96 GB on an RTX PRO 6000), so read the slice size from `nvidia-smi -L` (MIG 1g.24gb ...)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             stdout=subprocess.PIPE, universal_newlines=True, timeout=60).stdout
        name, mem = out.strip().splitlines()[0].rsplit(",", 1)
        name, gb = name.strip(), float(mem) / 1024
    except Exception:
        return "none", 0.0
    try:
        lst = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, universal_newlines=True, timeout=60).stdout
        m = MIG_RE.search(lst)
        if m:
            return "%s MIG %sg.%sgb" % (name, m.group(1), m.group(2)), float(m.group(2))
    except Exception:
        pass
    return name, gb


OOM_RE = re.compile(r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED|"
                    r"cudaErrorMemoryAllocation|out of memory on device")


def oom_in_log(path, nbytes=65536):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - nbytes))
            return bool(OOM_RE.search(f.read().decode("utf-8", "replace")))
    except Exception:
        return False


def walltime_left_h():
    if JOB == "local":
        return float(os.environ.get("WALL_H", "1"))
    try:
        s = subprocess.run(["squeue", "-h", "-j", JOB, "-o", "%L"], stdout=subprocess.PIPE,
                           universal_newlines=True, timeout=60).stdout.strip()
    except Exception:
        return 1.0
    days = 0
    if "-" in s:
        d, s = s.split("-", 1); days = int(d)
    parts = [int(p) for p in s.split(":")] if s and s[0].isdigit() else [0]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts[-3:]
    return days * 24 + h + m / 60 + sec / 3600


def problems(t):
    errs = []
    if not ID_RE.match(str(t.get("id", ""))):
        errs.append("bad id")
    code = t.get("code", "")
    if not code.startswith(os.path.join(B, "code") + "/") or ".." in code:
        errs.append("code must be a snapshot under backlog/code")
    sc = t.get("script", "")
    if ".." in sc or not any(fnmatch.fnmatch(sc, p) for p in ALLOWED):
        errs.append("script not allowed")
    elif not os.path.isfile(os.path.join(code, sc)):
        errs.append("script missing in snapshot")
    for a in t.get("args", []):
        if not SAFE_RE.match(str(a)):
            errs.append("unsafe arg")
    for k, v in t.get("env", {}).items():
        if not ENV_KEY_RE.match(k) or k in ENV_DENY or k.startswith(ENV_DENY_PREFIX):
            errs.append("env key %s not allowed" % k)
        if not SAFE_RE.match(str(v)):
            errs.append("unsafe env value for %s" % k)
    return errs


def read(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def write(p, obj):
    tmp = p + ".tmp.%s" % JOB
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, p)


def main():
    name, cap_gb = gpu_info()
    is_h200 = "H200" in name
    cap_cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    # GPU-bound tasks rarely keep all their claimed cores busy: GPU workers may book 1.5x the cores
    if not (os.environ.get("CPU_WORKER", "0") == "1"):
        cap_cpu = int(cap_cpu * float(os.environ.get("CPU_OVERCOMMIT", "1.5")))
    cap_gb = float(os.environ.get("GPU_GB", cap_gb * 0.92))      # leave headroom for CUDA contexts
    cpu_only = os.environ.get("CPU_WORKER", "0") == "1" or cap_gb <= 0
    cap_mem = float(os.environ.get("SLURM_MEM_PER_NODE", 0)) / 1024 * float(os.environ.get("MEM_FRACTION", "0.9")) or 1e9   # GB; unset = no check
    log("worker", JOB, "gpu", name, "usable GB %.0f" % cap_gb, "cpus", cap_cpu, "backlog", B)
    lanes, idle_since = {}, time.time()
    wfile = os.path.join(B, "workers", JOB + ".json")
    while True:
        # reap finished lanes
        for tid, (p, t, fh, started) in list(lanes.items()):
            rc = p.poll()
            if rc is None:
                continue
            fh.close()
            dst = "done" if rc == 0 else "failed"
            t.update(exit_code=rc, finished=now_iso(), worker=JOB, gpu_name=name,
                     minutes=round((time.time() - started) / 60, 1))
            g0 = float(t.get("gpu_gb", 8))
            if rc != 0 and g0 > 0 and int(t.get("oom_retries", 0)) < OOM_RETRIES \
                    and oom_in_log(os.path.join(B, "out", tid, "task.log")):
                # CUDA OOM: the booking was too small. Requeue once or twice with 1.5x the booking
                # (scripts resume from their outputs), and keep the history on the task.
                for k in ("exit_code", "finished", "started", "minutes"):
                    t.pop(k, None)
                t.setdefault("gpu_gb_history", []).append(g0)
                t["gpu_gb"] = float(min(-(-g0 * 1.5 // 2) * 2, 130))     # round up to an even GB
                t["oom_retries"] = int(t.get("oom_retries", 0)) + 1
                dst = "todo"
                log("oom", tid, "rebooked %.0f -> %.0f GB" % (g0, t["gpu_gb"]))
            write(os.path.join(B, dst, tid + ".json"), t)
            try:
                os.remove(os.path.join(B, "running", tid + ".json"))
            except FileNotFoundError:
                pass
            log("finished", tid, "rc", rc, "after %.1f min" % t.get("minutes", 0))
            del lanes[tid]
        left = walltime_left_h()
        stop = os.path.exists(os.path.join(B, "stop", JOB)) or os.path.exists(os.path.join(B, "stop", "all"))
        used_gb = sum(l[1].get("gpu_gb", 8) for l in lanes.values())
        used_cpu = sum(l[1].get("cpus", 4) for l in lanes.values())
        used_mem = sum(float(l[1].get("mem_gb", 4 if l[1].get("gpu") == "none" else 0)) for l in lanes.values())
        write(wfile, dict(job=JOB, gpu=name, cap_gb=cap_gb, used_gb=used_gb, cap_cpu=cap_cpu,
                          used_cpu=used_cpu, running=sorted(lanes), hours_left=round(left, 2),
                          stop=stop, updated=now_iso()))
        if not stop and left > MARGIN_H:
            done = {f[:-5] for f in os.listdir(os.path.join(B, "done")) if f.endswith(".json")}
            todo = []
            for f in os.listdir(os.path.join(B, "todo")):
                t = read(os.path.join(B, "todo", f)) if f.endswith(".json") else None
                if t:
                    todo.append(t)
            todo.sort(key=lambda t: (-int(t.get("priority", 50)), t.get("id", "")))
            for t in todo:
                tid = t.get("id", "")
                g, c, h = float(t.get("gpu_gb", 8)), int(t.get("cpus", 4)), float(t.get("hours", 1))
                want = t.get("gpu", "any")
                if want == "h200" and not is_h200 or want == "slice" and is_h200:
                    continue
                if (want == "none") != cpu_only:          # CPU tasks only on CPU workers, and back
                    continue
                m = float(t.get("mem_gb", 4 if want == "none" else 0))
                if used_gb + g > cap_gb or used_cpu + c > cap_cpu or used_mem + m > cap_mem \
                        or h > left - MARGIN_H:
                    continue
                if not all(os.path.exists(n) for n in t.get("needs", [])):
                    continue
                if not all(a in done for a in t.get("after", [])):
                    continue
                src, run = os.path.join(B, "todo", tid + ".json"), os.path.join(B, "running", tid + ".json")
                try:
                    os.rename(src, run)                 # atomic claim
                except OSError:
                    continue
                errs = problems(t)
                if errs:
                    t.update(errors=errs, finished=now_iso(), worker=JOB)
                    write(os.path.join(B, "failed", tid + ".json"), t); os.remove(run)
                    log("rejected", tid, errs)
                    continue
                code, out, rd = t["code"], os.path.join(B, "out", tid), os.path.join(B, "runs", tid)
                os.makedirs(out, exist_ok=True); os.makedirs(rd, exist_ok=True)
                sdir = os.path.dirname(os.path.join(code, t["script"]))
                sub = lambda v: str(v).replace("{run}", rd).replace("{out}", out).replace("{code}", code)
                env = dict(os.environ)
                env.update({k: sub(v) for k, v in t.get("env", {}).items()})
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
                    env.setdefault(k, str(c))       # a job may not spawn more math threads than the CPUs it booked
                    if k not in t.get("env", {}):
                        env[k] = str(c)
                env.update(HPCQ_ID=tid, HPCQ_CODE=code, HPCQ_OUT=out, HPCQ_RUN=rd, HPCQ_SCRIPT_DIR=sdir,
                           REPO_DIR=sdir, SLURM_OVERLAP="1", WORKER_JOB=JOB)
                if is_h200:
                    env["ALLOW_H200"] = "1"
                fh = open(os.path.join(out, "task.log"), "w")
                p = subprocess.Popen(["bash", os.path.join(code, t["script"])] + [sub(a) for a in t.get("args", [])],
                                     cwd=sdir, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
                t.update(started=now_iso(), worker=JOB, gpu_name=name)
                write(run, t)
                lanes[tid] = (p, t, fh, time.time())
                used_gb += g; used_cpu += c; used_mem += m
                log("started", tid, "gpu_gb", g, "cpus", c, "now %.0f/%.0f GB" % (used_gb, cap_gb))
        if left <= 5 / 60:
            log("exiting: walltime, requeueing", sorted(lanes))
            break
        if lanes:
            idle_since = time.time()
        elif stop or left <= MARGIN_H or time.time() - idle_since > IDLE_MIN * 60:
            log("exiting: stop" if stop else "exiting: walltime" if left <= MARGIN_H else "exiting: idle")
            break
        time.sleep(30)
    # walltime: tell running lanes to stop; requeue them so another worker restarts them (scripts resume)
    for tid, (p, t, fh, _) in lanes.items():
        try:
            os.killpg(p.pid, 15)
        except Exception:
            pass
        t.pop("started", None); t["requeued_by"] = JOB
        write(os.path.join(B, "todo", tid + ".json"), t)
        try:
            os.remove(os.path.join(B, "running", tid + ".json"))
        except FileNotFoundError:
            pass
    write(wfile, dict(job=JOB, gpu=name, exited=now_iso()))


if __name__ == "__main__":
    sys.exit(main())
