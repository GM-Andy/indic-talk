#!/usr/bin/env python3
"""hpcq: a git-backed job queue so cloud sessions can run Slurm jobs on the HPC.

Cloud sessions cannot reach the HPC (campus network or VPN only). Instead they push
a job spec to a queue branch on GitHub. A poller on the HPC (cron or scrontab, every
few minutes) pulls the branch, checks each spec against a local policy file, submits
with sbatch, and pushes status files and small result files back.

Trust model
  * The poller code and its policy (config.json) live only on the HPC, installed by the
    account owner. Nothing in git can change them; `install` must be re-run by hand.
  * A spec cannot carry shell. It names a script that must be a tracked file matching
    `allowed_scripts`, at a commit reachable from an allowed code branch. Arguments and
    environment values are restricted to a safe character set and passed without a shell.
  * Partitions outside `allowed_partitions` are refused; partitions in
    `approval_partitions` (H200) wait for `hpcq.py approve ID` run on the HPC.
  * Only files with allowed extensions under the size caps are pushed back. Logs are
    tailed and scrubbed for tokens.

Branch layout of the queue branch (default `queue`):
  jobs/<id>.json       written by cloud sessions
  cancel/<id>          written by cloud sessions (empty file)
  status/<id>.json     written by the poller only
  results/<id>/...     written by the poller only
  pollers/<name>.json  poller heartbeat
Code for each job is pushed by the cloud side to branch `code/<id>`.

Python 3.6+, standard library only. Subcommands: see `hpcq.py -h`.
"""

import argparse
import datetime as dt
import errno
import fnmatch
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

VERSION = "1"

ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
SAFE_RE = re.compile(r"^[A-Za-z0-9_./=:,+@%{}-]*$")
ENV_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
ENV_DENY = {"PATH", "HOME", "USER", "SHELL", "ENV", "BASH_ENV", "PROMPT_COMMAND", "IFS",
            "PYTHONSTARTUP", "PYTHONHOME", "GIT_SSH_COMMAND", "SSH_AUTH_SOCK"}
ENV_DENY_PREFIX = ("LD_", "BASH_FUNC", "SLURM_", "SBATCH_", "HPCQ_", "GIT_")
GRES_RE = re.compile(r"^gpu(:[A-Za-z0-9_.]+){0,2}$")
MEM_RE = re.compile(r"^[0-9]{1,6}[KMGT]?$")
ARRAY_RE = re.compile(r"^[0-9]+(-[0-9]+)?(:[0-9]+)?(,[0-9]+(-[0-9]+)?)*(%[0-9]+)?$")
TIME_RE = re.compile(r"^(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SPEC_KEYS = {"id", "target", "kind", "script", "code_branch", "ref", "args", "env",
             "sbatch", "outputs", "note", "requested_by", "created"}
SBATCH_KEYS = {"partition", "gres", "time", "cpus", "mem", "array"}
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
            "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED", "LOST"}
SECRET_RES = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "hf_***"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "gh*_***"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "github_pat_***"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AKIA***"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "***PRIVATE KEY***"),
    (re.compile(r"(?i)\b(password|passwd|token|secret|api[_-]?key)\b(\s*[=:]\s*)\S+"), r"\1\2***"),
]

DEFAULT_CONFIG = {
    "name": "hpc5",
    "base": "/scratch/{user}/hpcq",
    "queue_remote": "git@github.com:tanmayBeginsJourney/hpc-queue.git",
    "queue_branch": "queue",
    "code_remote": None,
    "code_branches": ["code/*"],
    "ssh_key": "{hpcq_home}/deploy_key",
    "allowed_scripts": ["hpc_next/*.sbatch", "hpcq/jobs/*.sbatch"],
    "allowed_login_scripts": [],
    "login_max_minutes": 240,
    "allowed_partitions": ["rtx"],
    "approval_partitions": ["h200"],
    "default_partition": "rtx",
    "default_gres": "gpu:1g.24gb:1",
    "max_time": "2-00:00:00",
    "max_cpus": 32,
    "max_active": 6,
    "account": None,
    "sbatch_extra": [],
    "job_env": {},
    "max_file_mb": 5,
    "max_job_mb": 25,
    "max_files": 200,
    "log_tail_lines": 200,
    "allowed_ext": [".csv", ".tsv", ".json", ".jsonl", ".md", ".txt", ".log", ".out",
                    ".yaml", ".yml", ".png", ".svg", ".pdf"],
    "heartbeat_minutes": 60,
}


# ----------------------------------------------------------------- small helpers

def now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def log(msg):
    sys.stderr.write("[hpcq %s] %s\n" % (now(), msg))


def run(cmd, cwd=None, env=None, check=True, timeout=300):
    p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError("%s failed (%d): %s" % (" ".join(cmd[:4]), p.returncode,
                                                  (p.stderr or p.stdout).strip()[-800:]))
    return p


def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def minutes(t):
    """Slurm time string to minutes; None if invalid."""
    m = TIME_RE.match(t or "")
    if not m:
        return None
    d, a, b, c = m.groups()
    d = int(d or 0)
    parts = [int(x) for x in (a, b, c) if x is not None]
    if d:  # D-HH[:MM[:SS]]
        h, mi = parts[0], (parts[1] if len(parts) > 1 else 0)
        return d * 1440 + h * 60 + mi
    if len(parts) == 1:          # MM
        return parts[0]
    if len(parts) == 2:          # MM:SS
        return parts[0] + (1 if parts[1] else 0)
    return parts[0] * 60 + parts[1] + (1 if parts[2] else 0)   # HH:MM:SS


def path_match(path, pattern):
    """Glob match where * never crosses '/'."""
    a, b = path.split("/"), pattern.split("/")
    return len(a) == len(b) and all(fnmatch.fnmatchcase(x, y) for x, y in zip(a, b))


def scrub(text):
    for rx, rep in SECRET_RES:
        text = rx.sub(rep, text)
    return text


def tail(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 200000))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return scrub("\n".join(data.splitlines()[-n:]))


# ----------------------------------------------------------------- spec validation

def validate_spec(spec, cfg=None):
    """Return a list of problems. With cfg (poller side) also apply local policy."""
    errs = []
    if not isinstance(spec, dict):
        return ["spec is not a JSON object"]
    extra = set(spec) - SPEC_KEYS
    if extra:
        errs.append("unknown keys: %s" % sorted(extra))
    jid = spec.get("id", "")
    if not isinstance(jid, str) or not ID_RE.match(jid):
        errs.append("id must match %s" % ID_RE.pattern)
    kind = spec.get("kind", "sbatch")
    if kind not in ("sbatch", "login"):
        errs.append("kind must be sbatch or login")
    for k in ("target", "script", "code_branch", "ref"):
        if not isinstance(spec.get(k), str) or not spec.get(k):
            errs.append("%s is required" % k)
    script = spec.get("script") or ""
    if script.startswith("/") or ".." in script.split("/") or not SAFE_RE.match(script):
        errs.append("script must be a relative repo path")
    if not SHA_RE.match(spec.get("ref") or ""):
        errs.append("ref must be a full 40-character commit sha")
    if not SAFE_RE.match(spec.get("code_branch") or "") or ".." in (spec.get("code_branch") or ""):
        errs.append("bad code_branch")
    args = spec.get("args", [])
    if not isinstance(args, list) or len(args) > 32:
        errs.append("args must be a list of at most 32 strings")
    else:
        for a in args:
            if not isinstance(a, str) or len(a) > 256 or not SAFE_RE.match(a):
                errs.append("bad arg %r (allowed: %s)" % (a, SAFE_RE.pattern))
    env = spec.get("env", {})
    if not isinstance(env, dict) or len(env) > 32:
        errs.append("env must be an object with at most 32 entries")
    else:
        for k, v in env.items():
            if not ENV_KEY_RE.match(k) or k in ENV_DENY or k.startswith(ENV_DENY_PREFIX):
                errs.append("env key %r not allowed" % k)
            if not isinstance(v, str) or len(v) > 512 or not SAFE_RE.match(v):
                errs.append("bad env value for %s" % k)
    sb = spec.get("sbatch", {})
    if not isinstance(sb, dict) or set(sb) - SBATCH_KEYS:
        errs.append("sbatch keys allowed: %s" % sorted(SBATCH_KEYS))
        sb = {}
    if "gres" in sb and sb["gres"] not in ("", None) and not GRES_RE.match(str(sb["gres"])):
        errs.append("bad gres")
    if "time" in sb and minutes(str(sb["time"])) is None:
        errs.append("bad time")
    if "mem" in sb and not MEM_RE.match(str(sb["mem"])):
        errs.append("bad mem")
    if "array" in sb and not ARRAY_RE.match(str(sb["array"])):
        errs.append("bad array")
    if "cpus" in sb and (not isinstance(sb["cpus"], int) or not 1 <= sb["cpus"] <= 128):
        errs.append("bad cpus")
    if "partition" in sb and not re.match(r"^[A-Za-z0-9_-]+$", str(sb["partition"])):
        errs.append("bad partition")
    outs = spec.get("outputs", [])
    if not isinstance(outs, list) or len(outs) > 32:
        errs.append("outputs must be a list of at most 32 globs")
    else:
        for o in outs:
            if (not isinstance(o, str) or o.startswith("/") or ".." in o.split("/")
                    or not re.match(r"^[A-Za-z0-9_./*?{}\[\]-]+$", o)):
                errs.append("bad output glob %r" % o)
    for k in ("note", "requested_by"):
        if k in spec and (not isinstance(spec[k], str) or len(spec[k]) > 2000):
            errs.append("%s must be a string under 2000 chars" % k)
    if cfg is None or errs:
        return errs
    # local policy
    if kind == "sbatch":
        if not any(path_match(script, p) for p in cfg["allowed_scripts"]):
            errs.append("script %s is not in allowed_scripts %s" % (script, cfg["allowed_scripts"]))
        part = sb.get("partition") or cfg["default_partition"]
        if part not in cfg["allowed_partitions"] and part not in cfg["approval_partitions"]:
            errs.append("partition %s not allowed" % part)
        t = minutes(str(sb.get("time", "02:00:00")))
        if t > minutes(cfg["max_time"]):
            errs.append("time over max_time %s" % cfg["max_time"])
        if sb.get("cpus", 1) > cfg["max_cpus"]:
            errs.append("cpus over max_cpus %d" % cfg["max_cpus"])
    else:
        if not any(path_match(script, p) for p in cfg["allowed_login_scripts"]):
            errs.append("login script %s is not in allowed_login_scripts %s"
                        % (script, cfg["allowed_login_scripts"]))
    if not any(path_match(spec["code_branch"], p) for p in cfg["code_branches"]):
        errs.append("code_branch not in code_branches %s" % cfg["code_branches"])
    return errs


# ----------------------------------------------------------------- configuration

def hpcq_home():
    return os.path.expanduser(os.environ.get("HPCQ_HOME", "~/.hpcq"))


def load_config(path=None):
    path = path or os.path.join(hpcq_home(), "config.json")
    user = read_json(path)
    if user is None:
        sys.exit("no config at %s; run `hpcq.py install` first" % path)
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(user)
    subs = {"user": os.environ.get("USER", "user"), "hpcq_home": hpcq_home()}
    for k in ("base", "ssh_key"):
        if cfg.get(k):
            cfg[k] = os.path.expanduser(cfg[k].format(**subs))
    cfg["code_remote"] = cfg.get("code_remote") or cfg["queue_remote"]
    return cfg


def git_env(cfg):
    env = dict(os.environ)
    if cfg.get("ssh_key") and os.path.exists(cfg["ssh_key"]):
        env["GIT_SSH_COMMAND"] = (
            "ssh -i %s -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=%s "
            "-o StrictHostKeyChecking=accept-new"
            % (cfg["ssh_key"], os.path.join(hpcq_home(), "known_hosts")))
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


# ----------------------------------------------------------------- locking

class Lock(object):
    """flock if the filesystem supports it, else an mkdir lock that expires after 30 min."""

    def __init__(self, path):
        self.path, self.fd, self.dir = path, None, None

    def acquire(self):
        import fcntl
        self.fd = open(self.path, "a")
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                return False
        self.fd.close()
        self.fd = None
        self.dir = self.path + ".d"
        try:
            os.mkdir(self.dir)
            return True
        except OSError:
            if time.time() - os.path.getmtime(self.dir) > 1800:
                shutil.rmtree(self.dir, ignore_errors=True)
                return self.acquire()
            return False

    def release(self):
        if self.fd:
            self.fd.close()
        if self.dir:
            shutil.rmtree(self.dir, ignore_errors=True)


# ----------------------------------------------------------------- the poller

class Poller(object):
    def __init__(self, cfg, dry=False):
        self.cfg, self.dry = cfg, dry
        self.base = cfg["base"]
        self.qdir = os.path.join(self.base, "queue")
        self.cdir = os.path.join(self.base, "code.git")
        self.sdir = os.path.join(self.base, "state")
        self.env = git_env(cfg)
        self.events = []

    # --- git plumbing
    def git(self, *args, **kw):
        return run(["git"] + list(args), env=self.env, **kw)

    def ensure_clones(self):
        os.makedirs(self.sdir, exist_ok=True)
        br = self.cfg["queue_branch"]
        if not os.path.isdir(os.path.join(self.qdir, ".git")):
            self.git("clone", "--quiet", "--single-branch", "--branch", br,
                     self.cfg["queue_remote"], self.qdir, timeout=600)
            name = "hpcq-" + self.cfg["name"]
            self.git("-C", self.qdir, "config", "user.name", name)
            self.git("-C", self.qdir, "config", "user.email", name + "@hpcq.invalid")
        if not os.path.isdir(self.cdir):
            self.git("init", "--quiet", "--bare", self.cdir)
            self.git("-C", self.cdir, "remote", "add", "origin", self.cfg["code_remote"])

    def sync_queue(self):
        br = self.cfg["queue_branch"]
        self.git("-C", self.qdir, "fetch", "--quiet", "origin", br, timeout=600)
        self.git("-C", self.qdir, "reset", "--quiet", "--hard", "origin/" + br)
        self.git("-C", self.qdir, "clean", "-qfdx")

    def fetch_code(self, branch):
        self.git("-C", self.cdir, "fetch", "--quiet", "origin",
                 "+refs/heads/%s:refs/heads/%s" % (branch, branch), timeout=900)

    # --- state
    def state_path(self, jid):
        return os.path.join(self.sdir, jid + ".json")

    def load_state(self, jid):
        return read_json(self.state_path(jid))

    def save_state(self, st):
        st["updated"] = now()
        write_json(self.state_path(st["id"]), st)

    def run_dir(self, jid):
        return os.path.join(self.base, "runs", jid)

    # --- main loop
    def poll(self):
        self.ensure_clones()
        self.sync_queue()
        specs = self.read_specs()
        states = {}
        for jid in sorted(specs):
            spec, raw_hash = specs[jid]
            if not isinstance(spec, dict) or spec.get("target") != self.cfg["name"]:
                continue
            try:
                states[jid] = self.step(jid, spec, raw_hash)
            except Exception as e:  # one bad job must not stop the others
                log("job %s: %s" % (jid, e))
                st = self.load_state(jid) or {"id": jid, "state": "error"}
                st["error"] = str(e)[-1000:]
                self.save_state(st)
        self.publish()

    def read_specs(self):
        out = {}
        for p in glob.glob(os.path.join(self.qdir, "jobs", "*.json")):
            jid = os.path.basename(p)[:-5]
            with open(p, "rb") as f:
                raw = f.read()
            if len(raw) > 64 * 1024:
                spec = {"id": jid, "target": None}
            else:
                try:
                    spec = json.loads(raw.decode("utf-8"))
                except ValueError:
                    spec = None
            if spec is None:
                # unreadable spec: report it only if its file name says it is ours
                spec = {"id": jid, "target": self.cfg["name"], "_unreadable": True}
            out[jid] = (spec, hashlib.sha256(raw).hexdigest())
        return out

    def active_count(self):
        n = 0
        for p in glob.glob(os.path.join(self.sdir, "*.json")):
            st = read_json(p, {})
            if st.get("state") in ("submitting", "submitted", "running"):
                n += 1
        return n

    def step(self, jid, spec, raw_hash):
        st = self.load_state(jid)
        if st is None:
            st = {"id": jid, "target": self.cfg["name"], "received": now(),
                  "spec_sha256": raw_hash, "state": "received", "note": spec.get("note", "")}
            if spec.get("_unreadable"):
                errs = ["spec is not valid JSON"]
            elif spec.get("id") != jid:
                errs = ["spec id does not match its file name"]
            else:
                errs = validate_spec(spec, self.cfg)
            if errs:
                st.update(state="rejected", errors=errs)
                self.events.append("%s rejected" % jid)
                self.save_state(st)
                return st
            self.save_state(st)
        elif st.get("spec_sha256") != raw_hash and "spec_changed" not in st:
            st["spec_changed"] = "spec edited after it was received; the edit is ignored"
            self.save_state(st)
        s = st["state"]
        if s in ("rejected", "done", "cancelled"):
            return st
        cancel = os.path.exists(os.path.join(self.qdir, "cancel", jid))
        if cancel and s in ("received", "held", "waiting"):
            st["state"] = "cancelled"
            self.events.append("%s cancelled before submit" % jid)
            self.save_state(st)
            return st
        if s in ("received", "held", "waiting", "submitting"):
            return self.try_submit(st, spec)
        if s in ("submitted", "running"):
            if cancel and not st.get("cancel_sent"):
                self.cancel(st)
            return self.refresh(st, spec)
        return st

    # --- submit
    def needs_approval(self, spec):
        part = spec.get("sbatch", {}).get("partition") or self.cfg["default_partition"]
        return spec.get("kind", "sbatch") == "sbatch" and part in self.cfg["approval_partitions"]

    def approved(self, jid):
        return os.path.exists(os.path.join(self.base, "approvals", jid))

    def try_submit(self, st, spec):
        jid = st["id"]
        if self.needs_approval(spec) and not self.approved(jid):
            if st["state"] != "held":
                st.update(state="held", reason="partition needs approval: run "
                          "`hpcq.py approve %s` on the HPC" % jid)
                self.events.append("%s held for approval" % jid)
                self.save_state(st)
            return st
        if st["state"] == "submitting":       # a previous poll died mid-submit
            found = self.find_existing(jid, spec)
            if found:
                st.update(state="submitted", slurm_id=found)
                self.save_state(st)
                return st
        if self.active_count() >= self.cfg["max_active"]:
            if st["state"] != "waiting":
                st.update(state="waiting", reason="max_active=%d reached" % self.cfg["max_active"])
                self.save_state(st)
            return st
        code = self.prepare_code(jid, spec)
        if code is None:
            return self.load_state(jid)
        st.update(state="submitting", reason="")
        self.save_state(st)
        if spec.get("kind", "sbatch") == "login":
            self.start_login(st, spec, code)
        else:
            self.sbatch(st, spec, code)
        self.events.append("%s submitted" % jid)
        return st

    def prepare_code(self, jid, spec):
        branch, ref, script = spec["code_branch"], spec["ref"], spec["script"]
        rd = self.run_dir(jid)
        code = os.path.join(rd, "code")

        def reject(msg):
            st = self.load_state(jid)
            st.update(state="rejected", errors=[msg])
            self.events.append("%s rejected" % jid)
            self.save_state(st)
            return None

        self.fetch_code(branch)
        ok = self.git("-C", self.cdir, "merge-base", "--is-ancestor", ref, "refs/heads/" + branch,
                      check=False)
        if ok.returncode != 0:
            return reject("ref %s is not on branch %s" % (ref[:12], branch))
        ls = self.git("-C", self.cdir, "ls-tree", ref, "--", script).stdout.split()
        if len(ls) < 4 or ls[1] != "blob" or ls[0] not in ("100644", "100755"):
            return reject("script %s is not a regular tracked file at %s" % (script, ref[:12]))
        if not os.path.isdir(code):
            os.makedirs(rd, exist_ok=True)
            self.git("-C", self.cdir, "worktree", "add", "--quiet", "--detach", code, ref,
                     timeout=900)
        os.makedirs(os.path.join(rd, "out"), exist_ok=True)
        return code

    def job_env(self, spec, code):
        rd = self.run_dir(spec["id"])
        subs = {"code": code, "out": os.path.join(rd, "out"), "run": rd,
                "user": os.environ.get("USER", "")}
        env = dict(os.environ)
        env.pop("GIT_SSH_COMMAND", None)
        for k, v in list(self.cfg.get("job_env", {}).items()) + list(spec.get("env", {}).items()):
            for name, val in subs.items():
                v = v.replace("{%s}" % name, val)
            env[k] = v
        sdir = os.path.dirname(os.path.join(code, spec["script"]))
        env.update(HPCQ_ID=spec["id"], HPCQ_CODE=code, HPCQ_OUT=subs["out"], HPCQ_RUN=rd,
                   HPCQ_SCRIPT_DIR=sdir)
        if "REPO_DIR" not in spec.get("env", {}):
            env["REPO_DIR"] = sdir   # hpc_next scripts read this; $0 is a spool copy under sbatch
        return env

    def sbatch(self, st, spec, code):
        sb, cfg = spec.get("sbatch", {}), self.cfg
        rd = self.run_dir(st["id"])
        pattern = "slurm-%A_%a.out" if sb.get("array") else "slurm-%j.out"
        sdir = os.path.dirname(os.path.join(code, spec["script"]))
        cmd = ["sbatch", "--parsable", "--job-name", "hpcq-" + st["id"], "--chdir", sdir,
               "--output", os.path.join(rd, pattern), "--export", "ALL",
               "--partition", sb.get("partition") or cfg["default_partition"],
               "--time", str(sb.get("time", "02:00:00"))]
        gres = sb.get("gres", cfg["default_gres"])
        if gres:
            cmd += ["--gres", gres]
        if sb.get("cpus"):
            cmd += ["--cpus-per-task", str(sb["cpus"])]
        if sb.get("mem"):
            cmd += ["--mem", str(sb["mem"])]
        if sb.get("array"):
            cmd += ["--array", str(sb["array"])]
        if cfg.get("account"):
            cmd += ["--account", cfg["account"]]
        cmd += list(cfg.get("sbatch_extra", []))
        cmd += [os.path.join(code, spec["script"])] + list(spec.get("args", []))
        if self.dry:
            log("dry run: " + " ".join(cmd))
            st.update(state="received")
            self.save_state(st)
            return
        p = run(cmd, cwd=sdir, env=self.job_env(spec, code), check=False, timeout=120)
        if p.returncode != 0:
            st.update(state="done", slurm_state="SUBMIT_FAILED",
                      errors=[scrub(p.stderr.strip()[-1500:])])
        else:
            st.update(state="submitted", slurm_id=p.stdout.strip().split(";")[0],
                      submitted=now(), sbatch_cmd=" ".join(cmd[1:]))
        self.save_state(st)

    def start_login(self, st, spec, code):
        rd = self.run_dir(st["id"])
        rc = os.path.join(rd, "exit_code")
        logf = os.path.join(rd, "login.out")
        secs = str(int(self.cfg["login_max_minutes"]) * 60)
        wrapper = 'timeout "$1" bash "$2" "${@:4}" > "$3" 2>&1; echo $? > "%s"' % rc
        cmd = ["setsid", "nohup", "bash", "-c", wrapper, "hpcq", secs,
               os.path.join(code, spec["script"]), logf] + list(spec.get("args", []))
        p = subprocess.Popen(cmd, cwd=os.path.dirname(os.path.join(code, spec["script"])), env=self.job_env(spec, code),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        st.update(state="running", pid=p.pid, host=os.uname()[1], submitted=now(),
                  slurm_state="RUNNING")
        self.save_state(st)

    def find_existing(self, jid, spec):
        if spec.get("kind") == "login":
            return None
        p = run(["sacct", "-n", "-X", "-P", "--name", "hpcq-" + jid, "-S", "now-14days",
                 "-o", "JobIDRaw"], check=False)
        ids = [x.split("_")[0] for x in p.stdout.split() if x.strip()]
        return ids[-1] if ids else None

    def cancel(self, st):
        if st.get("pid"):
            try:
                os.killpg(os.getpgid(st["pid"]), 15)
            except OSError:
                pass
        elif st.get("slurm_id"):
            run(["scancel", st["slurm_id"]], check=False)
        st["cancel_sent"] = now()
        self.events.append("%s cancel sent" % st["id"])
        self.save_state(st)

    # --- status
    def slurm_state(self, sid):
        p = run(["sacct", "-n", "-X", "-P", "-j", sid,
                 "-o", "JobID,State,ExitCode,Elapsed,NodeList,Start,End"], check=False)
        rows = [r.split("|") for r in p.stdout.strip().splitlines() if r.count("|") >= 6]
        if not rows:
            q = run(["squeue", "-h", "-j", sid, "-o", "%T"], check=False)
            states = [x.strip() for x in q.stdout.split() if x.strip()]
            return (states[0] if states else None), {}
        tasks = {}
        for r in rows:
            tasks[r[0]] = {"state": r[1].split()[0], "exit": r[2], "elapsed": r[3],
                           "nodes": r[4], "start": r[5], "end": r[6]}
        states = [t["state"] for t in tasks.values()]
        if any(s not in TERMINAL for s in states):
            agg = "RUNNING" if "RUNNING" in states else states[0]
        elif all(s == "COMPLETED" for s in states):
            agg = "COMPLETED"
        else:
            agg = sorted(s for s in states if s != "COMPLETED")[0]
        return agg, tasks

    def login_state(self, st):
        rc = os.path.join(self.run_dir(st["id"]), "exit_code")
        if os.path.exists(rc):
            code = open(rc).read().strip()
            return ("COMPLETED" if code == "0" else ("TIMEOUT" if code == "124" else "FAILED")), \
                {"login": {"exit": code}}
        if st.get("host") != os.uname()[1]:
            return "RUNNING", {"login": {"note": "started on %s; poller now on %s"
                                         % (st.get("host"), os.uname()[1])}}
        try:
            os.kill(st["pid"], 0)
            return "RUNNING", {}
        except OSError:
            return "LOST", {}

    def refresh(self, st, spec):
        if st.get("pid"):
            agg, tasks = self.login_state(st)
        else:
            agg, tasks = self.slurm_state(st["slurm_id"])
        if agg is None:
            st["misses"] = st.get("misses", 0) + 1
            agg = "LOST" if st["misses"] >= 6 else st.get("slurm_state", "PENDING")
        else:
            st["misses"] = 0
        changed = agg != st.get("slurm_state")
        st["slurm_state"] = agg
        if tasks:
            st["tasks"] = tasks if len(tasks) <= 50 else {"n": len(tasks)}
        if agg in TERMINAL:
            st["state"] = "done"
            st["finished"] = now()
            self.harvest(st, spec)
            self.events.append("%s %s" % (st["id"], agg))
        else:
            st["state"] = "running" if agg == "RUNNING" else "submitted"
            last = st.get("log_at")
            due = last is None or (time.time() - dt.datetime.strptime(
                last[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp() > 900)
            if agg == "RUNNING" and (due or changed):
                st["log_tail"] = self.log_tail(st, 30)
                st["log_at"] = now()
                changed = True
        if changed and agg not in TERMINAL:
            self.events.append("%s %s" % (st["id"], agg))
        self.save_state(st)
        return st

    def logs(self, st):
        rd = self.run_dir(st["id"])
        return sorted(glob.glob(os.path.join(rd, "slurm-*.out")) +
                      glob.glob(os.path.join(rd, "login.out")))

    def log_tail(self, st, n):
        out = []
        for p in self.logs(st)[:3]:
            out.append("== %s ==\n%s" % (os.path.basename(p), tail(p, n)))
        return "\n".join(out)

    # --- harvest
    def harvest(self, st, spec):
        cfg = self.cfg
        rd = self.run_dir(st["id"])
        code, out = os.path.join(rd, "code"), os.path.join(rd, "out")
        dest = os.path.join(rd, "harvest")
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(os.path.join(dest, "logs"))
        for p in self.logs(st)[:20]:
            with open(os.path.join(dest, "logs", os.path.basename(p) + ".tail.txt"), "w") as f:
                f.write(tail(p, cfg["log_tail_lines"]) + "\n")
        cands = []
        for pat in spec.get("outputs", []):
            cands += [(code, p) for p in glob.glob(os.path.join(code, pat), recursive=True)]
        cands += [(out, p) for p in glob.glob(os.path.join(out, "**", "*"), recursive=True)]
        kept, skipped, total, seen = [], [], 0, set()
        lim_file, lim_job = cfg["max_file_mb"] * 2 ** 20, cfg["max_job_mb"] * 2 ** 20
        for root, p in cands:
            real, rroot = os.path.realpath(p), os.path.realpath(root)
            if real in seen or os.path.islink(p) or not os.path.isfile(p):
                continue
            seen.add(real)
            rel = os.path.relpath(real, rroot)
            if rel.startswith(".."):
                skipped.append([p, "outside run directory"])
                continue
            if root == out:
                rel = os.path.join("out", rel)
            ext = os.path.splitext(p)[1].lower()
            size = os.path.getsize(p)
            if ext not in cfg["allowed_ext"]:
                skipped.append([rel, "extension %s not allowed" % ext])
            elif size > lim_file:
                skipped.append([rel, "%.1f MB over max_file_mb" % (size / 2 ** 20)])
            elif total + size > lim_job or len(kept) >= cfg["max_files"]:
                skipped.append([rel, "job size or file count cap reached"])
            else:
                os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
                if ext in (".log", ".out", ".txt"):
                    with open(p, errors="replace") as fi, open(os.path.join(dest, rel), "w") as fo:
                        fo.write(scrub(fi.read()))
                else:
                    shutil.copyfile(p, os.path.join(dest, rel))
                kept.append([rel, size])
                total += size
        st.update(harvested=kept, skipped=skipped[:100], harvested_bytes=total,
                  log_tail=self.log_tail(st, 40), run_dir=rd)

    # --- publish
    def render(self):
        """Write status and results for this poller's jobs into the queue clone."""
        for p in glob.glob(os.path.join(self.sdir, "*.json")):
            st = read_json(p)
            if not st:
                continue
            jid = st["id"]
            write_json(os.path.join(self.qdir, "status", jid + ".json"), st)
            src = os.path.join(self.run_dir(jid), "harvest")
            dst = os.path.join(self.qdir, "results", jid)
            if st.get("state") == "done" and os.path.isdir(src):
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(src, dst)
        hb = os.path.join(self.qdir, "pollers", self.cfg["name"] + ".json")
        old = read_json(hb, {})
        last = old.get("last_poll", "1970-01-01T00:00:00")
        age = time.time() - dt.datetime.strptime(last[:19], "%Y-%m-%dT%H:%M:%S").replace(
            tzinfo=dt.timezone.utc).timestamp()
        if self.events or age > 60 * self.cfg["heartbeat_minutes"]:
            write_json(hb, {"name": self.cfg["name"], "last_poll": now(), "host": os.uname()[1],
                            "user": os.environ.get("USER"), "version": VERSION,
                            "active": self.active_count(), "max_active": self.cfg["max_active"],
                            "allowed_partitions": self.cfg["allowed_partitions"],
                            "allowed_scripts": self.cfg["allowed_scripts"]})

    def publish(self):
        if self.dry:
            return
        br = self.cfg["queue_branch"]
        for attempt in range(4):
            self.render()
            paths = [d for d in ("status", "results", "pollers")
                     if os.path.isdir(os.path.join(self.qdir, d))]
            if paths:
                self.git("-C", self.qdir, "add", "-A", "--", *paths)
            if not self.git("-C", self.qdir, "status", "--porcelain").stdout.strip():
                return
            msg = "hpcq(%s): %s" % (self.cfg["name"], "; ".join(self.events[:8]) or "heartbeat")
            self.git("-C", self.qdir, "commit", "--quiet", "-m", msg[:300])
            p = self.git("-C", self.qdir, "push", "--quiet", "origin", "HEAD:refs/heads/" + br,
                         check=False, timeout=600)
            if p.returncode == 0:
                return
            log("push rejected (attempt %d): %s" % (attempt + 1, p.stderr.strip()[-300:]))
            time.sleep(2 + 3 * attempt)
            self.sync_queue()
        raise RuntimeError("could not push status after 4 attempts")


# ----------------------------------------------------------------- HPC-side commands

def cmd_poll(a):
    cfg = load_config(a.config)
    os.makedirs(cfg["base"], exist_ok=True)
    lock = Lock(os.path.join(hpcq_home(), "poll.lock"))
    if not lock.acquire():
        log("another poll is running; exiting")
        return
    try:
        Poller(cfg, dry=a.dry_run).poll()
    finally:
        lock.release()


def cmd_approve(a):
    cfg = load_config(a.config)
    d = os.path.join(cfg["base"], "approvals")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, a.id), "w") as f:
        f.write("approved by %s at %s\n" % (os.environ.get("USER"), now()))
    print("approved %s; it is submitted on the next poll" % a.id)


def cmd_install(a):
    home = hpcq_home()
    os.makedirs(os.path.join(home, "bin"), exist_ok=True)
    os.chmod(home, 0o700)
    dst = os.path.join(home, "bin", "hpcq.py")
    if os.path.exists(dst):
        os.chmod(dst, 0o700)
    shutil.copyfile(os.path.abspath(__file__), dst)
    os.chmod(dst, 0o500)   # read-only, owner only: the poller never updates itself
    cfgp = os.path.join(home, "config.json")
    if not os.path.exists(cfgp):
        cfg = {k: DEFAULT_CONFIG[k] for k in ("name", "base", "queue_remote", "queue_branch",
                                              "allowed_scripts", "allowed_login_scripts",
                                              "allowed_partitions", "approval_partitions",
                                              "default_partition", "default_gres",
                                              "max_time", "max_active", "account",
                                              "sbatch_extra", "job_env")}
        cfg["name"] = a.name
        if a.queue_remote:
            cfg["queue_remote"] = a.queue_remote
        if a.base:
            cfg["base"] = a.base
        cfg["job_env"] = {"WORK": "/scratch/{user}/indicsync_v2".format(
            user=os.environ.get("USER", "user"))}
        write_json(cfgp, cfg)
        print("wrote %s (edit it to change policy)" % cfgp)
    else:
        print("kept existing %s" % cfgp)
    print("installed %s" % dst)
    print("next: python3 %s doctor" % dst)


def cmd_doctor(a):
    cfg = load_config(a.config)
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok = ok and good
        print("%-28s %s %s" % (name, "ok  " if good else "FAIL", detail))

    check("ssh key", os.path.exists(cfg["ssh_key"]), cfg["ssh_key"])
    for b in ("git", "sbatch", "sacct", "squeue", "scancel"):
        check("binary " + b, shutil.which(b) is not None)
    env = git_env(cfg)
    p = run(["git", "ls-remote", "--heads", cfg["queue_remote"]], env=env, check=False, timeout=60)
    check("git access to queue repo", p.returncode == 0, (p.stderr.strip()[-200:]
                                                          if p.returncode else ""))
    if p.returncode != 0 and "github.com:" in cfg["queue_remote"]:
        print("  if port 22 is blocked, set queue_remote to "
              "ssh://git@ssh.github.com:443/<owner>/<repo>.git")
    has_branch = ("refs/heads/" + cfg["queue_branch"]) in p.stdout
    check("queue branch exists", has_branch, cfg["queue_branch"])
    base_ok = True
    try:
        os.makedirs(cfg["base"], exist_ok=True)
        probe = os.path.join(cfg["base"], ".probe")
        open(probe, "w").write("x")
        os.remove(probe)
    except OSError as e:
        base_ok = False
        print("  ", e)
    check("base dir writable", base_ok, cfg["base"])
    cr = run(["crontab", "-l"], check=False)
    cron_ok = cr.returncode == 0 or "no crontab" in cr.stderr
    check("crontab allowed (login)", cron_ok, cr.stderr.strip()[:100] if not cron_ok else "")
    sc = run(["scrontab", "-l"], check=False) if shutil.which("scrontab") else None
    print("%-28s %s" % ("scrontab", "available" if sc and (sc.returncode == 0 or "no crontab"
                                                           in (sc.stderr or "")) else "not available"))
    print("\nall checks passed" if ok else "\nfix the FAIL lines, then re-run doctor")
    sys.exit(0 if ok else 1)


def cmd_schedule(a):
    cfg = load_config(a.config)
    py = sys.executable or "python3"
    me = os.path.join(hpcq_home(), "bin", "hpcq.py")
    logf = os.path.join(cfg["base"], "poll.log")
    env = "HPCQ_HOME=%s " % hpcq_home() if os.environ.get("HPCQ_HOME") else ""
    line = "*/%d * * * * %s%s %s poll >> %s 2>&1" % (a.every, env, py, me, logf)
    if a.how == "print":
        print(line)
        return
    tool = "crontab" if a.how == "cron" else "scrontab"
    cur = run([tool, "-l"], check=False).stdout if run([tool, "-l"], check=False).returncode == 0 \
        else ""
    keep = [l for l in cur.splitlines() if "hpcq.py poll" not in l]
    extra = []
    if tool == "scrontab":
        extra = ["#SCRON --partition=%s" % cfg["default_partition"], "#SCRON --time=00:10:00",
                 "#SCRON --cpus-per-task=1", "#SCRON --mem=512M"]
    new = "\n".join(keep + extra + [line]) + "\n"
    p = subprocess.run([tool, "-"], input=new, universal_newlines=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        sys.exit("%s refused: %s" % (tool, p.stderr.strip()))
    print("installed %s entry:\n%s\nlog: %s" % (tool, line, logf))


# ----------------------------------------------------------------- cloud-side commands

def qgit(qdir, *args, **kw):
    return run(["git", "-C", qdir] + list(args), **kw)


def push_queue(qdir, msg, paths):
    branch = qgit(qdir, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    qgit(qdir, "add", "--", *paths)
    qgit(qdir, "commit", "--quiet", "-m", msg)
    for attempt in range(4):
        if qgit(qdir, "push", "--quiet", "origin", "HEAD:refs/heads/" + branch,
                check=False, timeout=300).returncode == 0:
            return
        time.sleep(2 * (attempt + 1))
        qgit(qdir, "pull", "--quiet", "--rebase", "origin", branch, check=False, timeout=300)
    sys.exit("push to the queue failed 4 times")


def queue_dir(a):
    q = os.path.abspath(a.queue or os.environ.get("HPCQ_QUEUE", "../hpc-queue"))
    if not os.path.isdir(os.path.join(q, ".git")):
        sys.exit("queue clone not found at %s (pass --queue or set HPCQ_QUEUE)" % q)
    qgit(q, "pull", "--quiet", "--rebase", "origin",
         qgit(q, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip(), check=False, timeout=300)
    return q


def cmd_submit(a):
    q = queue_dir(a)
    code = os.path.abspath(a.code)
    if run(["git", "-C", code, "status", "--porcelain", "--untracked-files=no"]).stdout.strip() \
            and not a.allow_dirty:
        sys.exit("code repo has uncommitted changes to tracked files; commit them first "
                 "(only committed code reaches the HPC) or pass --allow-dirty")
    sha = run(["git", "-C", code, "rev-parse", "HEAD"]).stdout.strip()
    stem = re.sub(r"[^a-z0-9]+", "-", os.path.splitext(os.path.basename(a.script))[0].lower())
    jid = a.id or "%s-%s" % (dt.datetime.now(dt.timezone.utc).strftime("%y%m%d-%H%M%S"), stem.strip("-")[:30])
    sb = {"time": a.time}
    for k in ("partition", "gres", "mem", "array"):
        if getattr(a, k) is not None:
            sb[k] = getattr(a, k)
    if a.cpus:
        sb["cpus"] = a.cpus
    env = {}
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    spec = {"id": jid, "target": a.target, "kind": a.kind, "script": a.script,
            "code_branch": "code/" + jid, "ref": sha, "args": a.args, "env": env, "sbatch": sb,
            "outputs": a.out or [], "note": a.note or "", "requested_by": a.by or "",
            "created": now()}
    errs = validate_spec(spec)
    if not os.path.isfile(os.path.join(code, a.script)):
        errs.append("script %s not found in %s" % (a.script, code))
    if os.path.exists(os.path.join(q, "jobs", jid + ".json")):
        errs.append("job id %s already exists" % jid)
    if errs:
        sys.exit("invalid job:\n  " + "\n  ".join(errs))
    if a.dry_run:
        print(json.dumps(spec, indent=1))
        return
    remote = qgit(q, "remote", "get-url", "origin").stdout.strip()
    run(["git", "-C", code, "push", "--quiet", remote, "%s:refs/heads/code/%s" % (sha, jid)],
        timeout=900)
    write_json(os.path.join(q, "jobs", jid + ".json"), spec)
    push_queue(q, "job %s: %s on %s" % (jid, a.script, a.target), ["jobs/%s.json" % jid])
    print(json.dumps({"queued": jid, "target": a.target, "ref": sha[:12]}))


def cmd_status(a):
    q = queue_dir(a)
    if a.id:
        st = read_json(os.path.join(q, "status", a.id + ".json"))
        if st is None:
            spec = os.path.exists(os.path.join(q, "jobs", a.id + ".json"))
            print(json.dumps({"id": a.id, "state": "not yet seen by a poller" if spec
                              else "unknown id"}))
        else:
            if not a.full:
                st.pop("tasks", None)
            print(json.dumps(st, indent=1))
        return
    for p in sorted(glob.glob(os.path.join(q, "pollers", "*.json"))):
        hb = read_json(p, {})
        print("poller %-6s last poll %s  active %s/%s" % (hb.get("name"), hb.get("last_poll"),
                                                          hb.get("active"), hb.get("max_active")))
    rows = []
    for p in sorted(glob.glob(os.path.join(q, "jobs", "*.json")))[-a.limit:]:
        jid = os.path.basename(p)[:-5]
        st = read_json(os.path.join(q, "status", jid + ".json"), {})
        rows.append("%-40s %-10s %-14s %s" % (jid, st.get("state", "queued"),
                                              st.get("slurm_state", ""), st.get("slurm_id", "")))
    print("\n".join(rows) or "no jobs")


def cmd_cancel(a):
    q = queue_dir(a)
    p = os.path.join(q, "cancel", a.id)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").close()
    push_queue(q, "cancel %s" % a.id, ["cancel/" + a.id])
    print(json.dumps({"cancel_requested": a.id}))


def cmd_validate(a):
    spec = read_json(a.spec)
    cfg = load_config(a.config) if a.config else None
    errs = validate_spec(spec, cfg)
    print("\n".join(errs) or "ok")
    sys.exit(1 if errs else 0)


# ----------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(prog="hpcq.py", description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="version", version=VERSION)
    sub = ap.add_subparsers(dest="cmd")
    sub.required = True

    p = sub.add_parser("poll", help="HPC: one poll cycle (run by cron/scrontab)")
    p.add_argument("--config")
    p.add_argument("--dry-run", action="store_true", help="validate and print, never sbatch")
    p.set_defaults(fn=cmd_poll)

    p = sub.add_parser("approve", help="HPC: approve a held job (H200)")
    p.add_argument("id")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_approve)

    p = sub.add_parser("install", help="HPC: copy this file to $HPCQ_HOME/bin, write config")
    p.add_argument("--name", required=True, help="poller name, e.g. hpc5 or hpc")
    p.add_argument("--queue-remote")
    p.add_argument("--base", help="work dir for clones and runs (default /scratch/$USER/hpcq)")
    p.set_defaults(fn=cmd_install)

    p = sub.add_parser("doctor", help="HPC: check key, git access, Slurm, cron")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("schedule", help="HPC: install the poll entry in crontab or scrontab")
    p.add_argument("how", choices=["cron", "scron", "print"])
    p.add_argument("--every", type=int, default=5, help="minutes")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_schedule)

    p = sub.add_parser("submit", help="cloud: push code and queue a job")
    p.add_argument("script", help="repo-relative path, e.g. hpc_next/08_judges.sbatch")
    p.add_argument("args", nargs="*", help="script arguments (put them after --)")
    p.add_argument("--target", default="hpc5", help="which poller runs it (hpc5 or hpc)")
    p.add_argument("--kind", default="sbatch", choices=["sbatch", "login"])
    p.add_argument("--time", default="02:00:00")
    p.add_argument("--partition")
    p.add_argument("--gres")
    p.add_argument("--cpus", type=int)
    p.add_argument("--mem")
    p.add_argument("--array")
    p.add_argument("--env", action="append", metavar="K=V")
    p.add_argument("--out", action="append", metavar="GLOB",
                   help="files to bring back, relative to the repo root")
    p.add_argument("--note")
    p.add_argument("--by", help="who asked (thread link)")
    p.add_argument("--id")
    p.add_argument("--code", default=".")
    p.add_argument("--queue")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_submit)

    p = sub.add_parser("status", help="cloud: show job states")
    p.add_argument("id", nargs="?")
    p.add_argument("--queue")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--full", action="store_true")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("cancel", help="cloud: request cancellation")
    p.add_argument("id")
    p.add_argument("--queue")
    p.set_defaults(fn=cmd_cancel)

    p = sub.add_parser("validate", help="check a spec file (with --config: local policy too)")
    p.add_argument("spec")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_validate)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
