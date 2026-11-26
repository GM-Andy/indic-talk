#!/usr/bin/env python3
"""End-to-end test of hpcq with a local bare repo as GitHub and a fake Slurm.

Run: python3 hpcq/test_hpcq.py   (no cluster, no network)
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HPCQ = os.path.join(HERE, "hpcq.py")
sys.path.insert(0, HERE)
import hpcq  # noqa: E402

FAKE_SBATCH = r'''#!/usr/bin/env python3
# Fake sbatch: run the script right away, record the result for fake sacct.
import os, subprocess, sys
st = os.environ["FAKE_SLURM"]; a = sys.argv[1:]
opts = {}; i = 0
while a[i].startswith("--"):
    if a[i] in ("--parsable",): i += 1; continue
    opts[a[i]] = a[i + 1]; i += 2
script, args = a[i], a[i + 1:]
n = len(os.listdir(st)) + 1000
open(os.path.join(st, "%d.argv" % n), "w").write(" ".join(sys.argv[1:]))
if opts.get("--partition") == "bogus": sys.stderr.write("invalid partition\n"); sys.exit(1)
out = opts["--output"].replace("%j", str(n))
with open(out, "w") as f:
    rc = subprocess.call(["bash", script] + args, stdout=f, stderr=subprocess.STDOUT,
                         cwd=opts["--chdir"])
name = opts["--job-name"]
open(os.path.join(st, "%d" % n), "w").write("%s|%s|%d:0|00:00:01|node1|s|e|%s" % (
    n, "COMPLETED" if rc == 0 else "FAILED", rc, name))
print(n)
'''
FAKE_SACCT = r'''#!/usr/bin/env python3
import os, sys
st = os.environ["FAKE_SLURM"]; a = sys.argv[1:]
rows = [open(os.path.join(st, f)).read() for f in sorted(os.listdir(st)) if f.isdigit()]
if "-j" in a:
    j = a[a.index("-j") + 1]; rows = [r for r in rows if r.split("|")[0] == j]
    print("\n".join("|".join(r.split("|")[:7]) for r in rows))
elif "--name" in a:
    n = a[a.index("--name") + 1]; print("\n".join(r.split("|")[0] for r in rows if r.endswith(n)))
'''


def sh(*cmd, **kw):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, **kw)
    if p.returncode:
        raise AssertionError("%s -> %d\n%s" % (" ".join(cmd), p.returncode, p.stderr[-2000:]))
    return p.stdout


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp(prefix="hpcq-test-")
        t = self.t
        bin_ = os.path.join(t, "bin")
        os.makedirs(bin_)
        for name, body in (("sbatch", FAKE_SBATCH), ("sacct", FAKE_SACCT),
                           ("squeue", "#!/bin/sh\n"), ("scancel", "#!/bin/sh\n")):
            p = os.path.join(bin_, name)
            open(p, "w").write(body)
            os.chmod(p, 0o755)
        os.makedirs(os.path.join(t, "slurm"))
        self.env = dict(os.environ, PATH=bin_ + os.pathsep + os.environ["PATH"],
                        FAKE_SLURM=os.path.join(t, "slurm"), HPCQ_HOME=os.path.join(t, "home"),
                        GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                        GIT_COMMITTER_EMAIL="t@t")
        os.environ.update(self.env)
        # "GitHub": a bare repo with a queue branch
        self.remote = os.path.join(t, "remote.git")
        sh("git", "init", "-q", "--bare", self.remote)
        seed = os.path.join(t, "seed")
        sh("git", "init", "-q", "-b", "queue", seed)
        open(os.path.join(seed, "README.md"), "w").write("queue\n")
        sh("git", "-C", seed, "add", ".")
        sh("git", "-C", seed, "commit", "-qm", "init")
        sh("git", "-C", seed, "push", "-q", self.remote, "queue")
        # cloud side: a code repo and a queue clone
        self.code = os.path.join(t, "code")
        os.makedirs(os.path.join(self.code, "hpc_next", "results"))
        open(os.path.join(self.code, "hpc_next", "ok.sbatch"), "w").write(textwrap.dedent("""\
            #!/bin/bash
            #SBATCH --partition=h200
            echo "args: $@ work=$WORK n=$MAX_PER_LANG token=hf_abcdefghijklmnopqrstuvwx"
            R=$REPO_DIR/results; mkdir -p $R; echo "cwd=$(basename $PWD)"
            echo "lang,score" > $R/judges.csv
            echo "en,1" >> $R/judges.csv
            head -c 2000000 /dev/zero > $R/big.csv
            echo x > $R/clip.mp4
            echo summary > "$HPCQ_OUT/summary.md"
            """))
        open(os.path.join(self.code, "hpc_next", "fail.sbatch"), "w").write("echo boom; exit 3\n")
        open(os.path.join(self.code, "evil.sh"), "w").write("echo pwned\n")
        sh("git", "init", "-q", self.code)
        sh("git", "-C", self.code, "add", ".")
        sh("git", "-C", self.code, "commit", "-qm", "code")
        self.q = os.path.join(t, "q")
        sh("git", "clone", "-q", "--branch", "queue", self.remote, self.q)
        # HPC side
        sh(sys.executable, HPCQ, "install", "--name", "hpc5", "--queue-remote", self.remote,
           "--base", os.path.join(t, "base"))
        cfgp = os.path.join(t, "home", "config.json")
        cfg = json.load(open(cfgp))
        cfg.update(max_file_mb=1, job_env={"WORK": "/scratch/{user}/w"})
        json.dump(cfg, open(cfgp, "w"))

    def submit(self, *args):
        return sh(sys.executable, HPCQ, "submit", "--queue", self.q, "--code", self.code, *args)

    def poll(self):
        return sh(sys.executable, os.path.join(self.t, "home", "bin", "hpcq.py"), "poll")

    def status(self, jid):
        sh("git", "-C", self.q, "pull", "-q", "--rebase", "origin", "queue")
        return json.load(open(os.path.join(self.q, "status", jid + ".json")))

    def test_flow(self):
        self.submit("hpc_next/ok.sbatch", "--id", "job-ok", "--env", "MAX_PER_LANG=30",
                    "--out", "hpc_next/results/*", "--", "--lang", "ja")
        self.submit("hpc_next/fail.sbatch", "--id", "job-fail")
        self.submit("hpc_next/ok.sbatch", "--id", "job-h200", "--partition", "h200")
        self.submit("hpc_next/ok.sbatch", "--id", "job-other", "--target", "hpc")
        # a hand-written malicious spec: script outside the allowlist
        sha = sh("git", "-C", self.code, "rev-parse", "HEAD").strip()
        sh("git", "-C", self.code, "push", "-q", self.remote, "HEAD:refs/heads/code/job-evil")
        os.makedirs(os.path.join(self.q, "jobs"), exist_ok=True)
        json.dump({"id": "job-evil", "target": "hpc5", "script": "evil.sh",
                   "code_branch": "code/job-evil", "ref": sha, "args": ["x"]},
                  open(os.path.join(self.q, "jobs", "job-evil.json"), "w"))
        sh("git", "-C", self.q, "add", ".")
        sh("git", "-C", self.q, "commit", "-qm", "evil")
        sh("git", "-C", self.q, "push", "-q", "origin", "HEAD:queue")

        self.poll()   # submits (fake sbatch finishes immediately)
        self.poll()   # sees COMPLETED, harvests, pushes
        ok = self.status("job-ok")
        self.assertEqual(ok["state"], "done")
        self.assertEqual(ok["slurm_state"], "COMPLETED")
        kept = {k for k, _ in ok["harvested"]}
        self.assertIn("hpc_next/results/judges.csv", kept)
        self.assertIn("out/summary.md", kept)
        skipped = dict(ok["skipped"])
        self.assertIn("over max_file_mb", skipped["hpc_next/results/big.csv"])
        self.assertIn("not allowed", skipped["hpc_next/results/clip.mp4"])
        logs = os.listdir(os.path.join(self.q, "results", "job-ok", "logs"))
        log = open(os.path.join(self.q, "results", "job-ok", "logs", logs[0])).read()
        self.assertIn("args: --lang ja", log)
        self.assertIn("n=30", log)
        self.assertIn("cwd=hpc_next", log)
        self.assertIn("work=/scratch/", log)
        self.assertNotIn("hf_abcdefghijklmnop", log)
        # command line overrides the script's #SBATCH --partition=h200
        argv = open(os.path.join(self.t, "slurm", "1000.argv")).read()
        self.assertIn("--partition rtx", argv)

        self.assertEqual(self.status("job-fail")["slurm_state"], "FAILED")
        self.assertEqual(self.status("job-h200")["state"], "held")
        ev = self.status("job-evil")
        self.assertEqual(ev["state"], "rejected")
        self.assertTrue(any("allowed_scripts" in e for e in ev["errors"]))
        self.assertFalse(os.path.exists(os.path.join(self.q, "status", "job-other.json")))
        self.assertTrue(os.path.exists(os.path.join(self.q, "pollers", "hpc5.json")))

        # approval releases the held job; idempotent re-polls submit nothing new
        n_before = len([f for f in os.listdir(os.path.join(self.t, "slurm")) if f.isdigit()])
        sh(sys.executable, os.path.join(self.t, "home", "bin", "hpcq.py"), "approve", "job-h200")
        self.poll()
        self.poll()
        self.poll()
        n_after = len([f for f in os.listdir(os.path.join(self.t, "slurm")) if f.isdigit()])
        self.assertEqual(n_after, n_before + 1)
        self.assertEqual(self.status("job-h200")["slurm_state"], "COMPLETED")

    def test_cancel_before_submit_and_bad_partition(self):
        self.submit("hpc_next/ok.sbatch", "--id", "job-c", "--partition", "h200")
        self.poll()
        sh(sys.executable, HPCQ, "cancel", "job-c", "--queue", self.q)
        self.poll()
        self.assertEqual(self.status("job-c")["state"], "cancelled")
        self.submit("hpc_next/ok.sbatch", "--id", "job-p", "--partition", "gpu")
        self.poll()
        self.assertEqual(self.status("job-p")["state"], "rejected")

    def test_login_kind(self):
        cfgp = os.path.join(self.t, "home", "config.json")
        cfg = json.load(open(cfgp))
        cfg["allowed_login_scripts"] = ["hpc_next/*.sbatch"]
        json.dump(cfg, open(cfgp, "w"))
        self.submit("hpc_next/fail.sbatch", "--id", "job-login", "--kind", "login", "--", "a")
        self.poll()
        import time
        time.sleep(1)
        self.poll()
        st = self.status("job-login")
        self.assertEqual(st["slurm_state"], "FAILED")
        self.assertIn("boom", st["log_tail"])

    def test_validation(self):
        good = {"id": "abc", "target": "hpc5", "script": "hpc_next/a.sbatch",
                "code_branch": "code/abc", "ref": "a" * 40}
        self.assertEqual(hpcq.validate_spec(good), [])
        for bad in ({"args": ["$(id)"]}, {"args": ["a b"]}, {"env": {"LD_PRELOAD": "x"}},
                    {"env": {"PATH": "/tmp"}}, {"script": "../x.sbatch"},
                    {"script": "/etc/x"}, {"outputs": ["../../.ssh/*"]},
                    {"sbatch": {"nodelist": "n1"}}, {"ref": "main"}, {"shell": "x"}):
            spec = dict(good, **bad)
            self.assertTrue(hpcq.validate_spec(spec), bad)
        self.assertTrue(hpcq.path_match("hpc_next/a.sbatch", "hpc_next/*.sbatch"))
        self.assertFalse(hpcq.path_match("x/hpc_next/a.sbatch", "hpc_next/*.sbatch"))
        self.assertFalse(hpcq.path_match("hpc_next/d/a.sbatch", "hpc_next/*.sbatch"))
        self.assertEqual(hpcq.minutes("2-00:00:00"), 2880)
        self.assertEqual(hpcq.minutes("02:30:00"), 150)
        self.assertEqual(hpcq.minutes("45"), 45)


if __name__ == "__main__":
    unittest.main()
