"""Build a self-contained Kaggle kernel for the course runs.

The kernel script embeds the repo files it needs (base64), sets up the judges as in the
indicsync-judge-bench kernel (pinned commits, py3.10 uv venv, torch 2.7.1 cu126), then runs
course/kaggle/<job>.sh. Weights come from the attached dataset iztanmaymohan/indicsync-judgesw
when present, else from the public URLs.
Usage: python course/kaggle/build.py JOB OUTDIR   (JOB = diag | fix)  then  kaggle kernels push -p OUTDIR
"""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
job, outdir = sys.argv[1], Path(sys.argv[2])
outdir.mkdir(parents=True, exist_ok=True)
FILES = ["course/diag.py", "course/train_fix.py", "course/eval_fix.py", "course/kaggle/setup.sh",
         f"course/kaggle/{job}.sh", "hpc_next/internals_lib.py", "hpc_next/results_hpc/judge_sample.csv",
         "fix/extract.py", "fix/manifest_train2.csv"]
blob = {f: base64.b64encode((ROOT / f).read_bytes()).decode() for f in FILES}
src = f'''import base64, os, subprocess
FILES = {json.dumps(blob)}
R = "/kaggle/tmp/repo"
for f, b in FILES.items():
    p = os.path.join(R, f); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").write(base64.b64decode(b))
os.makedirs("/kaggle/working/out", exist_ok=True)
r = subprocess.run("bash /kaggle/tmp/repo/course/kaggle/setup.sh > /kaggle/working/out/setup_log.txt 2>&1; "
                   "bash /kaggle/tmp/repo/course/kaggle/{job}.sh 2>&1 | tee /kaggle/working/out/run_log.txt | tail -60",
                   shell=True, capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-3000:])
'''
(outdir / f"course-{job}.py").write_text(src)
meta = {"id": f"iztanmaymohan/indicsync-course-{job}", "title": f"indicsync-course-{job}",
        "code_file": f"course-{job}.py", "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": ["iztanmaymohan/indicsync-versions", "iztanmaymohan/indicsync-judgesw"],
        "kernel_sources": [], "competition_sources": [], "machine_shape": "NvidiaTeslaT4"}
(outdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("built", outdir, sum(len(b) for b in blob.values()) // 1024, "KB embedded")
