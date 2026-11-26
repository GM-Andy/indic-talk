"""Kaggle driver for rep_judges.py: two shards, one per T4. Outputs land in /kaggle/working."""
import glob, os, shutil, subprocess as sp, sys, tarfile

LIMIT = os.environ.get("LIMIT", "{LIMIT}")          # filled in by push script; "0" = all
sp.run("pip install -q python_speech_features 'diffusers==0.32.2' 'transformers==4.48.0' "
       "'huggingface-hub==0.30.2' omegaconf einops", shell=True)
print(sp.run("nvidia-smi -L; ls /kaggle/input/*", shell=True, capture_output=True, text=True).stdout, flush=True)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        sys.exit(f"missing {name}")
    return hits[0]


W = os.path.dirname(find("syncnet_v2.model"))
SW = "/kaggle/tmp/sw"
if not os.path.exists(SW):
    os.makedirs(SW)
    rp = glob.glob("/kaggle/input/**/syncnet_python", recursive=True)
    if rp:
        for d in ("syncnet_python", "LatentSync", "Synchformer"):
            shutil.copytree(os.path.join(os.path.dirname(rp[0]), d), os.path.join(SW, d))
    else:
        tarfile.open(find("repos.tar")).extractall(SW)
CODE = os.path.dirname(find("rep_judges.py"))
SAMPLE = find("mt_sample.csv")
clips = glob.glob("/kaggle/input/**/mt_*.mp4", recursive=True)
CL = "/kaggle/tmp/clips"
os.makedirs(CL, exist_ok=True)
for c in clips:
    dst = os.path.join(CL, os.path.basename(c))
    if not os.path.exists(dst):
        os.symlink(c, dst)
for t in glob.glob("/kaggle/input/**/mt_clips_part*.tar", recursive=True):
    with tarfile.open(t) as tf:
        for m in tf.getmembers():
            if m.name.endswith(".mp4"):
                m.name = os.path.basename(m.name)
                tf.extract(m, CL)
print("clips:", len(os.listdir(CL)), flush=True)
NG = max(1, len(sp.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines()))
prev = glob.glob("/kaggle/input/**/judges_prev*.csv", recursive=True)
skip = []
if prev:
    import pandas as pd
    pd.concat([pd.read_csv(f) for f in prev]).to_csv("/kaggle/tmp/prev.csv", index=False)
    skip = ["--skip", "/kaggle/tmp/prev.csv"]
    print("skipping uids from", prev, flush=True)
procs = []
for i in range(NG):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
    log = open(f"/kaggle/working/shard{i}.log", "w")
    procs.append(sp.Popen([sys.executable, f"{CODE}/rep_judges.py", "--clips", CL, "--sample", SAMPLE,
                           "--out", f"/kaggle/working/judges_s{i}.csv", "--sw", SW, "--w", W,
                           "--shard", f"{i}/{NG}", "--limit", LIMIT] + skip, env=env, stdout=log, stderr=sp.STDOUT))
for p in procs:
    p.wait()
for i in range(NG):
    print(open(f"/kaggle/working/shard{i}.log").read()[-3000:])
