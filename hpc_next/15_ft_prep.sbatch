#!/bin/bash
# Judge fine-tune, step 1 (21 Nov 2026): turn the MultiTalk training clips into the
# exact input our scoring uses. Each clip goes through the same syncnet_python pipeline
# as 06_preprocess (S3FD + IoU tracker, 224 crops, 25 fps, min_face_size 40, min_track
# 25), via the same bridge. Each face track is kept with its own audio cut (pycrop avi),
# so audio and video stay aligned, and saved as mp4 with 16 kHz mono audio.
# No SyncNet confidence filter is applied: LatentSync's own data pipeline drops clips
# below SyncNet confidence 3 (preprocess/data_processing_pipeline.py), which would carry
# the judge's bias into the training data.
# Then writes train and validation lists per language. Validation is 1 in 10 YouTube
# videos (no speaker in both). All languages are cut to the same clip count.
# Resumable. Submit: sbatch --account=courses --qos=course --gres=gpu:1 15_ft_prep.sbatch
#SBATCH --job-name=ft_prep
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=slurm-%x-%j.log
export PATH="${FFMPEG_BIN:-/scratch/tanmay.mohan.ug24/indicsync_v2/bin}:$PATH"   # static ffmpeg lives here; compute nodes have none
set -uo pipefail
REPO_DIR=${REPO_DIR:-$(cd "$(dirname "$0")" && pwd)}
export REPO_DIR WORK=${WORK:-/scratch/$USER/indicsync_v2}
export RESULTS=${RESULTS:-$REPO_DIR/results}
[ -n "${CONDA_SH:-}" ] && source "$CONDA_SH" && conda activate "${ENV_NAME:-indicsync2}"

python - <<'PY'
import csv, glob, hashlib, importlib.util, os, random, runpy, shutil, subprocess, sys
from collections import defaultdict

work, results = os.environ["WORK"], os.environ["RESULTS"]
src, dst, lists = f"{work}/mt_train/clips", f"{work}/mt_train/tracks", f"{work}/mt_train/lists"
tmp_root = os.environ.get("BRIDGE_TMP", f"{work}/tmp_ft")
os.makedirs(dst, exist_ok=True); os.makedirs(lists, exist_ok=True)
spec = importlib.util.spec_from_file_location("bridge", os.environ["TRACKER_PY"])
bridge = importlib.util.module_from_spec(spec); spec.loader.exec_module(bridge)
bridge._patch_s3fd()
SN = bridge.SYNCNET_DIR

rows = list(csv.DictReader(open(f"{results}/multitalk_train.csv", newline="")))
todo = [r for r in rows if os.path.exists(f"{src}/{r['uid']}.mp4")
        and os.path.getsize(f"{src}/{r['uid']}.mp4") > 10000]
done_marker = f"{dst}/_done.txt"
done = set(open(done_marker).read().split()) if os.path.exists(done_marker) else set()
print(f"train clips on disk: {len(todo)} | already processed: {len(done)}", flush=True)
mark = open(done_marker, "a")
for n, r in enumerate(todo, 1):
    uid = r["uid"]
    if uid in done:
        continue
    tmp = f"{tmp_root}/ft_{os.getpid()}/{uid}"
    os.makedirs(tmp, exist_ok=True)
    argv, cwd = sys.argv[:], os.getcwd()
    try:
        os.chdir(SN)
        sys.argv = [f"{SN}/run_pipeline.py", "--videofile", f"{src}/{uid}.mp4", "--reference", uid,
                    "--data_dir", tmp, "--min_face_size", "40", "--min_track", "25"]
        runpy.run_path(f"{SN}/run_pipeline.py", run_name="__main__")
        for i, avi in enumerate(sorted(glob.glob(f"{tmp}/pycrop/{uid}/*.avi"))):
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", avi, "-r", "25",
                            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                            "-ac", "1", "-ar", "16000", "-c:a", "aac", f"{dst}/{uid}__t{i}.mp4"], check=True)
    except BaseException as e:  # run_pipeline may sys.exit on no faces
        if isinstance(e, KeyboardInterrupt):
            raise
        print("skip", uid, type(e).__name__, str(e)[:100], flush=True)
    finally:
        sys.argv = argv; os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)
    mark.write(uid + "\n"); mark.flush()
    if n % 200 == 0:
        print(f"{n}/{len(todo)}", flush=True)
mark.close()

meta = {r["uid"]: r for r in rows}
by = defaultdict(lambda: {"train": [], "val": []})
for p in glob.glob(f"{dst}/*.mp4"):
    if os.path.getsize(p) < 10000:
        continue
    r = meta.get(os.path.basename(p).split("__t")[0])
    if r is None:
        continue
    val = int(hashlib.sha1(r["speaker_id"].encode()).hexdigest(), 16) % 10 == 0
    by[r["group"]]["val" if val else "train"].append(p)
n = min(len(v["train"]) for v in by.values())
nv = min(len(v["val"]) for v in by.values())
for lang, v in by.items():
    for split, k in (("train", n), ("val", nv)):
        pool = sorted(v[split]); random.Random(0).shuffle(pool)   # random cut, not by video id
        with open(f"{lists}/{split}_{lang}.txt", "w") as f:
            f.write("\n".join(pool[:k]) + "\n")
    print(f"{lang}: tracks train {len(v['train'])} -> {n}, val {len(v['val'])} -> {nv}", flush=True)
PY
