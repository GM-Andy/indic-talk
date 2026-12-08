"""Kaggle driver for research/audit/audit_judges.py on MultiTalk (two T4 shards).

Inputs: datasets syncjudge-weights (repos + core weights), multitalk-rep-clips, syncaudit-code.
Extra judge weights are fetched from the same public URLs as hpcq/login/judges_setup.sh.
LIMIT (clips per language; 0 = all) is filled in by the push script.
"""
import glob, os, shutil, subprocess as sp, sys, tarfile

LIMIT = os.environ.get("LIMIT", "{LIMIT}")
JUDGES = os.environ.get("JUDGES", "{JUDGES}")
sh = lambda c: sp.run(c, shell=True, check=False)
# One install per package so a missing wheel cannot take the others down (Kaggle moved to Python 3.13,
# which has no mediapipe 0.10.14 wheel; newer mediapipe has only the Tasks API, used via MP_TASK).
for pkg in ("python_speech_features", "'diffusers==0.32.2'", "'transformers==4.53.3'", "'tokenizers==0.21.4'",
            "'huggingface-hub==0.34.4'", "'safetensors==0.5.3'", "omegaconf", "einops", "'mediapipe>=0.10.30'"):
    sh(f"pip install -q {pkg} 2>&1 | tail -1")
os.environ["MP_TASK"] = "/kaggle/tmp/face_landmarker.task"
sh("mkdir -p /kaggle/tmp && wget -q -O /kaggle/tmp/face_landmarker.task https://storage.googleapis.com/mediapipe-models/"
   "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
sh("python -c 'import python_speech_features, mediapipe, transformers, diffusers; print(\"imports ok\", mediapipe.__version__)'")
sh("nvidia-smi -L")


def find(name, d=False):
    hits = [h for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True) if os.path.isdir(h) == d]
    if not hits:
        sys.exit(f"missing {name}")
    return hits[0]


T = "/kaggle/tmp"; SW, JW = f"{T}/sw", f"{T}/judges"
CODE = os.path.dirname(find("audit_judges.py"))
W = os.path.dirname(find("syncnet_v2.model"))
if not os.path.exists(f"{SW}/Synchformer"):
    rp = os.path.dirname(find("syncnet_python", d=True))
    for d in ("syncnet_python", "LatentSync", "Synchformer"):
        shutil.copytree(os.path.join(rp, d), os.path.join(SW, d), symlinks=False)
E1 = "23-12-23T18-33-57"; D1 = f"{SW}/Synchformer/logs/sync_models/{E1}"; os.makedirs(D1, exist_ok=True)
for src, dst in ((f"{W}/sy.pt", f"{D1}/{E1}.pt"), (f"{W}/sy_cfg.yaml", f"{D1}/cfg-{E1}.yaml")):
    if not os.path.exists(dst):
        os.symlink(src, dst)
hn = f"{T}/hpc_next"; os.makedirs(hn, exist_ok=True)
for f in ("common.py", "judges_extra.py"):
    shutil.copy(f"{CODE}/{f}", f"{hn}/{f}")
setup = f"""
set -e
JW={JW}; SY_DIR={SW}/Synchformer; mkdir -p $JW/raw $JW/hf
get() {{ [ -s "$2" ] && return 0; curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }}
[ -d $JW/Wav2Lip ] || git clone -q https://github.com/Rudrabha/Wav2Lip.git $JW/Wav2Lip
git -C $JW/Wav2Lip checkout -q bac9a81e63ecc153202353372e5724b83d9e6322
get https://huggingface.co/Nekochu/Wav2Lip/resolve/3b29710a61ce62afe87ba6fc3f37bd85728f9af4/lipsync_expert.pth $JW/lipsync_expert.pth
echo "9b9936c721696446eeed353032cab242a8cf0eed8c46cde540366f6ae5493be5  $JW/lipsync_expert.pth" | sha256sum -c
E=24-01-04T16-39-21; D=$SY_DIR/logs/sync_models/$E; mkdir -p $D
A=https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/sync/sync_models/$E
get $A/$E.pt $D/$E.pt; get $A/cfg-$E.yaml $D/cfg-$E.yaml
R=79a71ee7ef7ece16ef8441a99384f78e2a09b5c1; JA=$JW/hf/japanese-avhubert-base; mkdir -p $JA
for f in config.json configuration_avhubert.py configuration_resnet.py decoder.py feature_extraction_avhubert.py model.safetensors modeling_avhubert.py modeling_resnet.py preprocessor_config.json; do
  get https://huggingface.co/enactic/japanese-avhubert-base/resolve/$R/$f $JA/$f; done
M=https://dl.fbaipublicfiles.com/avhubert/model
get $M/lrs3/clean-pretrain/base_lrs3_iter5.pt $JW/raw/base_lrs3_iter5.pt
get $M/lrs3_vox/clean-pretrain/base_vox_iter5.pt $JW/raw/base_vox_iter5.pt
get $M/lrs3_vox/vsr/large_vox_433h.pt $JW/raw/large_vox_433h.pt
for n in base_lrs3_iter5 base_vox_iter5 large_vox_433h; do
  [ -s $JW/hf/$n/model.safetensors ] || PYTHONPATH={hn} python -c "import judges_extra as J; J.convert_fairseq('$JW/raw/$n.pt', '$JW/hf/$n', '$JA'); print('converted $n')"
  rm -f $JW/raw/$n.pt
done
ls -la $JW $JW/hf
"""
sh(setup)
CL = f"{T}/clips"; os.makedirs(CL, exist_ok=True)
for c in glob.glob("/kaggle/input/**/mt_*.mp4", recursive=True):
    dst = os.path.join(CL, os.path.basename(c))
    if not os.path.exists(dst):
        os.symlink(c, dst)
for t in glob.glob("/kaggle/input/**/mt_clips_part*.tar", recursive=True):
    with tarfile.open(t) as tf:
        for m in tf.getmembers():
            if m.name.endswith(".mp4"):
                m.name = os.path.basename(m.name); tf.extract(m, CL)
print("clips:", len(os.listdir(CL)), flush=True)
NG = max(1, len(sp.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines()))
procs = []
for i in range(NG):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), OMP_NUM_THREADS="2", MPLCONFIGDIR=f"{T}/mpl")
    log = open(f"/kaggle/working/shard{i}.log", "w")
    args = [sys.executable, f"{CODE}/audit_judges.py", "--table", f"{CODE}/audit_multitalk.csv", "--clips", CL,
            "--out", f"/kaggle/working/audit_mt_{i}of{NG}.csv", "--sw", SW, "--w", W, "--jw", JW,
            "--hpcnext", hn, "--shard", f"{i}/{NG}", "--limit", LIMIT]
    if JUDGES and not JUDGES.startswith("{"):
        args += ["--judges", JUDGES]
    procs.append(sp.Popen(args, env=env, stdout=log, stderr=sp.STDOUT))
for p in procs:
    p.wait()
for i in range(NG):
    print(open(f"/kaggle/working/shard{i}.log").read()[-4000:], flush=True)
