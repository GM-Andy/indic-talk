"""Generator-ranking experiment (research/genrank/PREREG.md): inputs and generation.

usage: python gen.py MODE DESIGN_CSV GR_DIR [SHARD=0/1]
MODE inputs  (CPU, indicsync2 venv): donor wavs, plus the two anchors that need no generator:
             real = face clip with its own audio, none = face clip with the donor audio, untouched.
     w2l | w2lgan  (GPU, indicsync2 venv, env W2L=Wav2Lip repo): Wav2Lip / Wav2Lip-GAN, inference.py defaults.
     muse  (GPU, musetalk venv, env MUSE=MuseTalk repo): MuseTalk 1.5, scripts/inference.py defaults (fp32).
     ls    (GPU, latentsync_gen venv, env GEN_LS=LatentSync repo): LatentSync 1.6, inference.sh defaults
           (stage2_512, 20 steps, guidance 1.5, DeepCache), seed fixed per face.
Every output, anchors included, goes through the same ffmpeg normalisation: 25 fps, H.264 crf 18,
first 5.2 s, donor (or own) audio as 16 kHz mono AAC, so codec settings cannot differ between arms.
Output GR_DIR/gen/<arm>/<face_uid>.mp4; failures go to GR_DIR/logs/<arm>_<i>of<k>.csv. Resumable.
"""
import csv, hashlib, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import pandas as pd

MODE, DESIGN, GR = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
si, sk = (int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0/1").split("/"))
CLIPS = os.environ.get("CLIPS_ROOT", "/scratch/tanmay.mohan.ug24/indicsync_v2")
D = pd.read_csv(DESIGN, dtype=str).iloc[si::sk]
p = lambda s: Path(CLIPS + s[5:]) if s.startswith("CLIPS/") else Path(s)
WAV = GR / "wav"; WAV.mkdir(parents=True, exist_ok=True)
(GR / "logs").mkdir(exist_ok=True)
SEG = "5.2"


def ff(*a):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, a)], check=True)


def normalise(video, audio, out):
    """Video stream of `video` + audio of `audio` -> 25 fps, crf 18, 5.2 s, 16 kHz mono AAC."""
    tmp = str(out) + ".tmp.mp4"
    ff("-i", video, "-i", audio, "-map", "0:v:0", "-map", "1:a:0", "-t", SEG, "-r", "25", "-c:v", "libx264",
       "-crf", "18", "-pix_fmt", "yuv420p", "-ac", "1", "-ar", "16000", "-c:a", "aac", tmp)
    os.replace(tmp, out)


def run(arm, fn):
    od = GR / "gen" / arm; od.mkdir(parents=True, exist_ok=True)
    log = GR / "logs" / f"{arm}_{si}of{sk}.csv"
    new = not log.exists()
    fl = open(log, "a", newline=""); w = csv.writer(fl)
    if new:
        w.writerow(["face_uid", "ok", "sec", "err"])
    for r in D.itertuples():
        o = od / f"{r.face_uid}.mp4"
        if o.exists():
            continue
        t0 = time.time()
        try:
            fn(r, o)
            w.writerow([r.face_uid, True, f"{time.time() - t0:.1f}", ""])
        except Exception as e:                                  # noqa: BLE001
            w.writerow([r.face_uid, False, f"{time.time() - t0:.1f}", f"{type(e).__name__}: {e}"[:300]])
        fl.flush()
    n = len(list(od.glob("*.mp4")))
    print(f"{arm}: {n} outputs in {od}", flush=True)


def wav_of(r):
    return WAV / f"{r.donor_uid}.wav"


if MODE == "inputs":
    for r in D.itertuples():
        for uid, path in ((r.donor_uid, r.donor_path), (r.face_uid, r.face_path)):
            q = WAV / f"{uid}.wav"
            if not q.exists():
                ff("-i", p(path), "-t", SEG, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(q) + ".tmp.wav")
                os.replace(str(q) + ".tmp.wav", q)
    run("real", lambda r, o: normalise(p(r.face_path), WAV / f"{r.face_uid}.wav", o))
    run("none", lambda r, o: normalise(p(r.face_path), wav_of(r), o))

elif MODE in ("w2l", "w2lgan"):
    W = Path(os.environ["W2L"]).resolve()
    ck = W / "checkpoints" / ("wav2lip.pth" if MODE == "w2l" else "wav2lip_gan.pth")

    def w2l(r, o):
        (GR / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=GR / "tmp") as td:
            os.makedirs(f"{td}/temp")
            raw = f"{td}/out.mp4"
            res = subprocess.run([sys.executable, str(W / "inference.py"), "--checkpoint_path", str(ck), "--face",
                            str(p(r.face_path)), "--audio", str(wav_of(r)), "--outfile", raw],
                           cwd=td, capture_output=True, text=True)
            if not os.path.exists(raw):
                raise RuntimeError(("inference.py failed: " + (res.stderr or res.stdout)[-400:]).replace("\n", " | "))
            normalise(raw, wav_of(r), o)
    run(MODE, w2l)

elif MODE == "muse":
    import yaml
    M = Path(os.environ["MUSE"]).resolve()
    todo = [r for r in D.itertuples() if not (GR / "gen" / "muse" / f"{r.face_uid}.mp4").exists()]
    work = GR / "tmp" / f"muse_{si}of{sk}"; work.mkdir(parents=True, exist_ok=True)
    cfg = {f"task_{i}": dict(video_path=str(p(r.face_path)), audio_path=str(wav_of(r)), result_name=f"{r.face_uid}.mp4")
           for i, r in enumerate(todo)}
    yaml.safe_dump(cfg, open(work / "tasks.yaml", "w"))
    if todo:
        subprocess.run([sys.executable, "-m", "scripts.inference", "--inference_config", str(work / "tasks.yaml"),
                        "--result_dir", str(work / "res"), "--unet_model_path", "./models/musetalkV15/unet.pth",
                        "--unet_config", "./models/musetalkV15/musetalk.json", "--version", "v15"], cwd=M)

    def muse(r, o):
        raw = work / "res" / "v15" / f"{r.face_uid}.mp4"
        if not raw.exists():
            raise FileNotFoundError("MuseTalk wrote no output")
        normalise(raw, wav_of(r), o)
    run("muse", muse)

elif MODE == "ls":
    G = os.environ["GEN_LS"]
    sys.path.insert(0, G); os.chdir(G)
    import torch
    from omegaconf import OmegaConf
    from diffusers import AutoencoderKL, DDIMScheduler
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature
    from accelerate.utils import set_seed
    from DeepCache import DeepCacheSDHelper
    cfg = OmegaConf.load("configs/unet/stage2_512.yaml")
    dtype = torch.float16
    pipe = LipsyncPipeline(
        vae=AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype),
        audio_encoder=Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cuda",
                                    num_frames=cfg.data.num_frames, audio_feat_length=cfg.data.audio_feat_length),
        unet=UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model), "checkpoints/latentsync_unet.pt",
                                                  device="cpu")[0].to(dtype=dtype),
        scheduler=DDIMScheduler.from_pretrained("configs")).to("cuda")
    pipe.vae.config.scaling_factor, pipe.vae.config.shift_factor = 0.18215, 0
    h = DeepCacheSDHelper(pipe=pipe); h.set_params(cache_interval=3, cache_branch_id=0); h.enable()

    def ls(r, o):
        tmp = GR / "tmp" / f"ls_{r.face_uid}"; raw = GR / "tmp" / f"ls_{r.face_uid}.mp4"
        set_seed(int(hashlib.md5(r.face_uid.encode()).hexdigest()[:6], 16))
        try:
            pipe(video_path=str(p(r.face_path)), audio_path=str(wav_of(r)), video_out_path=str(raw),
                 num_frames=cfg.data.num_frames, num_inference_steps=20, guidance_scale=1.5, weight_dtype=dtype,
                 width=cfg.data.resolution, height=cfg.data.resolution, mask_image_path=cfg.data.mask_image_path,
                 temp_dir=str(tmp))
            normalise(raw, wav_of(r), o)
        finally:
            raw.unlink(missing_ok=True); shutil.rmtree(tmp, ignore_errors=True); torch.cuda.empty_cache()
    run("ls", ls)
    print("peak GiB", torch.cuda.max_memory_reserved() / 2**30)
else:
    sys.exit(f"unknown MODE {MODE}")
