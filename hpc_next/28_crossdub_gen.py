"""Cross-dub arm, step 2 (GPU, latentsync_gen venv): generate every design row with LatentSync 1.6.

usage: python 28_crossdub_gen.py OUT_DIR [SHARD=0/1]
Same settings as LatentSync's inference.sh (stage2_512, 20 steps, guidance 1.5, DeepCache), seed
fixed per row. The pipeline is built once. Output OUT_DIR/gen/<uid>.mp4 normalised to 25 fps,
16 kHz mono AAC (what replication/rep_judges.py reads). Resumable; failures go to gen_log.csv.
"""
import csv, hashlib, os, subprocess, sys, time
from pathlib import Path
import pandas as pd

OUT = Path(sys.argv[1]).resolve()
si, sk = (int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0/1").split("/"))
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

d = pd.read_csv(OUT / "design.csv").iloc[si::sk]
(OUT / "gen").mkdir(exist_ok=True)
log = OUT / f"gen_log_{si}of{sk}.csv"
new = not log.exists()
fl = open(log, "a", newline=""); w = csv.writer(fl)
if new:
    w.writerow(["uid", "ok", "sec", "err"])
for r in d.itertuples():
    o = OUT / "gen" / f"{r.uid}.mp4"
    if o.exists():
        continue
    t0, raw, tmp = time.time(), OUT / "gen" / f"{r.uid}.raw.mp4", OUT / "tmp" / r.uid
    try:
        set_seed(int(hashlib.md5(r.uid.encode()).hexdigest()[:6], 16))
        pipe(video_path=str(OUT / "in" / f"{r.face}.mp4"), audio_path=str(OUT / "in" / f"{r.donor}.wav"),
             video_out_path=str(raw), num_frames=cfg.data.num_frames, num_inference_steps=20,
             guidance_scale=1.5, weight_dtype=dtype, width=cfg.data.resolution, height=cfg.data.resolution,
             mask_image_path=cfg.data.mask_image_path, temp_dir=str(tmp))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-r", "25", "-c:v", "libx264", "-crf", "18",
                        "-ac", "1", "-ar", "16000", "-c:a", "aac", str(o) + ".tmp.mp4"], check=True)
        os.replace(str(o) + ".tmp.mp4", o); raw.unlink(missing_ok=True)
        w.writerow([r.uid, True, f"{time.time() - t0:.1f}", ""])
    except Exception as e:
        w.writerow([r.uid, False, f"{time.time() - t0:.1f}", f"{type(e).__name__}: {e}"[:200]])
        torch.cuda.empty_cache()
    fl.flush()
print("generated:", len(list((OUT / "gen").glob("*.mp4"))), "peak GiB", torch.cuda.max_memory_reserved() / 2**30)
