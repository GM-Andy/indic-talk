"""Generate balanced real vs LatentSync 1.6 AI-dubbed evaluation set from VoxBlink2 Split-B1."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_no_split_b2


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--per_lang", type=int, default=40)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()

    wdir = Path(args.work)
    man_p = Path(args.manifest) if args.manifest else (wdir / "articsync_v3/manifests/test_vb2_split_b1.csv")
    out_dir = Path(args.out_dir) if args.out_dir else (wdir / "articsync_v3/latentsync_b1")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clips").mkdir(exist_ok=True)
    (out_dir / "tmp").mkdir(exist_ok=True)

    df = pd.read_csv(man_p, dtype=str)
    assert_no_split_b2(df["speaker_id"].unique(), "generate_latentsync")
    by_uid = df.set_index("uid")

    picked = []
    for lg in ("en", "hi", "ja"):
        sub = df[(df["lang"] == lg) & (df["calib"] == "0")].drop_duplicates("speaker_id").head(args.per_lang)
        picked.append(sub)
    sel = pd.concat(picked, ignore_index=True)

    # Write combined manifest (real + fake) cleanly before sharded generation
    rows = []
    for r in sel.itertuples():
        donor_uid = str(r.donors).split(";")[0]
        rows.append(dict(
            uid=f"real_{r.uid}", base_uid=r.uid, donor_uid=donor_uid, label="real",
            lang=r.lang, speaker_id=r.speaker_id, mp4_path=str(out_dir / "clips" / f"real_{r.uid}.mp4"),
            src_mp4=r.mp4_path, src_donor_mp4=by_uid.loc[donor_uid, "mp4_path"],
        ))
        rows.append(dict(
            uid=f"fake_{r.uid}", base_uid=r.uid, donor_uid=donor_uid, label="fake",
            lang=r.lang, speaker_id=r.speaker_id, mp4_path=str(out_dir / "clips" / f"fake_{r.uid}.mp4"),
            src_mp4=r.mp4_path, src_donor_mp4=by_uid.loc[donor_uid, "mp4_path"],
        ))
    out_man = pd.DataFrame(rows)
    man_out_p = wdir / "articsync_v3/manifests/test_latentsync_b1.csv"
    man_out_p.parent.mkdir(parents=True, exist_ok=True)
    out_man.to_csv(man_out_p, index=False)

    si, sk = (int(x) for x in args.shard.split("/"))
    pairs_df = out_man[out_man["label"] == "fake"].iloc[si::sk].reset_index(drop=True)

    gen_ls = str(wdir / "software/LatentSync_gen")
    sys.path.insert(0, gen_ls)
    os.chdir(gen_ls)
    import torch
    from omegaconf import OmegaConf
    from diffusers import AutoencoderKL, DDIMScheduler
    from accelerate.utils import set_seed
    from DeepCache import DeepCacheSDHelper
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature

    cfg = OmegaConf.load("configs/unet/stage2_512.yaml")
    dtype = torch.float16
    pipe = LipsyncPipeline(
        vae=AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype),
        audio_encoder=Audio2Feature(
            model_path="checkpoints/whisper/tiny.pt",
            device="cuda",
            num_frames=cfg.data.num_frames,
            audio_feat_length=cfg.data.audio_feat_length,
        ),
        unet=UNet3DConditionModel.from_pretrained(
            OmegaConf.to_container(cfg.model), "checkpoints/latentsync_unet.pt", device="cpu"
        )[0].to(dtype=dtype),
        scheduler=DDIMScheduler.from_pretrained("configs"),
    ).to("cuda")
    pipe.vae.config.scaling_factor, pipe.vae.config.shift_factor = 0.18215, 0
    helper = DeepCacheSDHelper(pipe=pipe)
    helper.set_params(cache_interval=3, cache_branch_id=0)
    helper.enable()

    ffmpeg = str(wdir / "bin/ffmpeg") if (wdir / "bin/ffmpeg").exists() else "ffmpeg"
    t0 = time.time()
    done = fail = 0
    for idx, r in enumerate(pairs_df.itertuples(), 1):
        real_o = out_dir / "clips" / f"real_{r.base_uid}.mp4"
        fake_o = out_dir / "clips" / f"fake_{r.base_uid}.mp4"
        if not real_o.exists():
            subprocess.run(
                [ffmpeg, "-loglevel", "error", "-y", "-i", r.src_mp4, "-r", "25", "-c:v", "libx264", "-crf", "18",
                 "-ac", "1", "-ar", "16000", "-c:a", "aac", str(real_o)],
                check=True,
            )
        if fake_o.exists():
            continue
        tmp_wav = out_dir / "tmp" / f"{r.base_uid}_don.wav"
        raw_mp4 = out_dir / "tmp" / f"{r.base_uid}_raw.mp4"
        tmp_sub = out_dir / "tmp" / r.base_uid
        try:
            subprocess.run(
                [ffmpeg, "-loglevel", "error", "-y", "-i", r.src_donor_mp4, "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav)],
                check=True,
            )
            set_seed(42 + idx)
            pipe(
                video_path=r.src_mp4,
                audio_path=str(tmp_wav),
                video_out_path=str(raw_mp4),
                num_frames=cfg.data.num_frames,
                num_inference_steps=20,
                guidance_scale=1.5,
                weight_dtype=dtype,
                width=cfg.data.resolution,
                height=cfg.data.resolution,
                mask_image_path=cfg.data.mask_image_path,
                temp_dir=str(tmp_sub),
            )
            subprocess.run(
                [ffmpeg, "-loglevel", "error", "-y", "-i", str(raw_mp4), "-r", "25", "-c:v", "libx264", "-crf", "18",
                 "-ac", "1", "-ar", "16000", "-c:a", "aac", str(fake_o)],
                check=True,
            )
            if raw_mp4.exists():
                raw_mp4.unlink()
            done += 1
            if done % 10 == 0:
                print(f"[latentsync {si}/{sk}] {idx}/{len(pairs_df)} done={done} fail={fail} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            fail += 1
            print(f"[latentsync WARN] {r.base_uid}: {type(e).__name__}: {str(e)[:160]}", flush=True)
    print(f"[latentsync {si}/{sk}] FINISHED done={done} fail={fail} sec={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
