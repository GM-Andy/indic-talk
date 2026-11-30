"""Generate balanced real vs LatentSync 1.6 AI-dubbed evaluation set from VoxBlink2 Split-B1."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path


def _raw_spk(spk: str) -> str:
    s = str(spk)
    for pref in ("voxblink2:", "vb2:", "vb2w2:", "vb2b:"):
        if s.startswith(pref):
            s = s[len(pref):]
    return s


def assert_no_split_b2(speakers, context: str = ""):
    bad = []
    for spk in speakers:
        raw = _raw_spk(spk)
        if raw.startswith("id") and raw[2:].isdigit():
            if int(hashlib.sha1(raw.encode()).hexdigest(), 16) % 4 == 3:
                bad.append(str(spk))
    if bad:
        raise RuntimeError(f"Split-B2 lockbox violation in {context}: {bad[:5]}")


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"), help="Root holding clips/, feats/ and software/ (see data/README.md)")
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

    with open(man_p, "r", newline="") as f:
        in_rows = list(csv.DictReader(f))
    assert_no_split_b2({r["speaker_id"] for r in in_rows}, "generate_latentsync")
    by_uid = {r["uid"]: r for r in in_rows}

    sel = []
    for lg in ("en", "hi", "ja"):
        seen_spk = set()
        for r in in_rows:
            if r["lang"] == lg and str(r.get("calib", "")) == "0" and r["speaker_id"] not in seen_spk:
                seen_spk.add(r["speaker_id"])
                sel.append(r)
                if len(seen_spk) >= args.per_lang:
                    break

    # Write combined manifest (real + fake) atomically before sharded generation
    rows = []
    for r in sel:
        donor_uid = str(r.get("donors", "")).split(";")[0]
        donor_mp4 = by_uid[donor_uid]["mp4_path"]
        rows.append(dict(
            uid=f"real_{r['uid']}", base_uid=r["uid"], donor_uid=donor_uid, label="real",
            lang=r["lang"], speaker_id=r["speaker_id"], mp4_path=str(out_dir / "clips" / f"real_{r['uid']}.mp4"),
            src_mp4=r["mp4_path"], src_donor_mp4=donor_mp4,
        ))
        rows.append(dict(
            uid=f"fake_{r['uid']}", base_uid=r["uid"], donor_uid=donor_uid, label="fake",
            lang=r["lang"], speaker_id=r["speaker_id"], mp4_path=str(out_dir / "clips" / f"fake_{r['uid']}.mp4"),
            src_mp4=r["mp4_path"], src_donor_mp4=donor_mp4,
        ))

    man_out_p = wdir / "articsync_v3/manifests/test_latentsync_b1.csv"
    man_out_p.parent.mkdir(parents=True, exist_ok=True)
    cols = ["uid", "base_uid", "donor_uid", "label", "lang", "speaker_id", "mp4_path", "src_mp4", "src_donor_mp4"]
    tmp_man = man_out_p.with_suffix(".tmp.csv")
    with open(tmp_man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_man, man_out_p)

    si, sk = (int(x) for x in args.shard.split("/"))
    fake_rows = [r for r in rows if r["label"] == "fake"][si::sk]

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
    for idx, r in enumerate(fake_rows, 1):
        base_uid = r["base_uid"]
        src_mp4 = r["src_mp4"]
        src_donor_mp4 = r["src_donor_mp4"]
        real_o = out_dir / "clips" / f"real_{base_uid}.mp4"
        fake_o = out_dir / "clips" / f"fake_{base_uid}.mp4"
        if not real_o.exists():
            subprocess.run(
                [ffmpeg, "-loglevel", "error", "-y", "-i", src_mp4, "-r", "25", "-c:v", "libx264", "-crf", "18",
                 "-ac", "1", "-ar", "16000", "-c:a", "aac", str(real_o)],
                check=True,
            )
        if fake_o.exists():
            continue
        tmp_wav = out_dir / "tmp" / f"{base_uid}_don.wav"
        raw_mp4 = out_dir / "tmp" / f"{base_uid}_raw.mp4"
        tmp_sub = out_dir / "tmp" / base_uid
        try:
            subprocess.run(
                [ffmpeg, "-loglevel", "error", "-y", "-i", src_donor_mp4, "-vn", "-ac", "1", "-ar", "16000", str(tmp_wav)],
                check=True,
            )
            set_seed(42 + idx)
            pipe(
                video_path=src_mp4,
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
                print(f"[latentsync {si}/{sk}] {idx}/{len(fake_rows)} done={done} fail={fail} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            fail += 1
            print(f"[latentsync WARN] {base_uid}: {type(e).__name__}: {str(e)[:160]}", flush=True)
    print(f"[latentsync {si}/{sk}] FINISHED done={done} fail={fail} sec={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
