"""Run ArticSync-ACV inference on a single talking-head video clip."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.features import (
    HOP,
    MediaPipeBoxer,
    MMSWrapper,
    MVSRWrapper,
    delta_rms_f32,
    read_video_frames_224,
    read_wav_float32,
)
from articsync.model import ArticSyncACVModel
from articsync.scoring import score_pair_curves


def main():
    ap = argparse.ArgumentParser(description="Score audio-visual synchronization on a single video.")
    ap.add_argument("--video", required=True, help="Path to input .mp4 / video file")
    ap.add_argument("--ckpt", required=True, help="Path to trained ArticSync-ACV .pt checkpoint")
    ap.add_argument("--sw_root", default="/scratch/tanmay.mohan.ug24/indicsync_v2/software", help="Path containing modern/multivsr and face_landmarker.task")
    ap.add_argument("--threshold", type=float, default=0.0, help="Calibrated log-odds threshold (default 0.0 => P(in_sync)>=0.5)")
    ap.add_argument("--no_crop", action="store_true", help="Skip face bounding-box crop (input already a face crop)")
    ap.add_argument("--max_t", type=int, default=150)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["cfg"]
    is_ft = cfg.get("finetune_mvsr", False)

    model = ArticSyncACVModel(
        arch=cfg.get("arch", "acv"),
        use_vtp=cfg["use_vtp"],
        use_mvsr=cfg.get("use_mvsr", True),
        use_deconv=cfg.get("use_deconv", True),
        use_peak_pool=cfg.get("use_peak_pool", True),
        use_null_head=cfg.get("use_null_head", True),
        finetune_mvsr=is_ft,
        lora_r=cfg.get("lora_r", 16),
        sw_root=args.sw_root,
        delta_in=cfg["delta_in"],
        delta_out=cfg["delta_out"],
    ).to(dev).eval()
    model.load_trainable_state_dict(ck["state"])

    sw = Path(args.sw_root)
    mp4 = Path(args.video)
    wav = read_wav_float32(mp4, sw.parent)
    mp_det = None if args.no_crop else MediaPipeBoxer(sw)
    frames = read_video_frames_224(mp4, max_t=args.max_t, face_crop_if_wide=(not args.no_crop), mp_detector=mp_det)
    T = min(len(frames), len(wav) // HOP, args.max_t)
    frames = frames[:T]

    mv = MVSRWrapper(sw, dev)
    mm = MMSWrapper(dev)
    vtp_np, mvsr_np = mv(frames)
    mms_np = mm(wav, T)

    with torch.no_grad():
        mm_t = torch.from_numpy(delta_rms_f32(mms_np)).to(dev).unsqueeze(0)
        if is_ft:
            rvt_t = torch.from_numpy(vtp_np.astype(np.float32)).to(dev).unsqueeze(0)
            vt_t = torch.from_numpy(delta_rms_f32(vtp_np)).to(dev).unsqueeze(0) if cfg["use_vtp"] else None
            zv = model.encode_v(mvsr=None, vtp=vt_t, raw_vtp=rvt_t)[0]
        else:
            mv_t = torch.from_numpy(delta_rms_f32(mvsr_np)).to(dev).unsqueeze(0)
            vt_t = torch.from_numpy(delta_rms_f32(vtp_np)).to(dev).unsqueeze(0) if cfg["use_vtp"] else None
            zv = model.encode_v(mvsr=mv_t, vtp=vt_t, raw_vtp=None)[0]
        za = model.encode_a(mm_t)[0]
        res = score_pair_curves(model, zv, [za])

    log_odds = float(res["sync_logodds"][0])
    prob = float(res["sync_prob"][0])
    off_frames = float(res["pred_offset"][0])
    out = {
        "video": str(mp4),
        "frames": int(T),
        "sync_logodds": round(log_odds, 4),
        "sync_probability": round(prob, 4),
        "null_swap_probability": round(float(res["null_prob"][0]), 4),
        "in_sync": bool(log_odds >= args.threshold),
        "estimated_offset_frames": int(round(off_frames)),
        "estimated_offset_ms": round(off_frames * 40.0, 1),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
