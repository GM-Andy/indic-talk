"""Stage 1: face-crop each clip and cache SyncNet embeddings plus the standard clip scores.

Manifest CSV columns: clip_id, language, video, and optionally audio, start, duration, speaker, source.
Shard with --shard i --num-shards n (SLURM array). Already-cached clips are skipped, so jobs can resume.
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipaudit import facecrop, media, syncnet_judge  # noqa: E402


def opt_float(row, key):
    v = row.get(key)
    return float(v) if v not in (None, "") else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--weights", default="weights")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--det-every", type=int, default=5)
    p.add_argument("--det-scale", type=float, default=0.25)
    p.add_argument("--max-side", type=int, default=1280, help="downscale large frames before detection and crop")
    p.add_argument("--save-crops", action="store_true", help="also save 224px crops (for debugging; large)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    det = facecrop.S3FD(os.path.join(args.weights, "sfd_face.pth"), device)
    judge = syncnet_judge.SyncNetJudge(os.path.join(args.weights, "syncnet_v2.model"), device)

    rows = list(csv.DictReader(open(args.manifest)))[args.shard::args.num_shards]
    emb_dir = os.path.join(args.out, "emb", judge.name)
    os.makedirs(emb_dir, exist_ok=True)
    log = open(os.path.join(args.out, f"embed_log_{args.shard}.jsonl"), "a")
    print(f"{len(rows)} clips on {device}", flush=True)

    for n, row in enumerate(rows):
        path = os.path.join(emb_dir, row["clip_id"] + ".npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        rec = {"clip_id": row["clip_id"], "language": row["language"]}
        try:
            start, dur = opt_float(row, "start"), opt_float(row, "duration")
            frames = media.load_frames(row["video"], start, dur, max_side=args.max_side)
            audio = media.load_audio(row.get("audio") or row["video"], start, dur)
            boxes = facecrop.track_largest_face(frames, det, every=args.det_every, scale=args.det_scale)
            if boxes is None:
                raise RuntimeError("face not found in enough frames")
            crops, face_px = facecrop.syncnet_crop(frames, boxes)
            v, a = judge.embed(crops, audio)
            offset, sync_c, lse_d = syncnet_judge.standard_scores(v, a)
            voiced = media.voiced_frames(audio)
            np.savez_compressed(path, v=v.astype(np.float16), a=a.astype(np.float16), voiced=voiced,
                                face_px=face_px, offset=offset, sync_c=sync_c, lse_d=lse_d,
                                mouth_motion=facecrop.mouth_motion(crops),
                                frame_h=frames.shape[1], n_frames=len(frames))
            if args.save_crops:
                np.save(path.replace(".npz", "_crops.npy"), crops)
            rec.update(ok=True, offset=offset, sync_c=sync_c, lse_d=lse_d, face_px=face_px,
                       seconds=round(time.time() - t0, 2), n_frames=len(frames))
        except Exception as e:  # keep going; failures are listed in the log
            rec.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=2))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{n + 1}/{len(rows)}] {json.dumps({k: rec[k] for k in rec if k != 'trace'})}", flush=True)


if __name__ == "__main__":
    main()
