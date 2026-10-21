"""Second judge: LatentSync's StableSyncNet (trained on VoxCeleb2 + HDTF, which are multilingual).

Writes the same .npz format as embed_clips.py (v, a, voiced, offset, sync_c, lse_d, ...), so
analyze_offsets.py runs unchanged. Row i of v covers video frames i..i+15 (affine-aligned face,
lower half, 256 px); row i of a covers the matching 16 frames of mel spectrogram. Sync-C / LSE-D here
use the same definition as for SyncNet (median minus min distance over lags), on StableSyncNet's
unit-length embeddings, so compare languages within a judge, not raw values across judges.

Preprocessing follows LatentSync's own pipeline: InsightFace 106-point landmarks, AlignRestore affine
warp to 256 px, normalise to [-1, 1], lower half, 16 frames stacked as 48 channels; audio mel from
latentsync.utils.audio.melspectrogram, 52 mel frames per 16 video frames.

Needs a LatentSync checkout (pinned commit, see j008) on --latentsync and its extra dependencies.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipaudit import media, syncnet_judge  # noqa: E402

NUM_FRAMES = 16
MEL_WIN = math.ceil(NUM_FRAMES / 5 * 16)  # 52, as in LatentSync's SyncNetDataset


def build(latentsync_dir, ckpt, insightface_root, device):
    sys.path.insert(0, latentsync_dir)
    from insightface.app import FaceAnalysis
    from omegaconf import OmegaConf

    from latentsync.models.stable_syncnet import StableSyncNet
    from latentsync.utils.affine_transform import AlignRestore
    from latentsync.utils.face_detector import FaceDetector
    from latentsync.utils.image_processor import ImageProcessor

    cfg = OmegaConf.load(os.path.join(latentsync_dir, "configs/syncnet/syncnet_16_pixel_attn.yaml"))
    net = StableSyncNet(OmegaConf.to_container(cfg.model)).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["state_dict"])
    net.eval()

    # LatentSync's FaceDetector hard-codes the CUDA ONNX provider; build the same detector on CPU instead.
    det = FaceDetector.__new__(FaceDetector)
    det.app = FaceAnalysis(allowed_modules=["detection", "landmark_2d_106"], root=insightface_root,
                           providers=["CPUExecutionProvider"])
    det.app.prepare(ctx_id=-1, det_size=(512, 512))

    res = cfg.data.resolution  # 256
    ip = ImageProcessor(resolution=res, device="cpu")
    ip.face_detector = det
    return net, ip, (lambda: AlignRestore(resolution=res, device=device)), res


@torch.no_grad()
def embed_clip(net, ip, new_restorer, res, frames_rgb, audio, device, batch=32):
    from latentsync.utils.audio import melspectrogram

    ip.restorer = new_restorer()  # smoothing state must not leak between clips
    faces = []
    for f in frames_rgb:
        face, _, _ = ip.affine_transform(f)  # (3, res, res) uint8
        faces.append(face)
    x = torch.stack(faces).float().to(device) / 255.0
    x = (x - 0.5) / 0.5  # same as transforms.Normalize([0.5], [0.5])
    x = x[:, :, res // 2:, :]  # lower half
    mel = torch.from_numpy(melspectrogram(audio.astype(np.float32) / 32768.0)).float()  # (80, T_mel)

    n = min(len(x) - NUM_FRAMES + 1, (mel.shape[1] - MEL_WIN) * 25 // 80)
    v_out, a_out = [], []
    for i in range(0, n, batch):
        idx = range(i, min(n, i + batch))
        vin = torch.stack([x[j:j + NUM_FRAMES].reshape(-1, res // 2, res) for j in idx])  # (b, 48, 128, 256)
        ain = torch.stack([mel[:, int(80.0 * j / 25):int(80.0 * j / 25) + MEL_WIN] for j in idx]).unsqueeze(1)
        ve, ae = net(vin, ain.to(device))
        v_out.append(ve.cpu())
        a_out.append(ae.cpu())
    return torch.cat(v_out).numpy(), torch.cat(a_out).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--latentsync", required=True, help="LatentSync checkout")
    p.add_argument("--ckpt", required=True, help="stable_syncnet.pt")
    p.add_argument("--insightface-root", required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, ip, new_restorer, res = build(args.latentsync, args.ckpt, args.insightface_root, device)
    rows = list(csv.DictReader(open(args.manifest)))
    if args.limit:
        rows = rows[:args.limit]
    emb_dir = os.path.join(args.out, "emb", "stable_syncnet")
    os.makedirs(emb_dir, exist_ok=True)
    log = open(os.path.join(args.out, "embed_stablesync_log.jsonl"), "a")
    for n, row in enumerate(rows):
        path = os.path.join(emb_dir, row["clip_id"] + ".npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        rec = {"clip_id": row["clip_id"], "language": row["language"]}
        try:
            start = float(row["start"]) if row.get("start") else None
            dur = float(row["duration"]) if row.get("duration") else None
            frames = media.load_frames(row["video"], start, dur, max_side=1280)[..., ::-1].copy()  # BGR -> RGB
            audio = media.load_audio(row.get("audio") or row["video"], start, dur)
            v, a = embed_clip(net, ip, new_restorer, res, frames, audio, device)
            offset, sync_c, lse_d = syncnet_judge.standard_scores(v, a)
            bbox, _ = ip.face_detector(frames[len(frames) // 2])  # face size covariate, middle frame
            face_px = float(max(bbox[2] - bbox[0], bbox[3] - bbox[1])) if bbox else float("nan")
            np.savez_compressed(path, v=v.astype(np.float16), a=a.astype(np.float16),
                                voiced=media.voiced_frames(audio), face_px=face_px,
                                offset=offset, sync_c=sync_c, lse_d=lse_d, n_frames=len(frames))
            rec.update(ok=True, offset=offset, sync_c=sync_c, lse_d=lse_d, seconds=round(time.time() - t0, 1))
        except Exception as e:  # keep going; failures are listed in the log
            rec.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[{n + 1}/{len(rows)}] {json.dumps({k: rec[k] for k in rec if k != 'trace'})}", flush=True)


if __name__ == "__main__":
    main()
