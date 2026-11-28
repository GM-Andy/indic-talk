"""Equivalence and speed check for fast_judges.SynchVisCache against the JUDGE_LIB synch_score / synch_probs.

Run inside the judge environment after JUDGE_LIB has been extracted (24_streams.sbatch does that), or standalone
with --sy_dir (CPU allowed; sets up the Synchformer model the same way JUDGE_LIB does).
python speedup/bench_synch.py --videos a.mp4,b.mp4 [--sy_dir DIR --ckpt 23-12-23T18-33-57] [--shifts 0,-2,2,-5,5,-10,10]
Per video: old = synch_score(prep, shift) for every shift (full model each time); new = SynchVisCache.score.
Also a swap check: the same video with a different wav (cache must recompute audio only).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def build_standalone(sy_dir, exp):
    """The JUDGE_LIB Synchformer construction (08_judges.sbatch), minus LatentSync and StableSyncNet."""
    import torchvision
    from omegaconf import OmegaConf
    sys.path[:0] = [sy_dir, f"{sy_dir}/model/modules/feat_extractors/visual"]
    from utils.utils import instantiate_from_config
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = OmegaConf.load(f"{sy_dir}/logs/sync_models/{exp}/cfg-{exp}.yaml")
    for k in ("afeat_extractor", "vfeat_extractor"):
        cfg.model.params[k].params.ckpt_path = None
    cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
        ".modules.feature_selector.", ".sync_model.")
    synch = instantiate_from_config(cfg.model).to(dev).eval()
    synch.load_state_dict(torch.load(f"{sy_dir}/logs/sync_models/{exp}/{exp}.pt", map_location="cpu",
                                     weights_only=False)["model"])
    tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
    if dev == "cpu":       # RGBToHalfToZeroOne makes fp16 video; CPU conv3d needs fp32 (both paths use this tf)
        base = tf
        def tf(item):
            item = base(item)
            item["video"] = item["video"].float()
            return item
    grid = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls))
    return synch, tf, cfg, dev, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--sy_dir", default=os.environ.get("SY_DIR", ""))
    ap.add_argument("--ckpt", default=os.environ.get("SY_CKPT", "23-12-23T18-33-57"))
    ap.add_argument("--shifts", default="0,-2,2,-5,5,-10,10")
    a = ap.parse_args()
    import cv2
    from scipy.io import wavfile
    FPS = 25.0
    synch, tf, cfg, dev, GRID = build_standalone(a.sy_dir, a.ckpt)
    half = bool(cfg.training.use_half_precision)

    def read_frames(p):
        cap, out = cv2.VideoCapture(str(p)), []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(fr)
        return out

    def synch_prep(frames, wav):                    # JUDGE_LIB synch_prep, verbatim logic
        v = torch.from_numpy(np.asarray(frames)[..., ::-1].copy()).permute(0, 3, 1, 2)
        sr, arr = wavfile.read(str(wav))
        arr = arr.astype(np.float32) / (32768.0 if arr.dtype == np.int16 else 1.0)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        need_s, dur = 5.0, min(len(arr) / sr, v.shape[0] / FPS)
        if dur < need_s - 1e-6:
            nf, ns = int(dur * FPS), int(dur * sr)
            reps = int(np.ceil(need_s / dur))
            v = v[:nf].repeat(reps, 1, 1, 1)[:int(round(need_s * FPS))]
            arr = np.tile(arr[:ns], reps)[:int(need_s * sr)]
        return v, torch.from_numpy(arr), {"video_fps": FPS, "audio_fps": float(sr), "looped": dur < need_s - 1e-6}

    LAST = len(GRID) - 1

    def synch_score(prep, shift):                    # JUDGE_LIB synch_score, verbatim logic
        v, aa, info = prep
        n = int(round(shift / FPS * info["audio_fps"]))
        if n > 0:
            aa = torch.cat([torch.zeros(min(n, aa.shape[0]), dtype=aa.dtype), aa])[:len(aa)]
        elif n < 0:
            aa = torch.cat([aa[-n:], torch.zeros(min(-n, aa.shape[0]), dtype=aa.dtype)])[:len(aa)]
        item = dict(video=v, audio=aa, meta={"video": {"fps": [info["video_fps"]]}, "audio": {"framerate": [info["audio_fps"]]}},
                    path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
        b = torch.utils.data.default_collate([tf(item)])
        with torch.no_grad(), torch.autocast("cuda", enabled=half):
            _, logits = synch(b["video"].to(dev), b["audio"].to(dev))
        p = torch.softmax(logits[0].float(), -1).cpu().numpy()
        truth = int(np.clip(np.argmin(np.abs(GRID + shift / FPS)), 0, LAST))
        return float(p[truth]), float(GRID[int(logits[0].argmax())]) * FPS, p

    from fast_judges import SynchVisCache
    sc = SynchVisCache(synch, tf, cfg, dev, GRID, FPS)
    shifts = [int(s) for s in a.shifts.split(",")]
    vids = a.videos.split(",")
    t_old = t_new = 0.0
    worst_p = 0.0
    agree = n = 0
    sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
    for i, vp in enumerate(vids):
        wav = os.path.splitext(vp)[0] + ".wav"
        frames = read_frames(vp)
        prep = synch_prep(frames, wav)
        donor = os.path.splitext(vids[(i + 1) % len(vids)])[0] + ".wav"
        sync(); t = time.time()
        old = [synch_score(prep, k) for k in shifts]
        old_sw = synch_score(synch_prep(frames, donor), 0)
        sync(); t_old += time.time() - t
        sync(); t = time.time()
        new = [sc.score(prep, k) for k in shifts]
        new_sw = sc.score(synch_prep(frames, donor), 0)
        sync(); t_new += time.time() - t
        for (po, oo, _), (pn, on) in zip(old + [old_sw], new + [new_sw]):
            worst_p = max(worst_p, abs(po - pn)); agree += oo == on; n += 1
            print(f"{os.path.basename(vp)}  p_true old {po:.6f} new {pn:.6f}  pred old {oo:+.1f} new {on:+.1f}")
    print(f"\n{len(vids)} videos x ({len(shifts)} shifts + 1 swap) on {dev}, half={half}: max |d p_true| {worst_p:.2e}, "
          f"pred offsets equal {agree}/{n}; cache hits {sc.hits} misses {sc.misses}")
    print(f"seconds per video: old {t_old / len(vids):.2f}  new {t_new / len(vids):.2f}  speed-up {t_old / max(t_new, 1e-9):.1f}x")


if __name__ == "__main__":
    main()
