"""Offline GPU feature extractor for MultiVSR (vtp, mvsr) + MMS layer-15 across official benchmarks.

Modes:
  eval_talkvid : 577 clips x 6 official doses (v_null, v_fps8, v_crf34, v_crf40, v_occ75, v_occfh50)
                 + 5 raw-wave shifted MMS audio tracks (0, -5, -3, 3, 5) -> articsync_feats/talkvid/
  eval_vb2_dev : 574 clips x 5 official doses (v_null, v_fps8, v_crf34, v_occ75, v_occfh50)
                 + 5 raw-wave shifted MMS audio tracks (0, -5, -3, 3, 5) -> articsync_feats/vb2_dev/
  train_mt     : 4,400 MultiTalk clips (2,200 en + 2,200 ja) x (clean + real pixel-level stress aug)
                 + MMS clean audio -> articsync_feats/mt/

Resumable, strictly offline (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1), zero Split-B access.
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchaudio
from scipy.io import wavfile

FPS, SR, HOP = 25, 16000, 640
SHIFTS = (0, -5, -3, 3, 5)
TALKVID_CONDS = ("v_null", "v_fps8", "v_crf34", "v_crf40", "v_occ75", "v_occfh50")
VB2_CONDS = ("v_null", "v_fps8", "v_crf34", "v_occ75", "v_occfh50")
_MOUTH = (0.28, 0.72, 0.60, 0.92)


def assert_zero_split_b(speakers):
    leaks = []
    for s in speakers:
        raw = str(s).replace("voxblink2:", "")
        if raw.startswith("id") and int(hashlib.sha1(raw.encode()).hexdigest(), 16) % 2 == 1:
            leaks.append(raw)
    assert not leaks, f"SPLIT B LEAK DETECTED: {leaks[:5]}"


def resolve_clip_paths(wdir: Path, dataset: str, uid: str, cond: str):
    if dataset == "talkvid":
        if cond == "r100":
            d = wdir / "versions" / uid
        elif cond in ("v_null", "v_crf40", "v_fps12", "v_blur2", "v_res112"):
            d = wdir / "bk_versions" / uid
        else:
            d = wdir / "bk_versions_dose" / uid
    elif dataset == "vb2_dev":
        d = wdir / "bk_versions_vb2dose" / uid
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return d / f"{cond}.mp4", d / f"{cond}.wav"


def read_frames_224(mp4_path: Path, max_t: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    fr = []
    while len(fr) < max_t:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[:2] != (224, 224):
            f = cv2.resize(f, (224, 224))
        fr.append(f)
    cap.release()
    if not fr:
        raise RuntimeError(f"Empty video: {mp4_path}")
    return np.ascontiguousarray(np.stack(fr, axis=0), dtype=np.uint8)


def read_wav_float32(wav_path: Path) -> np.ndarray:
    sr, a = wavfile.read(str(wav_path))
    if a.ndim > 1:
        a = a.mean(axis=1)
    if a.dtype == np.int16:
        x = a.astype(np.float32) / 32768.0
    elif np.abs(a).max() > 2.0:
        x = a.astype(np.float32) / 32768.0
    else:
        x = a.astype(np.float32)
    if sr != SR:
        import math
        from scipy.signal import resample_poly
        g = math.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x


def shift_audio_f32(wav: np.ndarray, shift_frames: int) -> np.ndarray:
    if shift_frames == 0:
        return wav
    n = int(round(shift_frames * SR / FPS))
    y = np.zeros_like(wav)
    if n > 0:
        if n < len(wav):
            y[n:] = wav[: len(wav) - n]
    else:
        k = -n
        if k < len(wav):
            y[: len(wav) - k] = wav[k:]
    return y


def resample_rows(x: np.ndarray, T: int) -> np.ndarray:
    x = np.asarray(x)
    if len(x) == T:
        return x
    idx = np.clip(np.floor((np.arange(T) + 0.5) * len(x) / T).astype(int), 0, len(x) - 1)
    return x[idx]


def low_evidence_pixel_aug(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Timing-preserving pixel-level augmentation: articulation attenuation + fps hold + blur + occasional mouth occ."""
    fr = frames.astype(np.float32)
    mu = fr.mean(axis=0, keepdims=True)
    fr = mu + float(rng.uniform(0.3, 0.75)) * (fr - mu)
    if rng.random() < 0.5:
        st = int(rng.choice([2, 3]))
        idx = (np.arange(len(fr)) // st) * st
        fr = fr[idx]
    out = np.clip(fr, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        sz = int(rng.integers(56, 112))
        out = np.stack([cv2.resize(cv2.resize(f, (sz, sz), interpolation=cv2.INTER_AREA), (224, 224)) for f in out])
    if rng.random() < 0.25:
        h, w = out.shape[1:3]
        x0, x1, y0, y1 = int(_MOUTH[0] * w), int(_MOUTH[1] * w), int(_MOUTH[2] * h), int(_MOUTH[3] * h)
        f_occ = float(rng.uniform(0.45, 0.80))
        out[:, y0:y1, x0 : x0 + int(round(f_occ * (x1 - x0)))] = 128
    return out


class MVSRWrapper:
    def __init__(self, sw_root: Path, dev: str):
        mvsr_repo = str(sw_root / "multivsr")
        pylib = str(sw_root / "pylib")
        if pylib not in sys.path:
            sys.path.insert(0, pylib)
        if mvsr_repo not in sys.path:
            sys.path.insert(0, mvsr_repo)
        from models import build_model, build_visual_encoder

        self.dev = dev
        self.model = build_model().to(dev).eval()
        sd = torch.load(str(sw_root / "multivsr/checkpoints/model.pth"), map_location="cpu")["state_dict"]
        self.model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in sd.items()})
        self.enc = build_visual_encoder().to(dev).eval()
        sd_fe = torch.load(str(sw_root / "multivsr/checkpoints/feature_extractor.pth"), map_location="cpu")["state_dict"]
        self.enc.load_state_dict({k.replace("module.face_encoder.", ""): v for k, v in sd_fe.items() if "face_encoder" in k})

    @torch.no_grad()
    def __call__(self, fr: np.ndarray):
        x = np.stack([cv2.resize(f, (160, 160))[:, :, ::-1] for f in fr]).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(3, 0, 1, 2)[None]
        o = (160 - 96) // 2
        x = x[:, :, :, o : o + 96, o : o + 96].contiguous().to(self.dev)
        T = x.shape[2]
        with torch.autocast("cuda", dtype=torch.float16, enabled=(self.dev == "cuda")):
            vtp = self.enc(x)
            mask = torch.ones(1, 1, vtp.shape[1], dtype=torch.long, device=self.dev)
            mem, _ = self.model.encode(vtp, mask)
        vtp_np = resample_rows(vtp[0].float().cpu().numpy(), T).astype(np.float16)
        mem_np = resample_rows(mem[0].float().cpu().numpy(), T).astype(np.float16)
        return vtp_np, mem_np


class MMSWrapper:
    def __init__(self, dev: str, layer: int = 15):
        self.dev = dev
        self.layer = layer
        self.model = torchaudio.pipelines.MMS_FA.get_model(with_star=False).to(dev).eval()

    @torch.no_grad()
    def __call__(self, wav: np.ndarray, T: int) -> np.ndarray:
        need = min(len(wav), T * HOP)
        w = torch.from_numpy(wav[:need]).to(self.dev)[None]
        with torch.autocast("cuda", dtype=torch.float16, enabled=(self.dev == "cuda")):
            hs, _ = self.model.extract_features(w, num_layers=self.layer)
        h = hs[-1][0].float()
        n = min(h.shape[0] // 2, T)
        z = h[: 2 * n].reshape(n, 2, -1).mean(1)
        if n < T:
            z = torch.cat([z, z[-1:].expand(T - n, -1)], dim=0)
        return z.cpu().numpy().astype(np.float16)


def atomic_save_npz(path: Path, **kw):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(str(tmp), **kw)
    os.replace(tmp, path)


def run_eval_mode(dataset: str, man_path: Path, conds: tuple, out_dir: Path, mv: MVSRWrapper, mm: MMSWrapper, wdir: Path, max_t: int, limit: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(man_path, dtype=str)
    if dataset == "vb2_dev":
        assert_zero_split_b(df["speaker_id"].unique())
    if limit > 0:
        df = df.head(limit)

    t0 = time.time()
    done = skip = fail = 0
    for idx, r in enumerate(df.itertuples(), 1):
        u = r.uid
        aud_p = out_dir / f"{u}__aud.npz"
        cond_paths = {c: out_dir / f"{u}__{c}.npz" for c in conds}
        if aud_p.exists() and all(p.exists() for p in cond_paths.values()):
            skip += 1
            continue
        try:
            mp4_0, wav_0 = resolve_clip_paths(wdir, dataset, u, "v_null")
            wav = read_wav_float32(wav_0)
            T_aud = max(1, len(wav) // HOP)

            # Determine common cap across clean frame count and audio
            fr0 = read_frames_224(mp4_0, max_t)
            T = min(len(fr0), T_aud, max_t)

            if not aud_p.exists():
                aud_kw = {}
                for sh in SHIFTS:
                    w_sh = shift_audio_f32(wav[: T * HOP], sh)
                    aud_kw[f"mms_{sh}"] = mm(w_sh, T)
                atomic_save_npz(aud_p, **aud_kw)

            for c in conds:
                cp = cond_paths[c]
                if cp.exists():
                    continue
                fr = fr0[:T] if c == "v_null" else read_frames_224(resolve_clip_paths(wdir, dataset, u, c)[0], T)
                if len(fr) < T:
                    fr = np.concatenate([fr, np.repeat(fr[-1:], T - len(fr), axis=0)], axis=0)
                vtp_np, mem_np = mv(fr[:T])
                atomic_save_npz(cp, vtp=vtp_np, mvsr=mem_np)
            done += 1
        except Exception as ex:
            fail += 1
            print(f"FAIL {dataset} {u}: {type(ex).__name__}: {ex}", flush=True)
        if idx % 50 == 0 or idx == len(df):
            print(f"[{dataset}] {idx}/{len(df)} done={done} skip={skip} fail={fail} ({time.time()-t0:.1f}s)", flush=True)


def run_mt_mode(man_path: Path, out_dir: Path, mv: MVSRWrapper, mm: MMSWrapper, max_t: int, limit: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(man_path, dtype=str)
    if limit > 0:
        df = df.head(limit)

    t0 = time.time()
    done = skip = fail = 0
    for idx, r in enumerate(df.itertuples(), 1):
        u = r.uid
        p = out_dir / f"{u}.npz"
        if p.exists():
            skip += 1
            continue
        try:
            fr = read_frames_224(Path(r.video_path), max_t)
            wav = read_wav_float32(Path(r.wav_path))
            T = min(len(fr), len(wav) // HOP, max_t)
            if T < 60:
                skip += 1
                continue
            fr = fr[:T]
            rng = np.random.default_rng(int(hashlib.md5(u.encode()).hexdigest()[:8], 16))
            fr_aug = low_evidence_pixel_aug(fr, rng)
            vtp_c, mvsr_c = mv(fr)
            vtp_a, mvsr_a = mv(fr_aug)
            mms_0 = mm(wav[: T * HOP], T)
            atomic_save_npz(p, vtp_clean=vtp_c, mvsr_clean=mvsr_c, vtp_aug=vtp_a, mvsr_aug=mvsr_a, mms=mms_0)
            done += 1
        except Exception as ex:
            fail += 1
            print(f"FAIL train_mt {u}: {type(ex).__name__}: {ex}", flush=True)
        if idx % 200 == 0 or idx == len(df):
            print(f"[train_mt] {idx}/{len(df)} done={done} skip={skip} fail={fail} ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--mode", required=True, choices=["eval_talkvid", "eval_vb2_dev", "train_mt"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    W = Path(args.work)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"articsync_extract mode={args.mode} dev={dev} limit={args.limit}", flush=True)

    mv = MVSRWrapper(W / "software/modern", dev)
    mm = MMSWrapper(dev, layer=15)

    base_out = W / "factorsync/articsync_feats"
    if args.mode == "eval_talkvid":
        run_eval_mode("talkvid", W / "factorsync/manifests/eval_talkvid.csv", TALKVID_CONDS, base_out / "talkvid", mv, mm, W, 250, args.limit)
    elif args.mode == "eval_vb2_dev":
        run_eval_mode("vb2_dev", W / "factorsync/manifests/eval_vb2_dev.csv", VB2_CONDS, base_out / "vb2_dev", mv, mm, W, 250, args.limit)
    else:
        run_mt_mode(W / "factorsync/manifests/train_mt.csv", base_out / "mt", mv, mm, 150, args.limit)
    print(f"DONE_EXTRACT_{args.mode.upper()}", flush=True)


if __name__ == "__main__":
    main()
