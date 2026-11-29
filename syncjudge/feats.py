"""Cache frozen AV-HuBERT hidden states for LagJudge (research/syncjudge/README.md).

Two encoders, read with unimodal passes exactly as hpc_next/judges_extra.AVHubertJudge does:
  en = base_lrs3_iter5 (English LRS3, meta mouth ROI), ja = japanese-avhubert-base (ReazonSpeech ROI).
Layers kept: hidden_states 3, 6, 9 and last_hidden_state (index 3 of the stored axis is what the
stock AV-HuBERT judge reads). float16, NOT unit-normalised (the head normalises).

eval mode (FactorSync dev manifests, same dose versions as factorsync/eval_harness.py):
  OUT/<uid>/v_<enc>_<cond>.npy [4, T, 768]  video per dose
  OUT/<uid>/a_<enc>_<sh>.npy   [4, T, 768]  own audio shifted by sh in (0, -5, -3, 3, 5) frames (raw-wave shift)
  OUT/<uid>/meta.json          T per cond, lip speed, face rate
train mode (factorsync/manifests/train_mt.csv rows):
  OUT/<uid>/v_<enc>_clean.npy, v_<enc>_aug.npy (timing-preserving low-evidence version), a_<enc>_0.npy
Landmarks: WORK/factorsync/lm_cache/<dataset>/<uid>.npy (shared with eval_harness; computed if missing).
Clips are capped at MAX_T frames (eval 300, train 150). Sharding: --shard i/n.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hpc_next"))
from factorsync.common import assert_no_split_b, read_frames_224, read_wav_16k, seed_of, shift_audio, work_dir  # noqa: E402
from factorsync.eval_harness import HARD_SHIFTS, resolve_clip_paths  # noqa: E402

ENCODERS = {"en": ("base_lrs3_iter5", "meta"), "ja": ("japanese-avhubert-base", "reazon")}
LAYERS = (3, 6, 9)  # plus last_hidden_state
MOUTH_TOP, MOUTH_BOT, MOUTH_L, MOUTH_R = 13, 14, 78, 308  # MediaPipe inner lips and corners


def lip_speed(lm):
    """Mean |d aperture / dt| normalised by mouth width, frames with a face only (articulation proxy)."""
    ap, wd = [], []
    for l in lm:
        if l is None:
            ap.append(np.nan); wd.append(np.nan); continue
        ap.append(np.linalg.norm(l[MOUTH_TOP] - l[MOUTH_BOT])); wd.append(np.linalg.norm(l[MOUTH_L] - l[MOUTH_R]))
    ap, wd = np.array(ap), np.array(wd)
    a = ap / np.nanmedian(wd) if np.isfinite(wd).any() else ap
    d = np.abs(np.diff(a))
    return float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")


def low_evidence_aug(frames, rng):
    """Timing-preserving augmentation that removes visible articulation (same family as factorsync.train):
    blend toward the clip's temporal mean (alpha 0.3 to 0.7), then 8 to 12.5 fps hold (p 0.5),
    then a resolution drop (p 0.5). Landmarks stay those of the clean clip."""
    import cv2
    fr = frames.astype(np.float32)
    mu = fr.mean(axis=0, keepdims=True)
    fr = mu + float(rng.uniform(0.3, 0.7)) * (fr - mu)
    if rng.random() < 0.5:
        st = int(rng.choice([2, 3]))
        idx = (np.arange(len(fr)) // st) * st
        fr = fr[idx]
    out = np.clip(fr, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        sz = int(rng.integers(56, 112))
        out = np.stack([cv2.resize(cv2.resize(f, (sz, sz), interpolation=cv2.INTER_AREA), (224, 224)) for f in out])
    return out


class Encoders:
    def __init__(self, jw, dev):
        import judges_extra as J
        self.J, self.dev, self.m = J, dev, {}
        for k, (hf, roi) in ENCODERS.items():
            self.m[k] = (J.load_avhubert(Path(jw) / "hf" / hf).to(dev).eval(), roi)

    @torch.no_grad()
    def _run(self, model, **kw):
        out = model(**kw, output_hidden_states=True)
        hs = [out.hidden_states[i][0] for i in LAYERS] + [out.last_hidden_state[0]]
        return torch.stack(hs).half().cpu().numpy()  # [4, T, 768]

    def video(self, enc, frames, lm):
        model, roi = self.m[enc]
        rois, rate = self.J.mouth_rois(frames, lm, roi)
        x = (torch.from_numpy(rois).float() / 255. - self.J.MEAN_GRAY) / self.J.STD_GRAY
        return self._run(model, pixel_values=x[None, :, None].to(self.dev)), rate

    def audio(self, enc, wav, T):
        model, _ = self.m[enc]
        a = self.J.avh_audio_feats(wav)
        a = a[:T] if len(a) >= T else torch.cat([a, torch.zeros(T - len(a), a.shape[1])])
        return self._run(model, input_values=a[None].to(self.dev))


def get_landmarks(lm_file, frames_fn):
    import common as hcommon
    if lm_file.exists():
        L = np.load(lm_file)
        return [None if np.isnan(x).all() else x for x in L], len(L)
    frames = frames_fn()
    lm = hcommon.mp_landmarks(frames)
    lm_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(lm_file, np.stack([np.full((468, 2), np.nan) if x is None else np.asarray(x, float) for x in lm]))
    return lm, len(lm)


def save(d, name, arr):
    tmp = d / f".{name}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, d / f"{name}.npy")


def run_eval(a, df, E, wdir):
    conds = [c for c in a.conds.split(",") if c]
    lm_dir = wdir / "factorsync" / "lm_cache" / a.dataset
    for i, r in enumerate(df.itertuples()):
        d = Path(a.out_dir) / r.uid
        if (d / "meta.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        mp4c, wavc = resolve_clip_paths(wdir, a.dataset, r.uid, "v_null")
        try:
            fr0 = read_frames_224(str(mp4c))[: a.max_t]
            lm0, nlm = get_landmarks(lm_dir / f"{r.uid}.npy", lambda: read_frames_224(str(mp4c)))
            lm0 = lm0[: a.max_t]
            meta = {"uid": r.uid, "lip_speed": lip_speed(lm0), "T": {}, "rate": {}}
            wav = read_wav_16k(str(wavc))
            for cond in conds:
                mp4, _ = resolve_clip_paths(wdir, a.dataset, r.uid, cond)
                if not mp4.exists():
                    continue
                fr = fr0 if cond == "v_null" else read_frames_224(str(mp4))[: a.max_t]
                lm = lm0 if len(fr) == len(lm0) else __import__("common").mp_landmarks(fr)
                for enc in ENCODERS:
                    h, rate = E.video(enc, fr, lm)
                    save(d, f"v_{enc}_{cond}", h)
                meta["T"][cond] = int(len(fr)); meta["rate"][cond] = float(rate)
            T = meta["T"].get("v_null", len(fr0))
            for sh in (0,) + tuple(HARD_SHIFTS):
                w = wav if sh == 0 else shift_audio(wav, sh)
                for enc in ENCODERS:
                    save(d, f"a_{enc}_{sh}", E.audio(enc, w, T))
            (d / "meta.json").write_text(json.dumps(meta))
        except Exception as e:  # noqa: BLE001
            print(f"fail {r.uid}: {type(e).__name__} {str(e)[:160]}", flush=True)
            continue
        if i % 20 == 0:
            print(f"[{a.dataset}] {i}/{len(df)} {r.uid} {time.time() - t0:.1f}s", flush=True)


def run_train(a, df, E, wdir):
    lm_dir = wdir / "factorsync" / "lm_cache" / "mt_train"
    for i, r in enumerate(df.itertuples()):
        d = Path(a.out_dir) / r.uid
        if (d / "meta.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            fr = read_frames_224(r.video_path)[: a.max_t]
            lm, _ = get_landmarks(lm_dir / f"{r.uid}.npy", lambda: read_frames_224(r.video_path))
            lm = lm[: len(fr)]
            if sum(x is not None for x in lm) < 0.6 * len(lm):
                raise RuntimeError("face rate < 0.6")
            wav = read_wav_16k(r.wav_path if isinstance(r.wav_path, str) and r.wav_path else r.video_path)
            rng = np.random.default_rng(seed_of("lagj_aug", r.uid))
            fa = low_evidence_aug(fr, rng)
            for enc in ENCODERS:
                save(d, f"v_{enc}_clean", E.video(enc, fr, lm)[0])
                save(d, f"v_{enc}_aug", E.video(enc, fa, lm)[0])
                save(d, f"a_{enc}_0", E.audio(enc, wav, len(fr)))
            (d / "meta.json").write_text(json.dumps({"uid": r.uid, "T": len(fr), "lang": r.lang, "speaker_id": r.speaker_id,
                                                     "split": r.split, "lip_speed": lip_speed(lm)}))
        except Exception as e:  # noqa: BLE001
            print(f"fail {r.uid}: {type(e).__name__} {str(e)[:160]}", flush=True)
            continue
        if i % 50 == 0:
            print(f"[train] {i}/{len(df)} {r.uid} {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["eval", "train"])
    ap.add_argument("--dataset", default="talkvid")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--conds", default="v_null,v_fps8,v_crf34,v_crf40,v_occ75,v_occfh50")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_t", type=int, default=0)
    a = ap.parse_args()
    a.max_t = a.max_t or (300 if a.mode == "eval" else 150)
    wdir = work_dir()
    df = pd.read_csv(a.manifest, dtype=str).fillna("")
    if a.mode == "eval":
        assert_no_split_b(df["speaker_id"].tolist(), a.dataset)
    if a.limit:
        df = df.groupby("lang", sort=False).head(a.limit).reset_index(drop=True)
    k, n = (int(x) for x in a.shard.split("/"))
    df = df.iloc[k::n].reset_index(drop=True)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = Encoders(os.environ.get("JW", str(wdir / "software" / "judges")), dev)
    print(f"mode {a.mode} dataset {a.dataset} shard {a.shard}: {len(df)} clips, max_t {a.max_t}", flush=True)
    (run_eval if a.mode == "eval" else run_train)(a, df, E, wdir)
    print("DONE_FEATS", flush=True)


if __name__ == "__main__":
    main()
