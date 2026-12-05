"""Per-frame features from Synchformer's own pretrained encoders (second wave of PREREG_ENCODER_DESIGN.md).

Synchformer's stage-1 feature extractors (MotionFormer on RGB, AST on log-mel audio), taken from a released
checkpoint and frozen, read the same clips, conditions and shifts as the MultiVSR/VTP/MMS cache. Inputs follow
Synchformer's test transforms (224 px RGB normalised to [-1, 1]; 128-bin log-mel, AST normalisation) and its
segmentation: 16-frame segments with a stride of 8. Unlike the released judge, every segment of the clip is used
instead of one 4.8 s crop. The extractors' outputs (before Synchformer's vproj/aproj) are mapped back to 25 fps:
video token j of segment s covers frames 8s+2j and 8s+2j+1, audio token j of n covers frames 8s+16j/n to
8s+16(j+1)/n; overlapping segments are averaged. The frame count T is taken from the cached MMS features.

Output, in the same layout and keys as the native cache so the loaders can read it:
articsync_v3/feats_sf/<tag>/<set>/<uid>.npz (training: vtp_clean, vtp_aug, mms) and <uid>__aud.npz (mms_<shift>),
<uid>__<cond>.npz (vtp). "vtp" here holds Synchformer video features and "mms" Synchformer audio features (768-d).
"""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_no_split_b2, assert_split_a_only
from articsync.features import (FPS, HOP, SHIFTS, SR, MediaPipeBoxer, apply_eval_dose, atomic_save_npz,
                                low_evidence_pixel_aug, read_video_frames_224, read_wav_float32, shift_audio_f32)

EXPS = {"sf_as": "24-01-04T16-39-21", "sf_lrs3": "23-12-23T18-33-57"}
SEG, STRIDE = 16, 8


class SynchformerEncoders:
    def __init__(self, wdir: Path, tag: str, dev: str):
        from omegaconf import OmegaConf

        sy, ls = wdir / "software/Synchformer", wdir / "software/LatentSync"
        for p in (str(sy), str(ls), f"{sy}/model/modules/feat_extractors/visual"):
            if p not in sys.path:
                sys.path.insert(0, p)
        old = os.getcwd()
        os.chdir(ls)  # same import setup as scripts/eval_baselines.py
        from utils.utils import instantiate_from_config

        exp = EXPS[tag]
        cfg = OmegaConf.load(f"{sy}/logs/sync_models/{exp}/cfg-{exp}.yaml")
        for k in ("afeat_extractor", "vfeat_extractor"):
            cfg.model.params[k].params.ckpt_path = None
        cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(".modules.feature_selector.", ".sync_model.")
        m = instantiate_from_config(cfg.model)
        m.load_state_dict(torch.load(f"{sy}/logs/sync_models/{exp}/{exp}.pt", map_location="cpu", weights_only=False)["model"])
        os.chdir(old)
        self.m = m.to(dev).eval()
        self.dev = dev
        self.half = bool(cfg.training.use_half_precision) and dev == "cuda"
        keep = []
        for c in cfg.transform_sequence_test:
            t = str(c.target)
            if t.endswith(("EqualifyFromRight", "TemporalCropAndOffset")):
                continue
            if t.endswith("GenerateMultipleSegments"):
                c.params.n_segments = None  # every segment of the clip
            keep.append(c)
        import torchvision

        self.tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in keep])
        self.tf_aud = torchvision.transforms.Compose([instantiate_from_config(c) for c in keep if "RGB" not in str(c.target)])
        assert int(cfg.data.segment_size_vframes) == SEG and float(cfg.data.step_size_seg) == 0.5

    def _item(self, frames_bgr: np.ndarray, wav: np.ndarray, audio_only: bool = False) -> dict:
        v = torch.from_numpy(frames_bgr[..., ::-1].copy()).permute(0, 3, 1, 2)
        return (self.tf_aud if audio_only else self.tf)(dict(video=v, audio=torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
                            meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                            path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0}))

    @staticmethod
    def to_frames(tok: torch.Tensor, T: int) -> np.ndarray:
        """tok [S, n, D] -> [T, D] at 25 fps, averaging overlapping segments; frames past the last segment repeat it."""
        S, n, D = tok.shape
        acc, cnt = torch.zeros(T, D), torch.zeros(T, 1)
        for s in range(S):
            for j in range(n):
                a, b = STRIDE * s + (SEG * j) // n, STRIDE * s + (SEG * (j + 1)) // n
                a, b = min(a, T), min(max(b, a + 1), T)
                acc[a:b] += tok[s, j]
                cnt[a:b] += 1
        last = int((cnt[:, 0] > 0).nonzero().max())
        out = acc / cnt.clamp(min=1)
        out[last + 1 :] = out[last]
        return out.numpy().astype(np.float16)

    @torch.no_grad()
    def video(self, frames_bgr: np.ndarray, T: int) -> np.ndarray:
        wav = np.zeros(len(frames_bgr) * HOP, np.float32)
        b = self._item(frames_bgr[:T], wav[: T * HOP])
        with torch.autocast("cuda", enabled=self.half):
            vf = self.m.extract_vfeats(b["video"][None].to(self.dev).float(), False)[0]
        return self.to_frames(vf.float().cpu(), T)

    @torch.no_grad()
    def audio(self, wav: np.ndarray, T: int) -> np.ndarray:
        w = np.zeros(T * HOP, np.float32)
        n = min(len(wav), T * HOP)
        w[:n] = wav[:n]
        b = self._item(np.zeros((T, 2, 2, 3), np.uint8), w, audio_only=True)
        with torch.autocast("cuda", enabled=self.half):
            af = self.m.extract_afeats(b["audio"][None].to(self.dev), False)[0]
        return self.to_frames(af.float().cpu(), T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--tag", default="sf_lrs3", choices=sorted(EXPS))
    ap.add_argument("--sets", default="vb2_train_a,mt,talkvid,vb2_dev,vb2_b1,zeroshot_6lang,bilingual_b1,bilingual_a")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    W = Path(args.work)
    a3 = W / "articsync_v3"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SynchformerEncoders(W, args.tag, dev)
    si, sk = (int(x) for x in args.shard.split("/"))
    out_root = a3 / "feats_sf" / args.tag
    sets = {
        "vb2_train_a": (a3 / "manifests/train_split_a.csv", a3 / "feats/vb2_train_a", "train", None),
        "mt": (a3 / "manifests/train_split_a.csv", W / "factorsync/articsync_feats/mt", "train", None),
        "talkvid": (W / "factorsync/manifests/eval_talkvid.csv", W / "factorsync/articsync_feats/talkvid", "dev",
                    ("v_null", "v_fps8", "v_crf34", "v_crf40", "v_occ75")),
        "vb2_dev": (W / "factorsync/manifests/eval_vb2_dev.csv", W / "factorsync/articsync_feats/vb2_dev", "dev",
                    ("v_null", "v_fps8", "v_crf34", "v_occ75")),
        "vb2_b1": (a3 / "manifests/test_vb2_split_b1.csv", a3 / "feats/vb2_b1", "test", ("v_null", "v_fps8", "v_crf34", "v_occ75")),
        "zeroshot_6lang": (a3 / "manifests/test_zeroshot_6lang.csv", a3 / "feats/zeroshot_6lang", "test", ("v_null", "v_fps8", "v_occ75")),
        "bilingual_b1": (a3 / "manifests/test_bilingual_b1.csv", a3 / "feats/bilingual_b1", "test", ("v_null", "v_occ75")),
        "bilingual_a": (a3 / "manifests/test_bilingual_a.csv", a3 / "feats/bilingual_a", "test", ("v_null", "v_occ75")),
    }
    mp_det = None
    # MultiTalk face tracks: the train manifest's mp4_path (mt_train/clips/<uid>.mp4) does not exist; every mt clip
    # failed here before (3 Dec). Real paths come from factorsync/manifests/train_mt.csv.
    mt_paths = {}
    if (W / "factorsync/manifests/train_mt.csv").exists():
        for r in pd.read_csv(W / "factorsync/manifests/train_mt.csv", dtype=str).fillna("").itertuples():
            mt_paths[r.uid] = (Path(r.video_path), Path(r.wav_path) if r.wav_path else None)
    for name in args.sets.split(","):
        man, cache, kind, conds = sets[name]
        if not man.exists():  # e.g. bilingual_a before scripts/build_bilingual_a.py has run; rerun later to fill it
            print(f"[SKIP] {name}: no manifest {man}", flush=True)
            continue
        df = pd.read_csv(man, dtype=str)
        if kind == "train":
            assert_split_a_only(df["speaker_id"].unique(), name)
            df = df[df["cache_dir"] == name]
        elif "vb2" in name or "bil" in name:
            assert_no_split_b2(df["speaker_id"].unique(), name)
        df = df.iloc[si::sk].reset_index(drop=True)
        if args.limit:
            df = df.head(args.limit)
        if name == "zeroshot_6lang" and mp_det is None:
            mp_det = MediaPipeBoxer(W / "software")
        od = out_root / name
        t0, done, fail = time.time(), 0, 0
        for r in df.itertuples():
            try:
                if kind == "train":
                    op = od / f"{r.uid}.npz"
                    src = cache / f"{r.uid}.npz"
                    if op.exists() or not src.exists():
                        continue
                    T = len(np.load(src)["mms"])
                    mp4, wav_p = mt_paths.get(r.uid, (Path(r.mp4_path), None)) if name == "mt" else (Path(r.mp4_path), None)
                    fr = read_video_frames_224(mp4, max_t=T, face_crop_if_wide=False)[:T]
                    T = min(T, len(fr))
                    rng = np.random.default_rng(int(hashlib.sha256(r.uid.encode()).hexdigest()[:8], 16))
                    wav = read_wav_float32(wav_p or mp4, W)
                    atomic_save_npz(op, vtp_clean=enc.video(fr, T), vtp_aug=enc.video(low_evidence_pixel_aug(fr[:T], rng), T),
                                    mms=enc.audio(wav, T))
                else:
                    src = cache / f"{r.uid}__aud.npz"
                    ap_ = od / f"{r.uid}__aud.npz"
                    cps = {c: od / f"{r.uid}__{c}.npz" for c in conds}
                    if not src.exists() or (ap_.exists() and all(p.exists() for p in cps.values())):
                        continue
                    T = len(np.load(src)["mms_0"])
                    if kind == "dev":  # factorsync: pre-rendered condition videos, v_null.wav truncated then shifted
                        def paths(c):  # factorsync/articsync_extract.py resolve_clip_paths
                            if name == "talkvid":
                                d = W / ("bk_versions" if c in ("v_null", "v_crf40") else "bk_versions_dose") / r.uid
                            else:
                                d = W / "bk_versions_vb2dose" / r.uid
                            return d / f"{c}.mp4", d / f"{c}.wav"
                        wav = read_wav_float32(paths("v_null")[1], W)[: T * HOP]
                        if not ap_.exists():
                            atomic_save_npz(ap_, **{f"mms_{sh}": enc.audio(shift_audio_f32(wav, sh), T) for sh in SHIFTS})
                        for c, cp in cps.items():
                            if not cp.exists():
                                fr = read_video_frames_224(paths(c)[0], max_t=T, face_crop_if_wide=False)
                                atomic_save_npz(cp, vtp=enc.video(fr, min(T, len(fr))))
                    else:
                        wav = read_wav_float32(Path(r.mp4_path), W)
                        if not ap_.exists():
                            atomic_save_npz(ap_, **{f"mms_{sh}": enc.audio(shift_audio_f32(wav, sh), T) for sh in SHIFTS})
                        fr0 = read_video_frames_224(Path(r.mp4_path), max_t=T, face_crop_if_wide=(name == "zeroshot_6lang"),
                                                    mp_detector=mp_det)[:T]
                        for c, cp in cps.items():
                            if not cp.exists():
                                atomic_save_npz(cp, vtp=enc.video(apply_eval_dose(fr0, c, W), min(T, len(fr0))))
                done += 1
                if done % 200 == 0:
                    print(f"[{args.tag} {name} {si}/{sk}] done={done} fail={fail} ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:
                fail += 1
                if fail <= 10:
                    print(f"[{name} FAIL] {r.uid}: {type(e).__name__}: {str(e)[:160]}", flush=True)
        print(f"[{args.tag} {name} {si}/{sk}] FINISHED done={done} fail={fail} sec={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
