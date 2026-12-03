"""Extract MultiVSR, VTP, and MMS representations for ArticSync manifests."""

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

from articsync.data import assert_no_split_b2, assert_split_a_only, build_all_manifests
from articsync.features import (
    HOP,
    SHIFTS,
    MediaPipeBoxer,
    MMSWrapper,
    MVSRWrapper,
    apply_eval_dose,
    atomic_save_npz,
    low_evidence_pixel_aug,
    read_video_frames_224,
    read_wav_float32,
    shift_audio_f32,
)


def extract_train_a(df: pd.DataFrame, out_dir: Path, mv: MVSRWrapper, mm: MMSWrapper, wdir: Path, max_t: int, shard: tuple[int, int]):
    sub = df[df["cache_dir"] == "vb2_train_a"].reset_index(drop=True)
    assert_split_a_only(sub["speaker_id"].unique(), "extract_train_a")
    si, sk = shard
    sub = sub.iloc[si::sk].reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = skip = fail = 0
    for idx, r in enumerate(sub.itertuples(), 1):
        out_p = out_dir / f"{r.uid}.npz"
        if out_p.exists():
            skip += 1
            continue
        try:
            mp4 = Path(r.mp4_path)
            wav = read_wav_float32(mp4, wdir)
            fr = read_video_frames_224(mp4, max_t=max_t, face_crop_if_wide=False)
            T = min(len(fr), len(wav) // HOP, max_t)
            if T < 60:
                continue
            fr = fr[:T]
            rng = np.random.default_rng(int(hashlib.sha256(r.uid.encode()).hexdigest()[:8], 16))
            fr_aug = low_evidence_pixel_aug(fr, rng)
            v_c, m_c = mv(fr)
            v_a, m_a = mv(fr_aug)
            mms_c = mm(wav, T)
            atomic_save_npz(out_p, mvsr_clean=m_c, vtp_clean=v_c, mvsr_aug=m_a, vtp_aug=v_a, mms=mms_c)
            done += 1
            if done % 100 == 0:
                print(f"[train_a {si}/{sk}] {idx}/{len(sub)} done={done} skip={skip} fail={fail} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            fail += 1
            if fail <= 10:
                print(f"[train_a WARN] {r.uid}: {type(e).__name__}: {str(e)[:140]}", flush=True)
    print(f"[train_a {si}/{sk}] FINISHED done={done} skip={skip} fail={fail} sec={time.time()-t0:.1f}", flush=True)


def extract_eval_set(
    name: str,
    df: pd.DataFrame,
    conds: tuple[str, ...],
    out_dir: Path,
    mv: MVSRWrapper,
    mm: MMSWrapper,
    wdir: Path,
    mp_det,
    max_t: int,
    shard: tuple[int, int],
    face_crop_wide: bool = False,
    min_t: int = 50,
):
    if "vb2" in name or "bil" in name:
        assert_no_split_b2(df["speaker_id"].unique(), name)
    si, sk = shard
    sub = df.iloc[si::sk].reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = skip = fail = 0
    for idx, r in enumerate(sub.itertuples(), 1):
        aud_p = out_dir / f"{r.uid}__aud.npz"
        c_paths = {c: out_dir / f"{r.uid}__{c}.npz" for c in conds}
        if aud_p.exists() and all(p.exists() for p in c_paths.values()):
            skip += 1
            continue
        try:
            mp4 = Path(r.mp4_path)
            wav = read_wav_float32(mp4, wdir)
            fr0 = read_video_frames_224(mp4, max_t=max_t, face_crop_if_wide=face_crop_wide, mp_detector=mp_det)
            T = min(len(fr0), len(wav) // HOP, max_t)
            if T < min_t:
                continue
            fr0 = fr0[:T]
            if not aud_p.exists():
                aud_dict = {f"mms_{sh}": mm(shift_audio_f32(wav, sh), T) for sh in SHIFTS}
                atomic_save_npz(aud_p, **aud_dict)
            for c in conds:
                cp = c_paths[c]
                if cp.exists():
                    continue
                frc = apply_eval_dose(fr0, c, wdir)
                vtp_c, mvsr_c = mv(frc[:T])
                atomic_save_npz(cp, mvsr=mvsr_c, vtp=vtp_c)
            done += 1
            if done % 100 == 0:
                print(f"[{name} {si}/{sk}] {idx}/{len(sub)} done={done} skip={skip} fail={fail} ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            fail += 1
            if fail <= 15:
                print(f"[{name} WARN] {r.uid}: {type(e).__name__}: {str(e)[:140]}", flush=True)
    print(f"[{name} {si}/{sk}] FINISHED done={done} skip={skip} fail={fail} sec={time.time()-t0:.1f}", flush=True)


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--manifests", default="")
    ap.add_argument("--mode", required=True, choices=["build_manifests", "lrs3_test", "lrs3_sf", "train_a", "vb2_b1", "bilingual_b1", "bilingual_a", "zeroshot_6lang", "latentsync_b1"])
    ap.add_argument("--conds", default="v_null,v_fps8,v_crf34,v_occ75")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max_t", type=int, default=150)
    args = ap.parse_args()

    wdir = Path(args.work)
    man_dir = Path(args.manifests) if args.manifests else (wdir / "articsync_v3/manifests")
    feat_root = wdir / "articsync_v3/feats"

    if args.mode == "build_manifests":
        paths = build_all_manifests(wdir, man_dir)
        for k, p in paths.items():
            d = pd.read_csv(p, dtype=str)
            print(f"Manifest {k:20s}: rows={len(d)} spks={d['speaker_id'].nunique()} langs={d['lang'].value_counts().to_dict()}")
        return

    if not (man_dir / "train_split_a.csv").exists():
        build_all_manifests(wdir, man_dir)

    si, sk = (int(x) for x in args.shard.split("/"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mv = MVSRWrapper(wdir / "software", dev)
    mm = MMSWrapper(dev)

    if args.mode == "train_a":
        df = pd.read_csv(man_dir / "train_split_a.csv", dtype=str)
        extract_train_a(df, feat_root / "vb2_train_a", mv, mm, wdir, args.max_t, (si, sk))
    elif args.mode == "vb2_b1":
        df = pd.read_csv(man_dir / "test_vb2_split_b1.csv", dtype=str)
        conds = tuple(c.strip() for c in args.conds.split(",") if c.strip())
        extract_eval_set("vb2_b1", df, conds, feat_root / "vb2_b1", mv, mm, wdir, None, args.max_t, (si, sk), face_crop_wide=False)
    elif args.mode == "bilingual_b1":
        df = pd.read_csv(man_dir / "test_bilingual_b1.csv", dtype=str)
        conds = tuple(c.strip() for c in args.conds.split(",") if c.strip())
        extract_eval_set("bilingual_b1", df, conds, feat_root / "bilingual_b1", mv, mm, wdir, None, args.max_t, (si, sk), face_crop_wide=False)
    elif args.mode == "bilingual_a":
        df = pd.read_csv(man_dir / "test_bilingual_a.csv", dtype=str)
        conds = tuple(c.strip() for c in args.conds.split(",") if c.strip())
        extract_eval_set("bilingual_a", df, conds, feat_root / "bilingual_a", mv, mm, wdir, None, args.max_t, (si, sk), face_crop_wide=False)
    elif args.mode == "zeroshot_6lang":
        df = pd.read_csv(man_dir / "test_zeroshot_6lang.csv", dtype=str)
        conds = tuple(c.strip() for c in args.conds.split(",") if c.strip())
        mp_det = MediaPipeBoxer(wdir / "software")
        extract_eval_set("zeroshot_6lang", df, conds, feat_root / "zeroshot_6lang", mv, mm, wdir, mp_det, args.max_t, (si, sk), face_crop_wide=True)
    elif args.mode == "lrs3_test":
        # LRS3 test (official 224x224 face crops, 25 fps), matched by scripts/lrs3_match.py. Clips are short, so the
        # minimum is 25 frames (enough for the +-15 frame VocaLiST protocol at 5 frames of context), and no cap.
        man = man_dir / "test_lrs3.csv"
        if not man.exists():
            m = pd.read_csv(wdir / "lrs3/test_match.csv", dtype={"file": str})
            m = m[m["corr"].astype(float) >= 0.8].drop_duplicates("file")
            stem = m["file"].str.replace(r"\.mp4$", "", regex=True)
            pd.DataFrame(dict(uid="lrs3_" + stem, mp4_path=[str(wdir / "lrs3/test" / f) for f in m["file"]],
                              speaker_id="lrs3_" + stem.str.replace(r"_[0-9]{5}$", "", regex=True), lang="en",
                              label=m["label"])).to_csv(man, index=False)
        df = pd.read_csv(man, dtype=str)
        extract_eval_set("lrs3_test", df, ("v_null",), feat_root / "lrs3_test", mv, mm, wdir, None, 10000, (si, sk),
                         face_crop_wide=False, min_t=25)
    elif args.mode == "lrs3_sf":
        # Synchformer's own LRS3 test list (pretrain 10% video hold-out) with its fixed offsets; full-face LRS3 mp4s
        # from the mirror (hpcq/login/lrs3_fetch.sh STEP=sffetch). Manifest from scripts/lrs3_sf_protocol.py
        # (--mode manifest). Synchformer reads at most 11 s of each clip, so do we (275 frames).
        df = pd.read_csv(man_dir / "test_lrs3sf.csv", dtype=str)
        extract_eval_set("lrs3_sf", df, ("v_null",), feat_root / "lrs3_sf", mv, mm, wdir, None, 275, (si, sk),
                         face_crop_wide=False, min_t=125)
    elif args.mode == "latentsync_b1":
        df = pd.read_csv(man_dir / "test_latentsync_b1.csv", dtype=str)
        extract_eval_set("latentsync_b1", df, ("v_null",), feat_root / "latentsync_b1", mv, mm, wdir, None, args.max_t, (si, sk), face_crop_wide=False)


if __name__ == "__main__":
    main()
