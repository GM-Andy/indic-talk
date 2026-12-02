"""Evaluate SOTA baselines (SyncNet-v2, DeltaCos, AV-HuBERT Base, Synchformer-AS/LRS3) on ArticSync manifests.

Logs conf, conf_local, conf_loc2, p_zero (Synchformer p(offset=0)), shift_aware, and pred_offset
with exact lag sign conventions for fair dual-1%-FAR (swaps and 5-frame shifts) comparison.
"""

import argparse
import csv
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

# Keep site-packages transformers==4.48.0 ahead of software/modern/pylib (transformers==5.20.2)
sys.path = [p for p in sys.path if "modern/pylib" not in p] + [p for p in sys.path if "modern/pylib" in p]

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_no_split_b2
from articsync.features import (
    FPS,
    SR,
    MediaPipeBoxer,
    apply_eval_dose,
    read_video_frames_224,
    read_wav_float32,
    shift_audio_f32,
)

COLS = [
    "uid", "lang", "speaker_id", "calib", "dataset", "cond", "pair", "audio_uid",
    "shift_frames", "judge", "conf", "conf_local", "conf_loc2", "p_zero", "shift_aware", "pred_offset",
]
SHIFTS = (-5, -3, 3, 5)


def _local_tmp_dir(prefix: str) -> Path:
    base = "/tmp" if os.path.isdir("/tmp") else None
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def atomic_copy_csv(src: Path, dst: Path):
    """Copy a completed local-temp CSV to dst via a same-directory temp file and atomic replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.csv")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _dist_curve_fields(curve: np.ndarray) -> tuple[float, float, float, float, float, int]:
    """Extract standard, zero-lag probability, and off-peak-penalized scores from a 31-lag distance curve."""
    med = float(np.median(curve))
    conf = float(med - curve.min())
    loc3 = float(med - curve[12:19].min())
    loc2 = float(med - curve[13:18].min())
    logits = -10.0 * curve
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    p_zero = float(probs[15])
    # Off-peak-penalized local score: best |d|>=4 distance minus best |d|<=2 distance (higher = more in-sync)
    best_far = float(min(curve[:12].min(), curve[19:].min()))
    best_near = float(curve[13:18].min())
    shift_aware = float(best_far - best_near)
    # Match positive shift_audio sign: index - 15 (Wait: lag matrix uses a[t+d]; verify sign!)
    # SyncNet lag_matrix compares v[t] with a[t+d], so delay k => d=+k => idx-15
    pred = int(curve.argmin() - 15)
    return conf, loc3, loc2, p_zero, shift_aware, pred


def eval_syncnet_both(
    df: pd.DataFrame, dataset: str, conds: tuple[str, ...], wdir: Path, out_dir: Path,
    dev: str, wide_crop: bool, shard: tuple[int, int], use_shifts: bool,
):
    sys.path.insert(0, str(ROOT))
    from factorsync.common import (
        compute_mfcc,
        load_syncnet_v2,
        syncnet_aud_feats,
        syncnet_lag_matrix_delta_cos,
        syncnet_lag_matrix_l2,
        syncnet_lip_feats,
    )

    si, sk = shard
    p_sn = out_dir / f"stock_syncnet_{dataset}_s{si}of{sk}.csv"
    p_dc = out_dir / f"delta_cos_{dataset}_s{si}of{sk}.csv"
    if shard == (0, 1) and p_sn.exists() and p_dc.exists() and p_sn.stat().st_size > 10_000 and p_dc.stat().st_size > 10_000:
        print(f"[SKIP existing] {p_sn.name} & {p_dc.name}", flush=True)
        return

    sub_df = df.iloc[si::sk].reset_index(drop=True)
    backbone = load_syncnet_v2(device=dev)
    mp_det = MediaPipeBoxer(wdir / "software") if wide_crop else None

    td = _local_tmp_dir(prefix="as_sn_")
    tmp_sn, tmp_dc = td / p_sn.name, td / p_dc.name
    try:
        with open(tmp_sn, "w", newline="") as f_sn, open(tmp_dc, "w", newline="") as f_dc:
            w_sn = csv.writer(f_sn); w_dc = csv.writer(f_dc)
            w_sn.writerow(COLS); w_dc.writerow(COLS)

            a_all, a_sh = {}, {}
            err_a = 0
            for r in df.itertuples():
                try:
                    wav = (read_wav_float32(Path(r.mp4_path), wdir) * 32767.0).astype(np.int16)
                    mf = compute_mfcc(wav)
                    nwin = (mf.shape[1] - 20) // 4 + 1
                    if nwin <= 31:
                        continue
                    a_all[r.uid] = syncnet_aud_feats(backbone, mf, nwin).cpu()
                except Exception as exc:
                    err_a += 1
                    if err_a <= 5:
                        print(f"[syncnet WARN aud] {r.uid}: {exc}", flush=True)
                    continue
            if use_shifts:
                for r in sub_df.itertuples():
                    if r.uid not in a_all:
                        continue
                    wav = (read_wav_float32(Path(r.mp4_path), wdir) * 32767.0).astype(np.int16)
                    a_sh[r.uid] = {}
                    for sh in SHIFTS:
                        mf_s = compute_mfcc(shift_audio_f32(wav, sh))
                        nw_s = (mf_s.shape[1] - 20) // 4 + 1
                        a_sh[r.uid][sh] = syncnet_aud_feats(backbone, mf_s, nw_s).cpu()

            err_v = 0
            for cond in conds:
                t0 = time.time()
                for r in sub_df.itertuples():
                    if r.uid not in a_all:
                        continue
                    try:
                        fr0 = read_video_frames_224(Path(r.mp4_path), max_t=150, face_crop_if_wide=wide_crop, mp_detector=mp_det)
                        frc = apply_eval_dose(fr0, cond, wdir)
                        vf = syncnet_lip_feats(backbone, frc).cpu()
                    except Exception as exc:
                        err_v += 1
                        if err_v <= 5:
                            print(f"[syncnet WARN vid] {r.uid} ({cond}): {exc}", flush=True)
                        continue
                    dons = [d for d in str(getattr(r, "donors", "")).split(";") if d in a_all][:20]
                    sh_pairs = [(f"shift_{sh}", r.uid, sh, a_sh[r.uid][sh]) for sh in SHIFTS] if use_shifts else []
                    pairs = [("pos", r.uid, 0, a_all[r.uid])] + sh_pairs + [("swap", d, 0, a_all[d]) for d in dons]
                    base = [r.uid, r.lang, r.speaker_id, str(getattr(r, "calib", "0")), dataset, cond]
                    for pnm, au, shf, ae in pairs:
                        dl2 = syncnet_lag_matrix_l2(vf, ae)
                        dcs = syncnet_lag_matrix_delta_cos(vf, ae)
                        for w_out, jnm, mat in [(w_sn, "stock_syncnet", dl2), (w_dc, "delta_cos", dcs)]:
                            curve = mat.mean(dim=0).numpy()
                            conf, loc3, loc2, p0, shaw, pred = _dist_curve_fields(curve)
                            w_out.writerow(base + [pnm, au, shf, jnm, f"{conf:.6g}", f"{loc3:.6g}", f"{loc2:.6g}", f"{p0:.6g}", f"{shaw:.6g}", str(pred)])
                f_sn.flush(); f_dc.flush()
                atomic_copy_csv(tmp_sn, p_sn)
                atomic_copy_csv(tmp_dc, p_dc)
                print(f"[syncnet+dcos {si}/{sk}] {dataset}/{cond} in {time.time()-t0:.1f}s", flush=True)
        atomic_copy_csv(tmp_sn, p_sn)
        atomic_copy_csv(tmp_dc, p_dc)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def eval_avhubert(
    df: pd.DataFrame, dataset: str, conds: tuple[str, ...], wdir: Path, out_dir: Path,
    dev: str, wide_crop: bool, shard: tuple[int, int], use_shifts: bool,
):
    sys.path.insert(0, str(ROOT / "hpc_next"))
    import common as hpc_common
    import judges_extra as J

    si, sk = shard
    out_p = out_dir / f"avh_base_en_{dataset}_s{si}of{sk}.csv"
    if shard == (0, 1) and out_p.exists() and out_p.stat().st_size > 10_000:
        print(f"[SKIP existing] {out_p.name}", flush=True)
        return

    sub_df = df.iloc[si::sk].reset_index(drop=True)
    jd = J.AVHubertJudge("avh_base_en", wdir / "software/judges/hf/base_lrs3_iter5", "meta", dev)
    mp_det = MediaPipeBoxer(wdir / "software") if wide_crop else None

    td = _local_tmp_dir(prefix="as_avh_")
    tmp_p = td / out_p.name
    try:
        with open(tmp_p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(COLS)
            a_all, a_sh = {}, {}
            err_a = 0
            with torch.no_grad():
                for r in df.itertuples():
                    try:
                        wav = (read_wav_float32(Path(r.mp4_path), wdir) * 32767.0).astype(np.int16)
                        a = J.avh_audio_feats(wav)
                        a_all[r.uid] = jd._encode(input_values=a[None].to(dev)).cpu()
                    except Exception as exc:
                        err_a += 1
                        if err_a <= 5:
                            print(f"[avh WARN aud] {r.uid}: {exc}", flush=True)
                        continue
                if use_shifts:
                    for r in sub_df.itertuples():
                        if r.uid not in a_all:
                            continue
                        wav = (read_wav_float32(Path(r.mp4_path), wdir) * 32767.0).astype(np.int16)
                        a_sh[r.uid] = {}
                        for sh in SHIFTS:
                            a = J.avh_audio_feats(shift_audio_f32(wav, sh))
                            a_sh[r.uid][sh] = jd._encode(input_values=a[None].to(dev)).cpu()

            for cond in conds:
                t0 = time.time()
                with torch.no_grad():
                    for r in sub_df.itertuples():
                        if r.uid not in a_all:
                            continue
                        try:
                            fr0 = read_video_frames_224(Path(r.mp4_path), max_t=150, face_crop_if_wide=wide_crop, mp_detector=mp_det)
                            frc = apply_eval_dose(fr0, cond, wdir)
                            lm = hpc_common.mp_landmarks(list(frc))
                            ve = jd.prep_video(frc, lm)
                            if ve is None:
                                continue
                            ve = ve.cpu()
                        except Exception as exc:
                            print(f"[avh WARN vid] {r.uid} ({cond}): {exc}", flush=True)
                            continue
                        dons = [d for d in str(getattr(r, "donors", "")).split(";") if d in a_all][:20]
                        sh_pairs = [(f"shift_{sh}", r.uid, sh, a_sh[r.uid][sh]) for sh in SHIFTS] if use_shifts else []
                        pairs = [("pos", r.uid, 0, a_all[r.uid])] + sh_pairs + [("swap", d, 0, a_all[d]) for d in dons]
                        base = [r.uid, r.lang, r.speaker_id, str(getattr(r, "calib", "0")), dataset, cond]
                        for pnm, au, shf, ae in pairs:
                            n = min(len(ve), len(ae))
                            if n - 30 < 8:
                                continue
                            t_idx = torch.arange(15, n - 15)
                            ds = np.array([float(1.0 - (ve[t_idx] * ae[t_idx + d]).sum(1).mean()) for d in range(-15, 16)], dtype=np.float32)
                            conf, loc3, loc2, p0, shaw, pred = _dist_curve_fields(ds)
                            w.writerow(base + [pnm, au, shf, "avh_base_en", f"{conf:.6g}", f"{loc3:.6g}", f"{loc2:.6g}", f"{p0:.6g}", f"{shaw:.6g}", str(pred)])
                f.flush()
                atomic_copy_csv(tmp_p, out_p)
                print(f"[avh_base_en {si}/{sk}] {dataset}/{cond} in {time.time()-t0:.1f}s", flush=True)
        atomic_copy_csv(tmp_p, out_p)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def eval_synchformer(
    df: pd.DataFrame, dataset: str, conds: tuple[str, ...], judge_kind: str, wdir: Path, out_dir: Path,
    dev: str, wide_crop: bool, shard: tuple[int, int], use_shifts: bool,
):
    si, sk = shard
    out_p = out_dir / f"{judge_kind}_{dataset}_s{si}of{sk}.csv"
    if shard == (0, 1) and out_p.exists() and out_p.stat().st_size > 10_000:
        print(f"[SKIP existing] {out_p.name}", flush=True)
        return

    import torchvision
    from omegaconf import OmegaConf

    sy = wdir / "software/Synchformer"
    ls = wdir / "software/LatentSync"
    for p in (str(sy), str(ls), f"{sy}/model/modules/feat_extractors/visual"):
        if p not in sys.path:
            sys.path.insert(0, p)
    old_cwd = os.getcwd()
    os.chdir(ls)
    from utils.utils import instantiate_from_config

    exp = "24-01-04T16-39-21" if judge_kind == "synchformer_as" else "23-12-23T18-33-57"
    cfg = OmegaConf.load(f"{sy}/logs/sync_models/{exp}/cfg-{exp}.yaml")
    for k in ("afeat_extractor", "vfeat_extractor"):
        cfg.model.params[k].params.ckpt_path = None
    cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(".modules.feature_selector.", ".sync_model.")
    m = instantiate_from_config(cfg.model).to(dev).eval()
    m.load_state_dict(torch.load(f"{sy}/logs/sync_models/{exp}/{exp}.pt", map_location="cpu", weights_only=False)["model"])
    os.chdir(old_cwd)

    tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
    tf_aud = torchvision.transforms.Compose([
        instantiate_from_config(c) for c in cfg.transform_sequence_test if "RGB" not in str(c.target)
    ])
    grid = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls))
    zero_cls = int(np.argmin(np.abs(grid)))
    half_amp = bool(cfg.training.use_half_precision) and (dev == "cuda")
    mp_det = MediaPipeBoxer(wdir / "software") if wide_crop else None

    def tile5(v, a):
        need_s = 5.0
        dur = min(len(a) / SR, v.shape[0] / float(FPS))
        if dur < need_s - 1e-6:
            nf, ns = int(dur * FPS), int(dur * SR)
            reps = int(np.ceil(need_s / max(dur, 1e-3)))
            v = v[:nf].repeat(reps, 1, 1, 1)[: int(round(need_s * FPS))]
            a = np.tile(a[:ns], reps)[: int(need_s * SR)]
        return v, a

    sub_df = df.iloc[si::sk].reset_index(drop=True)
    td = _local_tmp_dir(prefix="as_sf_")
    tmp_p = td / out_p.name
    try:
        with open(tmp_p, "w", newline="") as f:
            w = csv.writer(f); w.writerow(COLS)
            a_all, a_sh = {}, {}
            err_a = 0
            with torch.no_grad():
                for r in df.itertuples():
                    try:
                        wav = read_wav_float32(Path(r.mp4_path), wdir)
                        n_vf = max(125, len(wav) * FPS // SR)
                        v0 = torch.zeros((n_vf, 3, 2, 2), dtype=torch.uint8)
                        _, a_t = tile5(v0, wav)
                        b = torch.utils.data.default_collate([tf_aud(dict(
                            video=v0, audio=torch.from_numpy(a_t),
                            meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                            path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0},
                        ))])
                        with torch.autocast("cuda", enabled=half_amp):
                            a_all[r.uid] = m.aproj(m.extract_afeats(b["audio"].to(dev), False)).squeeze(0).cpu()
                    except Exception as exc:
                        err_a += 1
                        if err_a <= 5:
                            print(f"[synchformer WARN aud] {r.uid}: {exc}", flush=True)
                        continue
                if use_shifts:
                    for r in sub_df.itertuples():
                        if r.uid not in a_all:
                            continue
                        wav = read_wav_float32(Path(r.mp4_path), wdir)
                        a_sh[r.uid] = {}
                        for sh in SHIFTS:
                            n_vf = max(125, len(wav) * FPS // SR)
                            v0 = torch.zeros((n_vf, 3, 2, 2), dtype=torch.uint8)
                            _, a_t = tile5(v0, shift_audio_f32(wav, sh))
                            b = torch.utils.data.default_collate([tf_aud(dict(
                                video=v0, audio=torch.from_numpy(a_t),
                                meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0},
                            ))])
                            with torch.autocast("cuda", enabled=half_amp):
                                a_sh[r.uid][sh] = m.aproj(m.extract_afeats(b["audio"].to(dev), False)).squeeze(0).cpu()

            err_v = 0
            for cond in conds:
                t0 = time.time()
                with torch.no_grad():
                    for r in sub_df.itertuples():
                        if r.uid not in a_all:
                            continue
                        try:
                            fr0 = read_video_frames_224(Path(r.mp4_path), max_t=150, face_crop_if_wide=wide_crop, mp_detector=mp_det)
                            frc = apply_eval_dose(fr0, cond, wdir)
                            v_t = torch.from_numpy(frc[..., ::-1].copy()).permute(0, 3, 1, 2)
                            wav0 = read_wav_float32(Path(r.mp4_path), wdir)
                            v_t, a_t = tile5(v_t, wav0)
                            b0 = torch.utils.data.default_collate([tf(dict(
                                video=v_t, audio=torch.from_numpy(a_t),
                                meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0},
                            ))])
                            with torch.autocast("cuda", enabled=half_amp):
                                vf = m.vproj(m.extract_vfeats(b0["video"].to(dev).float(), False)).squeeze(0).cpu()
                        except Exception as exc:
                            err_v += 1
                            if err_v <= 5:
                                print(f"[{judge_kind} WARN vid] {r.uid} ({cond}): {exc}", flush=True)
                            continue
                        dons = [d for d in str(getattr(r, "donors", "")).split(";") if d in a_all][:20]
                        sh_pairs = [(f"shift_{sh}", r.uid, sh, a_sh[r.uid][sh]) for sh in SHIFTS] if use_shifts else []
                        pairs = [("pos", r.uid, 0, a_all[r.uid])] + sh_pairs + [("swap", d, 0, a_all[d]) for d in dons]
                        S, tv, D = vf.shape
                        vb = vf.unsqueeze(0).expand(len(pairs), S, tv, D).reshape(len(pairs), S * tv, D).to(dev)
                        ab = torch.stack([p[3] for p in pairs], dim=0).reshape(len(pairs), -1, D).to(dev)
                        with torch.autocast("cuda", enabled=half_amp):
                            lg = m.transformer(vb, ab)
                        if isinstance(lg, tuple):
                            lg = lg[0]
                        lg_np = lg.float().cpu().numpy()
                        base = [r.uid, r.lang, r.speaker_id, str(getattr(r, "calib", "0")), dataset, cond]
                        for ip, (pnm, au, shf, _) in enumerate(pairs):
                            rl = lg_np[ip]
                            med = float(np.median(rl))
                            conf = float(rl.max() - med)
                            loc3 = float(rl[max(0, zero_cls - 1) : min(len(rl), zero_cls + 2)].max() - med)
                            loc2 = float(rl[zero_cls] - med)
                            p_soft = np.exp(rl - rl.max())
                            p_soft = p_soft / p_soft.sum()
                            p_zero = float(p_soft[zero_cls])
                            # Fair shift-aware score for Synchformer = p(offset = 0) per synchformer-shift-check
                            pred = float(grid[int(rl.argmax())]) * FPS
                            w.writerow(base + [pnm, au, shf, judge_kind, f"{conf:.6g}", f"{loc3:.6g}", f"{loc2:.6g}", f"{p_zero:.6g}", f"{p_zero:.6g}", f"{pred:.3g}"])
                f.flush()
                atomic_copy_csv(tmp_p, out_p)
                print(f"[{judge_kind} {si}/{sk}] {dataset}/{cond} in {time.time()-t0:.1f}s", flush=True)
        atomic_copy_csv(tmp_p, out_p)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--dataset", required=True, choices=["vb2_b1", "bilingual_b1", "bilingual_a", "zeroshot_6lang", "latentsync_b1"])
    ap.add_argument("--judge", required=True, choices=["syncnet_both", "avh_base_en", "synchformer_as", "synchformer_lrs3"])
    ap.add_argument("--conds", default="v_null,v_fps8,v_crf34,v_occ75")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no_shifts", action="store_true")
    args = ap.parse_args()

    wdir = Path(args.work)
    man_map = {
        "vb2_b1": "test_vb2_split_b1.csv",
        "bilingual_b1": "test_bilingual_b1.csv",
        "bilingual_a": "test_bilingual_a.csv",
        "zeroshot_6lang": "test_zeroshot_6lang.csv",
        "latentsync_b1": "test_latentsync_b1.csv",
    }
    df = pd.read_csv(wdir / "articsync_v3/manifests" / man_map[args.dataset], dtype=str)
    if args.dataset in ("vb2_b1", "bilingual_b1", "bilingual_a", "latentsync_b1"):
        assert_no_split_b2(df["speaker_id"].unique(), args.dataset)

    out_dir = wdir / "articsync_v3/baseline_csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = tuple(c.strip() for c in args.conds.split(",") if c.strip())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wide_crop = args.dataset == "zeroshot_6lang"
    si, sk = (int(x) for x in args.shard.split("/"))
    use_shifts = not args.no_shifts

    if args.judge == "syncnet_both":
        eval_syncnet_both(df, args.dataset, conds, wdir, out_dir, dev, wide_crop, (si, sk), use_shifts)
    elif args.judge == "avh_base_en":
        eval_avhubert(df, args.dataset, conds, wdir, out_dir, dev, wide_crop, (si, sk), use_shifts)
    else:
        eval_synchformer(df, args.dataset, conds, args.judge, wdir, out_dir, dev, wide_crop, (si, sk), use_shifts)


if __name__ == "__main__":
    main()
