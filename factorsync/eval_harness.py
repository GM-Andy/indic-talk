"""Unified audit-compliant evaluation harness for all judges & arms.

Scores TalkVid 577 and/or VoxBlink2 Split-A Dev 574 across clean & evidence-dose conditions
with identical 20 cross-speaker swap donors/clip and +-3, +-5 frame hard-shift negatives.
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorsync.common import (
    FPS,
    SR,
    VSHIFT,
    assert_no_split_b,
    compute_mfcc,
    curve_to_metrics,
    load_syncnet_v2,
    read_frames_224,
    read_wav_16k,
    run_canary_check,
    shift_audio,
    syncnet_aud_feats,
    syncnet_lag_matrix_delta_cos,
    syncnet_lag_matrix_l2,
    syncnet_lip_feats,
    work_dir,
)
from factorsync.model import FactorSyncJudge

COLS = [
    "uid",
    "lang",
    "speaker_id",
    "calib",
    "dataset",
    "cond",
    "pair",
    "audio_uid",
    "shift_frames",
    "judge",
    "conf",
    "conf_local",
    "conf_loc2",
    "pred_offset",
    "coherence",
    "ev_prob",
    "ev_score",
    "dist0",
]
HARD_SHIFTS = (-5, -3, 3, 5)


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


def _fmt(v, k=6):
    if v is None:
        return ""
    fv = float(v)
    return f"{fv:.{k}g}" if np.isfinite(fv) else ""


def _curve_loc2(d_mat: torch.Tensor, vshift: int = VSHIFT) -> float:
    mean_d = d_mat.mean(dim=0).numpy()
    med_d = float(np.median(mean_d))
    return float(med_d - np.min(mean_d[vshift - 2 : vshift + 3]))


def eval_syncnet_family(df: pd.DataFrame, dataset: str, conds: list[str], judge_kind: str, judge_name: str, ckpt: str, out_csv: str, dev: str):
    wdir = work_dir()
    backbone = load_syncnet_v2(device=dev)
    fs_model = None
    if judge_kind == "syncnet_ft":
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        backbone.load_state_dict(sd, strict=True)
        backbone.eval()
    elif judge_kind == "factorsync":
        fs_model = FactorSyncJudge(backbone, hid_dim=128).to(dev)
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        fs_model.load_state_dict(ck["model"], strict=True)
        fs_model.eval()

    # Canary check on first TalkVid/eval clip with stock SyncNet before running
    first_r = df.iloc[0]
    cmp4, cwav = resolve_clip_paths(wdir, dataset, first_r.uid, conds[0])
    if judge_kind == "stock_syncnet":
        m0, m5, mrev = run_canary_check(backbone, str(cmp4), str(cwav))
        print(f"[CANARY PASS] stock_syncnet pos_conf={m0['conf']:.3f} off0={m0['pred_offset']} off+5={m5['pred_offset']} rev_conf={mrev['conf']:.3f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", buffering=65536, newline="") as fo:
        w = csv.writer(fo)
        w.writerow(COLS)

        for cond in conds:
            t0 = time.time()
            # 1. Pre-extract per-clip visual & audio embeddings (pos + 4 hard shifts) in one pass
            v_cache, a_cache, s_cache = {}, {}, {}
            for r in df.itertuples():
                mp4, wav_p = resolve_clip_paths(wdir, dataset, r.uid, cond)
                if not (mp4.exists() and wav_p.exists()):
                    continue
                fr = read_frames_224(str(mp4))
                wav = read_wav_16k(str(wav_p))
                if fs_model is not None:
                    ve = fs_model.extract_lip(fr)
                else:
                    ve = syncnet_lip_feats(backbone, fr)
                v_cache[r.uid] = ve

                mf0 = compute_mfcc(wav)
                n0 = min(ve.shape[0], (mf0.shape[1] - 20) // 4 + 1)
                if fs_model is not None:
                    a_cache[r.uid] = fs_model.extract_aud(mf0, n0)
                else:
                    a_cache[r.uid] = syncnet_aud_feats(backbone, mf0, n0)

                s_cache[r.uid] = {}
                for sh in HARD_SHIFTS:
                    w_sh = shift_audio(wav, sh)
                    mf_s = compute_mfcc(w_sh)
                    ns = min(ve.shape[0], (mf_s.shape[1] - 20) // 4 + 1)
                    if fs_model is not None:
                        s_cache[r.uid][sh] = fs_model.extract_aud(mf_s, ns)
                    else:
                        s_cache[r.uid][sh] = syncnet_aud_feats(backbone, mf_s, ns)

            # 2. Score pos, 4 hard shifts, and 20 swaps
            n_rows = 0
            for r in df.itertuples():
                if r.uid not in v_cache:
                    continue
                ve = v_cache[r.uid]
                base = [r.uid, r.lang, r.speaker_id, r.calib, dataset, cond]

                # Helper to emit metrics row(s)
                def emit(pair_lbl, aud_uid, sh_val, ae):
                    nonlocal n_rows
                    if fs_model is not None:
                        m = fs_model.score_embeddings(ve, ae)
                        w.writerow(base + [pair_lbl, aud_uid, sh_val, judge_name, _fmt(m["conf"]), _fmt(m["conf_local"]), _fmt(m["conf_loc2"]), m["pred_offset"], _fmt(m["coherence"]), _fmt(m["ev_prob"]), _fmt(m["ev_score"]), _fmt(m["dist0"])])
                        n_rows += 1
                    elif judge_kind == "stock_syncnet":
                        dm_l2 = syncnet_lag_matrix_l2(ve, ae)
                        m1 = curve_to_metrics(dm_l2)
                        loc2_1 = _curve_loc2(dm_l2)
                        w.writerow(base + [pair_lbl, aud_uid, sh_val, "stock_syncnet", _fmt(m1["conf"]), _fmt(m1["conf_local"]), _fmt(loc2_1), m1["pred_offset"], _fmt(m1["coherence"]), "", _fmt(m1["coherence"]), _fmt(m1["dist0"])])

                        dm_dc = syncnet_lag_matrix_delta_cos(ve, ae)
                        m2 = curve_to_metrics(dm_dc)
                        loc2_2 = _curve_loc2(dm_dc)
                        w.writerow(base + [pair_lbl, aud_uid, sh_val, "delta_cos", _fmt(m2["conf"]), _fmt(m2["conf_local"]), _fmt(loc2_2), m2["pred_offset"], _fmt(m2["coherence"]), "", _fmt(m2["coherence"]), _fmt(m2["dist0"])])
                        n_rows += 2
                    else:
                        dm = syncnet_lag_matrix_l2(ve, ae)
                        m = curve_to_metrics(dm)
                        loc2 = _curve_loc2(dm)
                        w.writerow(base + [pair_lbl, aud_uid, sh_val, judge_name, _fmt(m["conf"]), _fmt(m["conf_local"]), _fmt(loc2), m["pred_offset"], _fmt(m["coherence"]), "", _fmt(m["coherence"]), _fmt(m["dist0"])])
                        n_rows += 1

                emit("pos", r.uid, 0, a_cache[r.uid])
                for sh in HARD_SHIFTS:
                    emit(f"shift_{sh}", r.uid, sh, s_cache[r.uid][sh])
                for d_uid in str(r.donors).split(";"):
                    if d_uid in a_cache:
                        emit("swap", d_uid, 0, a_cache[d_uid])
            fo.flush()
            print(f"[{judge_name}] {dataset}/{cond}: {n_rows} rows in {time.time() - t0:.1f}s", flush=True)


@torch.no_grad()
def eval_synchformer(df: pd.DataFrame, dataset: str, conds: list[str], judge_kind: str, out_csv: str, dev: str):
    import torchvision
    from omegaconf import OmegaConf

    wdir = work_dir()
    sy_dir = str(wdir / "software" / "Synchformer")
    exp = "23-12-23T18-33-57" if judge_kind == "synchformer_lrs3" else "24-01-04T16-39-21"
    script_dir = str(Path(__file__).resolve().parent)
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != script_dir]
    if "model" in sys.modules:
        del sys.modules["model"]
    for p in (f"{sy_dir}/model/modules/feat_extractors/visual", sy_dir):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    from utils.utils import instantiate_from_config

    cfg = OmegaConf.load(f"{sy_dir}/logs/sync_models/{exp}/cfg-{exp}.yaml")
    for k in ("afeat_extractor", "vfeat_extractor"):
        cfg.model.params[k].params.ckpt_path = None
    cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(".modules.feature_selector.", ".sync_model.")
    m = instantiate_from_config(cfg.model).to(dev).eval()
    m.load_state_dict(torch.load(f"{sy_dir}/logs/sync_models/{exp}/{exp}.pt", map_location="cpu", weights_only=False)["model"])
    tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
    tf_aud = torchvision.transforms.Compose(
        [
            instantiate_from_config(c)
            for c in cfg.transform_sequence_test
            if not any(k in str(c.target) for k in ("RGBSpatialCrop", "RGBToHalfToZeroOne", "RGBNormalize"))
        ]
    )
    grid = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls))
    zero_cls = int(np.argmin(np.abs(grid - (5 / FPS if judge_kind == "synchformer_lrs3" else 0.0))))
    half_amp = bool(cfg.training.use_half_precision) and dev == "cuda"

    def _tile_to_5s(v, arr):
        need_s, dur = 5.0, min(len(arr) / SR, v.shape[0] / FPS)
        if dur < need_s - 1e-6:
            nf, ns = int(dur * FPS), int(dur * SR)
            reps = int(np.ceil(need_s / max(dur, 1e-3)))
            v = v[:nf].repeat(reps, 1, 1, 1)[: int(round(need_s * FPS))]
            arr = np.tile(arr[:ns], reps)[: int(need_s * SR)]
        return v, arr

    def prep_pair(frames, wav_arr):
        v = torch.from_numpy(frames[..., ::-1].copy()).permute(0, 3, 1, 2)
        arr = wav_arr.astype(np.float32) / 32768.0
        v, arr = _tile_to_5s(v, arr)
        item = dict(video=v, audio=torch.from_numpy(arr), meta={"video": {"fps": [FPS]}, "audio": {"framerate": [float(SR)]}}, path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
        return tf(item)

    def prep_audio_only(n_vframes: int, wav_arr):
        v = torch.zeros((n_vframes, 3, 2, 2), dtype=torch.uint8)
        arr = wav_arr.astype(np.float32) / 32768.0
        v, arr = _tile_to_5s(v, arr)
        item = dict(video=v, audio=torch.from_numpy(arr), meta={"video": {"fps": [FPS]}, "audio": {"framerate": [float(SR)]}}, path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
        return tf_aud(item)

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", buffering=65536, newline="") as fo:
        w = csv.writer(fo)
        w.writerow(COLS)

        for cond in conds:
            t0 = time.time()
            # Precompute visual and audio features per clip
            v_feats, a_feats, s_feats = {}, {}, {}
            for r in df.itertuples():
                mp4, wav_p = resolve_clip_paths(wdir, dataset, r.uid, cond)
                if not (mp4.exists() and wav_p.exists()):
                    continue
                fr = read_frames_224(str(mp4))
                wav = read_wav_16k(str(wav_p))
                b0 = torch.utils.data.default_collate([prep_pair(fr, wav)])
                with torch.autocast("cuda", enabled=half_amp):
                    vf = m.vproj(m.extract_vfeats(b0["video"].to(dev), False))
                    af = m.aproj(m.extract_afeats(b0["audio"].to(dev), False))
                v_feats[r.uid] = vf.squeeze(0).cpu()  # [S, tv, D]
                a_feats[r.uid] = af.squeeze(0).cpu()
                s_feats[r.uid] = {}
                for sh in HARD_SHIFTS:
                    b_sh = torch.utils.data.default_collate([prep_audio_only(fr.shape[0], shift_audio(wav, sh))])
                    with torch.autocast("cuda", enabled=half_amp):
                        afs = m.aproj(m.extract_afeats(b_sh["audio"].to(dev), False))
                    s_feats[r.uid][sh] = afs.squeeze(0).cpu()

            n_rows = 0
            for r in df.itertuples():
                if r.uid not in v_feats:
                    continue
                vf = v_feats[r.uid]
                S, tv, D = vf.shape
                pairs = [("pos", r.uid, 0, a_feats[r.uid])]
                for sh in HARD_SHIFTS:
                    pairs.append((f"shift_{sh}", r.uid, sh, s_feats[r.uid][sh]))
                for d_uid in str(r.donors).split(";"):
                    if d_uid in a_feats:
                        pairs.append(("swap", d_uid, 0, a_feats[d_uid]))

                # Batch all 25 transformer calls together!
                vb = vf.unsqueeze(0).expand(len(pairs), S, tv, D).reshape(len(pairs), S * tv, D).to(dev)
                ab = torch.stack([p[3] for p in pairs], dim=0)
                _, Sa, ta, _ = ab.shape
                ab = ab.reshape(len(pairs), Sa * ta, D).to(dev)
                with torch.autocast("cuda", enabled=half_amp):
                    lg = m.transformer(vb, ab)
                if isinstance(lg, tuple):
                    lg = lg[0]
                lg_np = lg.float().cpu().numpy()  # [25, C]
                base = [r.uid, r.lang, r.speaker_id, r.calib, dataset, cond]
                for idx_p, (pair_lbl, aud_uid, sh_val, _) in enumerate(pairs):
                    row_lg = lg_np[idx_p]
                    # Margin in logit space (avoids Block-3 softmax saturation!)
                    med_lg = float(np.median(row_lg))
                    margin_all = float(row_lg.max() - med_lg)
                    lo = max(0, zero_cls - 1)
                    hi = min(len(row_lg), zero_cls + 2)
                    margin_loc = float(row_lg[lo:hi].max() - med_lg)
                    margin_zero = float(row_lg[zero_cls] - med_lg)
                    pred_off = float(grid[int(row_lg.argmax())]) * FPS
                    p_soft = np.exp(row_lg - row_lg.max())
                    p_soft = p_soft / p_soft.sum()
                    w.writerow(base + [pair_lbl, aud_uid, sh_val, judge_kind, _fmt(margin_all), _fmt(margin_loc), _fmt(margin_zero), _fmt(pred_off, 3), _fmt(float(p_soft[zero_cls])), "", _fmt(float(p_soft.max())), ""])
                    n_rows += 1
            fo.flush()
            print(f"[{judge_kind}] {dataset}/{cond}: {n_rows} rows in {time.time() - t0:.1f}s", flush=True)


@torch.no_grad()
def eval_avhubert(df: pd.DataFrame, dataset: str, conds: list[str], judge_name: str, hf_dir: str, out_csv: str, dev: str,
                  roi: str = "meta"):
    """AV-HuBERT judge (hpc_next/judges_extra.py AVHubertJudge: unimodal passes, last encoder layer, unit-norm
    per-frame embeddings). Same pairs as the SyncNet family: pos, 4 hard shifts, 20 swap donors per clip.

    Mouth ROIs are cut from each dose version's own frames. The ROI geometry (MediaPipe landmarks) comes from
    the clip's clean v_null version whenever the frame count matches, so mouth occlusion or heavy compression
    tests the encoder, not the landmark detector; otherwise landmarks are computed on that version.
    Landmarks are cached in WORK/factorsync/lm_cache/<dataset>/<uid>.npy (frames x 468 x 2, NaN = no face).
    Lag sweep: dist_t(d) = 1 - cos(v_t, a_{t+d}), d in [-15, 15] frames, over a fixed t range; metrics from
    common.curve_to_metrics and _curve_loc2 exactly as for SyncNet (conf, conf_local |d| <= 3, conf_loc2 |d| <= 2,
    pred_offset = -argmin_d, coherence of per-frame argmins written to coherence and ev_score, dist0)."""
    hn = str(Path(__file__).resolve().parent.parent / "hpc_next")
    if hn not in sys.path:
        sys.path.insert(0, hn)
    import common as hcommon  # hpc_next/common.py (mp_landmarks)
    import judges_extra as J

    wdir = work_dir()
    judge = J.AVHubertJudge(judge_name, hf_dir, roi, dev)
    VS = J.VS
    lm_dir = wdir / "factorsync" / "lm_cache" / dataset
    lm_dir.mkdir(parents=True, exist_ok=True)

    def _save(f, lm):
        np.save(f, np.stack([np.full((468, 2), np.nan) if x is None else np.asarray(x, float) for x in lm]))

    def landmarks(uid, frames):
        f = lm_dir / f"{uid}.npy"
        if not f.exists():                       # clean geometry, computed once per clip
            mp4c, _ = resolve_clip_paths(wdir, dataset, uid, "v_null")
            _save(f, hcommon.mp_landmarks(read_frames_224(str(mp4c)) if mp4c.exists() else frames))
        L = np.load(f)
        if len(L) == len(frames):
            return [None if np.isnan(x).all() else x for x in L]
        return hcommon.mp_landmarks(frames)      # frame count differs: this version's own landmarks

    def aud_emb(wav, T):
        a = J.avh_audio_feats(wav)
        a = a[:T] if len(a) >= T else torch.cat([a, torch.zeros(T - len(a), a.shape[1])])
        return judge._encode(input_values=a[None].to(dev))

    def sweep(v, a):
        """Per-frame distance matrix [t, 31] over a fixed t range, then the SyncNet-family metrics."""
        n = min(len(v), len(a))
        if n - 2 * VS < 8:
            return None
        t = torch.arange(VS, n - VS, device=v.device)
        dm = torch.stack([1 - (v[t] * a[t + d]).sum(1) for d in range(-VS, VS + 1)], dim=1).float().cpu()
        m = curve_to_metrics(dm, vshift=VS)
        m["conf_loc2"] = _curve_loc2(dm, vshift=VS)
        return m

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", buffering=65536, newline="") as fo:
        w = csv.writer(fo)
        w.writerow(COLS)
        for cond in conds:
            t0 = time.time()
            v_cache, a_cache, s_cache, n_skip = {}, {}, {}, 0
            for r in df.itertuples():
                mp4, wav_p = resolve_clip_paths(wdir, dataset, r.uid, cond)
                if not (mp4.exists() and wav_p.exists()):
                    continue
                try:
                    fr = read_frames_224(str(mp4))
                    wav = read_wav_16k(str(wav_p))
                    ve = judge.prep_video(fr, landmarks(r.uid, fr))
                except Exception as e:  # noqa: BLE001
                    print(f"[{judge_name}] fail {cond} {r.uid}: {type(e).__name__} {str(e)[:120]}", flush=True)
                    ve = None
                if ve is None:
                    n_skip += 1
                    continue
                T = ve.shape[0]
                v_cache[r.uid] = ve.cpu()                # caches on CPU: 577 clips x 5 audio passes x T x 768
                a_cache[r.uid] = aud_emb(wav, T).cpu()
                s_cache[r.uid] = {sh: aud_emb(shift_audio(wav, sh), T).cpu() for sh in HARD_SHIFTS}
            n_rows = 0
            for r in df.itertuples():
                if r.uid not in v_cache:
                    continue
                ve = v_cache[r.uid]
                base = [r.uid, r.lang, r.speaker_id, r.calib, dataset, cond]
                pairs = [("pos", r.uid, 0, a_cache[r.uid])] + [(f"shift_{sh}", r.uid, sh, s_cache[r.uid][sh]) for sh in HARD_SHIFTS]
                pairs += [("swap", d, 0, a_cache[d]) for d in str(r.donors).split(";") if d in a_cache]
                for lbl, au, sh, ae in pairs:
                    m = sweep(ve, ae)
                    if m is None:
                        continue
                    w.writerow(base + [lbl, au, sh, judge_name, _fmt(m["conf"]), _fmt(m["conf_local"]), _fmt(m["conf_loc2"]),
                                       m["pred_offset"], _fmt(m["coherence"]), "", _fmt(m["coherence"]), _fmt(m["dist0"])])
                    n_rows += 1
            fo.flush()
            print(f"[{judge_name}] {dataset}/{cond}: {len(v_cache)} clips, {n_skip} skipped (no face / too short), "
                  f"{n_rows} rows in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["talkvid", "vb2_dev"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--conds", required=True)
    ap.add_argument("--judge_kind", required=True, choices=["stock_syncnet", "syncnet_ft", "factorsync", "synchformer_lrs3", "synchformer_as", "avhubert"])
    ap.add_argument("--judge_name", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="clips per language (0=all)")
    a = ap.parse_args()

    df = pd.read_csv(a.manifest, dtype=str)
    assert_no_split_b(df["speaker_id"].tolist(), a.dataset)
    if a.limit > 0:
        df = df.groupby("lang", sort=False).head(a.limit).reset_index(drop=True)
    conds = [c.strip() for c in a.conds.split(",") if c.strip()]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    jname = a.judge_name or a.judge_kind

    if a.judge_kind == "avhubert":
        hf = a.ckpt or str(work_dir() / "software" / "judges" / "hf" / "base_lrs3_iter5")
        eval_avhubert(df, a.dataset, conds, a.judge_name or "avh_base_en", hf, a.out, dev)
    elif a.judge_kind in ("synchformer_lrs3", "synchformer_as"):
        eval_synchformer(df, a.dataset, conds, a.judge_kind, a.out, dev)
    else:
        eval_syncnet_family(df, a.dataset, conds, a.judge_kind, jname, a.ckpt, a.out, dev)


if __name__ == "__main__":
    main()
