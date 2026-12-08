"""Unified dev and confirmatory evaluation harness for ArticSync-ACV and SOTA baselines.

Enforces strict dual-operating-point reporting for EVERY judge:
  1. FRR @ 1% Swap FAR     (clean-calibrated AND per-condition matched-FAR)
  2. FRR @ 1% 5f-Shift FAR (clean-calibrated AND per-condition matched-FAR)
and scores Synchformer strictly by p(offset = 0) (`p_zero` / `coherence`), never max(-1..+1).
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from articsync.data import assert_no_split_b2, same_speaker_donors
from articsync.features import SHIFTS, delta_rms_f32
from articsync.model import ArticSyncACVModel
from articsync.scoring import clip_metrics, fast_auc, score_pair_curves
from fit_cca import project_and_l2norm, score_cca_clip
from articsync.sfhead import SyncTransformerHead, clip_probs as sf_clip_probs, score_from_probs as sf_score_from_probs
from articsync.snhead import clip_curves as sn_clip_curves, score_from_curves as sn_score_from_curves

_FORK_CTX = {}


_HEAD_MEMO: dict = {}  # (weights, uid, cond, n candidates) -> class probabilities or distance curves
EVAL_SEEDS = tuple(int(x) for x in os.environ.get("EVAL_SEEDS", "0,1,2").split(","))  # preliminary runs: fewer seeds, same for every arm

def load_ckpt_model(ckpt_path: Path, dev: str, sw_root: str) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ck["cfg"]
    if cfg.get("arch") in ("sfhead", "snhead"):
        from train_sfhead import build_head
        m = build_head(cfg).to(dev).eval()
        m.load_state_dict(ck["state"])
        return m, cfg
    m = ArticSyncACVModel(
        arch=cfg.get("arch", "acv"),
        use_vtp=cfg["use_vtp"],
        use_mvsr=cfg.get("use_mvsr", True),
        dim_vtp=cfg.get("dim_vtp", 512),
        dim_a=cfg.get("dim_a", 1024),
        use_deconv=cfg.get("use_deconv", True),
        use_peak_pool=cfg.get("use_peak_pool", True),
        use_null_head=cfg.get("use_null_head", True),
        finetune_mvsr=cfg.get("finetune_mvsr", False),
        lora_r=cfg.get("lora_r", 16),
        sw_root=sw_root,
        delta_in=cfg["delta_in"],
        delta_out=cfg["delta_out"],
    ).to(dev).eval()
    m.load_trainable_state_dict(ck["state"])
    return m, cfg


def preload_feature_dir(
    df: pd.DataFrame,
    feat_dir: Path,
    conds: tuple[str, ...],
    need_raw_vtp: bool = False,
    alt_speech: dict[str, Path] | None = None,
    need_raw: bool = False,
) -> dict:
    """Load standardized audio and visual features for one dataset into RAM once.

    alt_speech maps an English speech-encoder name to its feature dir (scripts/extract_speech.py). Only clips
    that have every requested speech encoder are kept, so all arms are scored on the same clips.
    need_raw also keeps un-normalised copies (keys raw_*) for heads that do their own normalisation.
    """
    alt_speech = alt_speech or {}
    aud, aud_alt, raw_aud = {}, {k: {} for k in alt_speech}, {}
    for r in df.itertuples():
        ap = feat_dir / f"{r.uid}__aud.npz"
        if not ap.exists() or not all((d / f"{r.uid}__aud.npz").exists() for d in alt_speech.values()):
            continue
        za_np = np.load(ap)
        aud[r.uid] = {sh: delta_rms_f32(za_np[f"mms_{sh}"]) for sh in SHIFTS}
        if need_raw:
            raw_aud[("mms", r.uid)] = {sh: za_np[f"mms_{sh}"].astype(np.float16) for sh in SHIFTS}
        for k, d in alt_speech.items():
            zs = np.load(d / f"{r.uid}__aud.npz")
            aud_alt[k][r.uid] = {sh: delta_rms_f32(zs[f"sp_{sh}"]) for sh in SHIFTS}
            if need_raw:
                raw_aud[(k, r.uid)] = {sh: zs[f"sp_{sh}"].astype(np.float16) for sh in SHIFTS}

    sub = df[df["uid"].isin(aud)].reset_index(drop=True)
    vid = {c: {} for c in conds}
    for cond in conds:
        for r in sub.itertuples():
            vp = feat_dir / f"{r.uid}__{cond}.npz"
            if not vp.exists():
                continue
            zv_np = np.load(vp)
            entry = {"vtp": delta_rms_f32(zv_np["vtp"])}
            if "mvsr" in zv_np:  # absent in the Synchformer-encoder cache (feats_sf), whose arms use VTP slots only
                entry["mvsr"] = delta_rms_f32(zv_np["mvsr"])
            if need_raw_vtp or need_raw:
                entry["raw_vtp"] = zv_np["vtp"].astype(np.float16)
            if need_raw and "mvsr" in zv_np:
                entry["raw_mvsr"] = zv_np["mvsr"].astype(np.float16)
            vid[cond][r.uid] = entry
    return {"aud": aud, "aud_alt": aud_alt, "raw_aud": raw_aud, "vid": vid, "sub_df": sub}


SELF_MIN_LAG = 30  # frames (1.2 s): far outside every judge's +-15-frame search window


def wrong_audio(r, own0: np.ndarray, lookup) -> list[np.ndarray]:
    """Wrong-audio candidates for clip r. Normally the manifest donors (other clips), looked up with lookup(uid)
    (None when missing). With donors "@self" (sets ending in _self), the clip's own audio is rotated in time by a
    third, half and two thirds of its length, keeping only rotations of at least SELF_MIN_LAG frames: same voice,
    same recording, different words."""
    don = str(getattr(r, "donors", ""))
    if don == "@self":
        n = len(own0)
        ks = [int(round(f * n)) for f in (1 / 3, 1 / 2, 2 / 3)]
        roll = (lambda k: torch.roll(own0, k, dims=0)) if torch.is_tensor(own0) else (lambda k: np.roll(own0, k, axis=0))
        return [roll(k) for k in ks if min(k, n - k) >= SELF_MIN_LAG]
    arrs = [lookup(d) for d in don.split(";") if d]
    return [a for a in arrs if a is not None][:20]


READOUT_K = int(os.environ.get("READOUT_K", "16"))


def _roll(a, k):
    return torch.roll(a, k, dims=0) if torch.is_tensor(a) else np.roll(a, k, axis=0)


def readout(score_fn, auds: list, mode: str, k: int = READOUT_K):
    """Score each audio against the video, then re-express the score against a cohort made from the same audio.

    The cohort for an audio track is k circular rotations of that track by at least SELF_MIN_LAG frames: same voice,
    same recording, same video, but no alignment. Under the null (audio not aligned to this video) the unrotated score
    is exchangeable with the cohort, so a threshold on the normalised score has the same false-accept rate whatever the
    language or speaker; only power can differ. Known ideas applied: cohort score normalisation from speaker
    verification (Z-norm / AS-norm) and the circular-shift permutation test.
      raw     the judge's own score
      center  score minus the cohort mean
      z       (score - cohort mean) / cohort sd
      rank    share of the cohort below the score, z breaking ties
    score_fn(list of audio arrays) -> (scores [N], offsets [N]). Offsets always come from the unrotated audio."""
    sc, off = score_fn(auds)
    if mode in ("", "raw"):
        return sc, off
    out = np.full(len(auds), np.nan, np.float32)
    for i, a in enumerate(auds):
        n = len(a)
        lo, hi = SELF_MIN_LAG, n - SELF_MIN_LAG
        if hi - lo < k:
            continue
        # the track and its cohort go through one call, so both see the same clip length
        allv = np.asarray(score_fn([a] + [_roll(a, int(x)) for x in np.linspace(lo, hi, k).round()])[0], np.float32)
        s, c = allv[0], allv[1:]
        mu, sd = c.mean(), c.std() + 1e-3
        z = (s - mu) / sd
        out[i] = {"center": s - mu, "z": z, "rank": (c < s).mean() + 1e-3 * np.tanh(z)}[mode]
    return out, off


def eval_articsync_feature_dir(
    model: ArticSyncACVModel,
    cfg: dict,
    df: pd.DataFrame,
    feat_dir: Path,
    conds: tuple[str, ...],
    dev: str,
    cache: dict | None = None,
) -> dict:
    """Evaluate one trained ArticSync-ACV checkpoint over cached or on-disk features."""
    if cfg.get("arch") in ("sfhead", "snhead"):
        return eval_sfhead(model, cfg, conds, dev, cache)
    is_ft = cfg.get("finetune_mvsr", False)
    za_map = {}
    speech = cfg.get("speech", "mms")
    with torch.no_grad():
        if cache is not None:
            aud_src = cache["aud"] if speech == "mms" else cache["aud_alt"][speech]
            for uid, aud_sh in aud_src.items():
                za_map[uid] = {
                    sh: model.encode_a(torch.from_numpy(arr).to(dev).unsqueeze(0))[0]
                    for sh, arr in aud_sh.items()
                }
            sub = cache["sub_df"]
        else:
            if speech != "mms":
                raise ValueError("arms with an English speech encoder need a preloaded cache")
            for r in df.itertuples():
                ap = feat_dir / f"{r.uid}__aud.npz"
                if not ap.exists():
                    continue
                za_np = np.load(ap)
                za_map[r.uid] = {
                    sh: model.encode_a(torch.from_numpy(delta_rms_f32(za_np[f"mms_{sh}"])).to(dev).unsqueeze(0))[0]
                    for sh in SHIFTS
                }
            sub = df[df["uid"].isin(za_map)].reset_index(drop=True)

    N = len(sub)
    out = {}
    with torch.no_grad():
        for cond in conds:
            pos = np.full(N, np.nan, np.float32)
            swp = np.full((N, 20), np.nan, np.float32)
            sh3 = np.full((N, 2), np.nan, np.float32)
            sh5 = np.full((N, 2), np.nan, np.float32)
            pos_off = np.full(N, np.nan, np.float32)
            lag_mean = np.full(N, np.nan, np.float32)
            lag_peak = np.full(N, np.nan, np.float32)
            sh3_off = np.full((N, 2), np.nan, np.float32)
            sh5_off = np.full((N, 2), np.nan, np.float32)

            vcache = cache["vid"].get(cond, {}) if cache is not None else None
            for i, r in enumerate(sub.itertuples()):
                if vcache is not None:
                    entry = vcache.get(r.uid)
                    if entry is None:
                        continue
                    if is_ft:
                        rvt = torch.from_numpy(entry["raw_vtp"].astype(np.float32)).to(dev).unsqueeze(0)
                        vt = torch.from_numpy(entry["vtp"]).to(dev).unsqueeze(0) if cfg["use_vtp"] else None
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                            zv = model.encode_v(mvsr=None, vtp=vt, raw_vtp=rvt)[0]
                    else:
                        mv = torch.from_numpy(entry["mvsr"]).to(dev).unsqueeze(0) if cfg.get("use_mvsr", True) else None
                        vt = torch.from_numpy(entry["vtp"]).to(dev).unsqueeze(0) if cfg["use_vtp"] else None
                        zv = model.encode_v(mvsr=mv, vtp=vt, raw_vtp=None)[0]
                else:
                    vp = feat_dir / f"{r.uid}__{cond}.npz"
                    if not vp.exists():
                        continue
                    zv_np = np.load(vp)
                    if is_ft:
                        rvt = torch.from_numpy(zv_np["vtp"].astype(np.float32)).to(dev).unsqueeze(0)
                        vt = torch.from_numpy(delta_rms_f32(zv_np["vtp"])).to(dev).unsqueeze(0) if cfg["use_vtp"] else None
                        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                            zv = model.encode_v(mvsr=None, vtp=vt, raw_vtp=rvt)[0]
                    else:
                        mv = torch.from_numpy(delta_rms_f32(zv_np["mvsr"])).to(dev).unsqueeze(0)
                        vt = torch.from_numpy(delta_rms_f32(zv_np["vtp"])).to(dev).unsqueeze(0) if cfg["use_vtp"] else None
                        zv = model.encode_v(mvsr=mv, vtp=vt, raw_vtp=None)[0]

                dons = wrong_audio(r, za_map[r.uid][0], lambda d: za_map[d][0] if d in za_map else None)
                a_list = [
                    za_map[r.uid][0], za_map[r.uid][-5], za_map[r.uid][-3], za_map[r.uid][3], za_map[r.uid][5],
                ] + dons
                def _fn(A, zv=zv):
                    r_ = score_pair_curves(model, zv, A)
                    return r_["sync_logodds"], r_["pred_offset"]
                sc, off = readout(_fn, a_list, cfg.get("readout", "raw"))
                # split the in-sync clip's lag logits into a level (mean over lags) and a contrast (peak minus mean)
                ll = score_pair_curves(model, zv, [a_list[0]])["logits_lag"][0]
                lag_mean[i], lag_peak[i] = float(ll.mean()), float(ll.max() - ll.mean())
                pos[i] = sc[0]
                sh5[i] = [sc[1], sc[4]]
                sh3[i] = [sc[2], sc[3]]
                if dons:
                    swp[i, : len(dons)] = sc[5:]
                pos_off[i] = off[0]
                sh5_off[i] = [off[1], off[4]]
                sh3_off[i] = [off[2], off[3]]

            out[cond] = dict(
                pos=pos, swp=swp, sh3=sh3, sh5=sh5,
                pos_off=pos_off, sh3_off=sh3_off, sh5_off=sh5_off,
                lag_mean=lag_mean, lag_peak=lag_peak,
                sub_df=sub,
            )
    return out


def eval_sfhead(head: SyncTransformerHead, cfg: dict, conds: tuple[str, ...], dev: str, cache: dict) -> dict:
    """Score a Synchformer- or SyncNet-style head on raw cached features; same candidates and output arrays as
    ArticSync. With SWP_EN_ONLY=1 wrong-speaker candidates are scored for English clips only: they are all the
    1% rule needs, and they cost most of the compute (this changes auc_swap, which then uses English pairs)."""
    if cache is None or not cache.get("raw_aud"):
        raise ValueError("sfhead arms need a cache preloaded with need_raw=True")
    sub, speech = cache["sub_df"], cfg["speech"]
    sn = cfg["arch"] == "snhead"
    head_key = tuple(round(float(t.float().sum()), 4) for t in list(head.state_dict().values())[-2:])
    if len(_HEAD_MEMO) > 2_000_000:
        _HEAD_MEMO.clear()
    to = lambda x: torch.from_numpy(np.asarray(x, dtype=np.float32)).to(dev)
    out = {}
    for cond in conds:
        N = len(sub)
        pos, swp = np.full(N, np.nan, np.float32), np.full((N, 20), np.nan, np.float32)
        sh3, sh5 = np.full((N, 2), np.nan, np.float32), np.full((N, 2), np.nan, np.float32)
        pos_off, sh3_off, sh5_off = np.full(N, np.nan, np.float32), np.full((N, 2), np.nan, np.float32), np.full((N, 2), np.nan, np.float32)
        vcache = cache["vid"].get(cond, {})
        for i, r in enumerate(sub.itertuples()):
            e = vcache.get(r.uid)
            if e is None:
                continue
            v = np.concatenate(([e["raw_mvsr"]] if cfg["use_mvsr"] else []) + [e["raw_vtp"]], axis=1)
            own = cache["raw_aud"][(speech, r.uid)]
            dons = wrong_audio(r, own[0], lambda d: cache["raw_aud"][(speech, d)][0] if (speech, d) in cache["raw_aud"] else None)
            if os.environ.get("SWP_EN_ONLY") == "1" and r.lang != "en":
                dons = []
            auds = [own[0], own[-5], own[-3], own[3], own[5]] + dons
            def _fn(A, v=v, uid=r.uid):
                # "+LO" arms share weights with their base arm: probabilities are computed once per weights and clip
                mkey = (head_key, uid, cond, len(A), hash(np.ascontiguousarray(A[0]).tobytes()), hash(np.ascontiguousarray(A[-1]).tobytes()))
                raw = _HEAD_MEMO.get(mkey)
                if raw is None:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                        raw = (sn_clip_curves(head, to(v), [to(a) for a in A]) if sn
                               else sf_clip_probs(head, to(v), [to(a) for a in A])).float()
                    _HEAD_MEMO[mkey] = raw
                if sn:
                    res = sn_score_from_curves(raw, score="lo" if cfg.get("score") == "lo" else "conf")
                else:
                    res = sf_score_from_probs(raw, head.max_lag, head.n_null, "lo" if cfg.get("score") == "lo" else "near")
                return res["sync_logodds"], res["pred_offset"]
            sc, off = readout(_fn, auds, cfg.get("readout", "raw"))
            pos[i], sh5[i], sh3[i] = sc[0], [sc[1], sc[4]], [sc[2], sc[3]]
            if dons:
                swp[i, : len(dons)] = sc[5:]
            pos_off[i], sh5_off[i], sh3_off[i] = off[0], [off[1], off[4]], [off[2], off[3]]
        out[cond] = dict(pos=pos, swp=swp, sh3=sh3, sh5=sh5, pos_off=pos_off, sh3_off=sh3_off, sh5_off=sh5_off, sub_df=sub)
    return out


def eval_grouped(arm_names, arm_cfgs, ckpt_dir, df, fdir, conds, dev, sw_root, workers, preload_kw, sf_dir):
    """Score arms whose features live in different caches (native, or Synchformer's encoders under feats_sf/<tag>).
    Every cache is restricted to the clips all of them have, so all arms are scored on the same clips."""
    groups = {}
    for a in arm_names:
        groups.setdefault(arm_cfgs.get(a, {}).get("feats", "native"), []).append(a)
    caches = {}
    for g in groups:
        caches[g] = preload_feature_dir(df, fdir if g == "native" else sf_dir(g), conds,
                                        **(preload_kw if g == "native" else dict(need_raw=preload_kw.get("need_raw", False))))
    if "native" not in caches:
        caches["native"] = preload_feature_dir(df, fdir, conds, **preload_kw)
    common = set.intersection(*(set(c["sub_df"]["uid"]) for c in caches.values()))
    for c in caches.values():
        c["sub_df"] = c["sub_df"][c["sub_df"]["uid"].isin(common)].reset_index(drop=True)
    arm_runs = {}
    for g, arms in groups.items():
        arm_runs.update(eval_checkpoints_dict(arms, ckpt_dir, df, fdir, conds, dev, sw_root, caches[g], workers=workers))
    return caches["native"], arm_runs


def _eval_worker_ckpt(task: tuple[str, int, str]):
    aname, seed, cp_str = task
    ctx = _FORK_CTX
    torch.set_num_threads(ctx["threads"])
    m, cfg = load_ckpt_model(Path(cp_str), ctx["dev"], ctx["sw_root"])
    cfg = dict(cfg, readout=aname.partition("@")[2] or "raw")
    res = eval_articsync_feature_dir(m, cfg, ctx["df"], ctx["fdir"], ctx["conds"], ctx["dev"], cache=ctx["cache"])
    return aname, seed, res


def eval_checkpoints_dict(
    arm_names: list[str],
    ckpt_dir: Path,
    df: pd.DataFrame,
    fdir: Path,
    conds: tuple[str, ...],
    dev: str,
    sw_root: str,
    cache: dict,
    workers: int = 1,
) -> dict[str, list[dict]]:
    tasks = []
    for aname in arm_names:
        for s in EVAL_SEEDS:
            cp = ckpt_dir / f"{aname.partition('@')[0]}_s{s}.pt"
            if cp.exists():
                tasks.append((aname, s, str(cp)))

    arm_runs: dict[str, list[tuple[int, dict]]] = {}
    if workers > 1 and dev == "cpu" and sys.platform != "win32" and len(tasks) > 1:
        _FORK_CTX.clear()
        _FORK_CTX.update(dict(cache=cache, df=df, fdir=fdir, conds=conds, dev=dev, sw_root=sw_root, threads=max(1, 16 // workers)))
        with mp.get_context("fork").Pool(processes=workers) as pool:
            for idx, (aname, seed, res) in enumerate(pool.imap_unordered(_eval_worker_ckpt, tasks), 1):
                arm_runs.setdefault(aname, []).append((seed, res))
                if idx % 5 == 0 or idx == len(tasks):
                    print(f"  [eval progress] {idx}/{len(tasks)} checkpoints finished", flush=True)
        _FORK_CTX.clear()
    else:
        for aname, s, cp_str in tasks:
            m, cfg = load_ckpt_model(Path(cp_str), dev, sw_root)
            cfg = dict(cfg, readout=aname.partition("@")[2] or "raw")
            res = eval_articsync_feature_dir(m, cfg, df, fdir, conds, dev, cache=cache)
            arm_runs.setdefault(aname, []).append((s, res))
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()

    return {k: [r for _, r in sorted(v, key=lambda x: x[0])] for k, v in arm_runs.items()}


def eval_cca_feature_dir(cca: dict, df: pd.DataFrame, feat_dir: Path, conds: tuple[str, ...], cache: dict | None = None) -> dict:
    """Evaluate closed-form CPU ArticSync-CCA checkpoint."""
    za_map = {}
    if cache is not None:
        for uid, aud_sh in cache["aud"].items():
            za_map[uid] = {sh: project_and_l2norm(arr, cca["ym"], cca["Wy"]) for sh, arr in aud_sh.items()}
        sub = cache["sub_df"]
    else:
        for r in df.itertuples():
            ap = feat_dir / f"{r.uid}__aud.npz"
            if not ap.exists():
                continue
            z = np.load(ap)
            za_map[r.uid] = {sh: project_and_l2norm(delta_rms_f32(z[f"mms_{sh}"]), cca["ym"], cca["Wy"]) for sh in SHIFTS}
        sub = df[df["uid"].isin(za_map)].reset_index(drop=True)

    N = len(sub)
    out = {}
    for cond in conds:
        pos = np.full(N, np.nan, np.float32)
        swp = np.full((N, 20), np.nan, np.float32)
        sh3 = np.full((N, 2), np.nan, np.float32)
        sh5 = np.full((N, 2), np.nan, np.float32)
        pos_off = np.full(N, np.nan, np.float32)
        sh3_off = np.full((N, 2), np.nan, np.float32)
        sh5_off = np.full((N, 2), np.nan, np.float32)
        vcache = cache["vid"].get(cond, {}) if cache is not None else None
        for i, r in enumerate(sub.itertuples()):
            if vcache is not None:
                entry = vcache.get(r.uid)
                if entry is None:
                    continue
                mvsr_arr = entry["mvsr"]
            else:
                vp = feat_dir / f"{r.uid}__{cond}.npz"
                if not vp.exists():
                    continue
                z = np.load(vp)
                mvsr_arr = delta_rms_f32(z["mvsr"])
            zv = project_and_l2norm(mvsr_arr, cca["xm"], cca["Wx"])
            dons = wrong_audio(r, za_map[r.uid][0], lambda d: za_map[d][0] if d in za_map else None)
            a_list = [za_map[r.uid][0], za_map[r.uid][-5], za_map[r.uid][-3], za_map[r.uid][3], za_map[r.uid][5]] + dons
            lo, _, off = score_cca_clip(zv, a_list)
            pos[i] = lo[0]; sh5[i] = [lo[1], lo[4]]; sh3[i] = [lo[2], lo[3]]
            if dons:
                swp[i, : len(dons)] = lo[5:]
            pos_off[i] = off[0]; sh5_off[i] = [off[1], off[4]]; sh3_off[i] = [off[2], off[3]]
        out[cond] = dict(pos=pos, swp=swp, sh3=sh3, sh5=sh5, pos_off=pos_off, sh3_off=sh3_off, sh5_off=sh5_off, sub_df=sub)
    return out


def load_baseline_arrays(csv_paths: list[Path], man_df: pd.DataFrame, conds: tuple[str, ...], score_col: str, off_sign: float = 1.0) -> dict:
    """Align baseline CSV(s) onto man_df order cleanly."""
    parts = [pd.read_csv(p, dtype={"uid": str, "pair": str, "cond": str}) for p in csv_paths if p.exists()]
    if not parts:
        return {}
    df = pd.concat(parts, ignore_index=True)
    N = len(man_df)
    uid_pos = {u: i for i, u in enumerate(man_df["uid"])}
    out = {}
    for c in conds:
        g = df[df["cond"] == c]
        if g.empty:
            continue
        pos = np.full(N, np.nan, np.float32)
        swp = np.full((N, 20), np.nan, np.float32)
        sh3 = np.full((N, 2), np.nan, np.float32)
        sh5 = np.full((N, 2), np.nan, np.float32)
        pos_off = np.full(N, np.nan, np.float32)
        sh3_off = np.full((N, 2), np.nan, np.float32)
        sh5_off = np.full((N, 2), np.nan, np.float32)
        col = score_col if (score_col in g.columns and g[score_col].notna().any()) else "conf_loc2"

        for u, ug in g.groupby("uid"):
            i = uid_pos.get(u)
            if i is None:
                continue
            r_p = ug[ug["pair"] == "pos"]
            if not r_p.empty:
                pos[i] = float(r_p[col].iloc[0])
                pos_off[i] = off_sign * float(r_p["pred_offset"].iloc[0])
            for j, sh in enumerate((-3, 3)):
                rs = ug[ug["pair"] == f"shift_{sh}"]
                if not rs.empty:
                    sh3[i, j] = float(rs[col].iloc[0])
                    sh3_off[i, j] = off_sign * float(rs["pred_offset"].iloc[0])
            for j, sh in enumerate((-5, 5)):
                rs = ug[ug["pair"] == f"shift_{sh}"]
                if not rs.empty:
                    sh5[i, j] = float(rs[col].iloc[0])
                    sh5_off[i, j] = off_sign * float(rs["pred_offset"].iloc[0])
            sw = ug[ug["pair"] == "swap"]
            if not sw.empty:
                vals = sw[col].to_numpy(dtype=np.float32)[:20]
                swp[i, : len(vals)] = vals
        out[c] = dict(pos=pos, swp=swp, sh3=sh3, sh5=sh5, pos_off=pos_off, sh3_off=sh3_off, sh5_off=sh5_off, sub_df=man_df)
    return out


def summarize_dataset(dataset: str, arm_dicts: dict[str, list[dict]], conds: tuple[str, ...], ref_cond: str = "v_null"):
    """Average metrics across seeds, record per-seed table, and compute seed spread."""
    rows, seed_rows = [], []
    for arm, seed_runs in arm_dicts.items():
        if not seed_runs:
            continue
        for c in conds:
            seed_metrics = []
            for s_idx, d in enumerate(seed_runs):
                if c not in d or ref_cond not in d:
                    continue
                ref_sub = d[ref_cond]["sub_df"]
                langs = ref_sub["lang"].to_numpy()
                cal = ref_sub["calib"].astype(str).to_numpy() == "1"
                en_cal = (langs == "en") & cal
                held = ~cal
                if not en_cal.any():
                    en_cal = langs == "en"
                    held = np.ones(len(ref_sub), dtype=bool)
                tau_sw = float(np.nanquantile(d[ref_cond]["swp"][en_cal].ravel(), 0.99))
                tau_s5 = float(np.nanquantile(d[ref_cond]["sh5"][en_cal].ravel(), 0.99))
                dc = d[c]
                m, _, _ = clip_metrics(
                    dc["pos"], dc["swp"], dc["sh3"], dc["sh5"], dc["sub_df"]["lang"].to_numpy(),
                    en_cal, held, dc["pos_off"], dc["sh3_off"], dc["sh5_off"],
                    tau_swap_override=tau_sw, tau_sh5_override=tau_s5,
                )
                seed_metrics.append(m)
                sr = dict(m)
                sr["dataset"] = dataset; sr["arm"] = arm; sr["seed"] = s_idx; sr["cond"] = c
                seed_rows.append(sr)
            if not seed_metrics:
                continue
            sdf = pd.DataFrame(seed_metrics)
            agg = sdf.mean(numeric_only=True).to_dict()
            for col in ("mfrr_swap_1pct", "mfrr_sh5_1pct", "frr_swap_pooled", "frr_sh5_pooled"):
                if col in sdf.columns and len(sdf) > 1:
                    agg[f"{col}_std"] = float(sdf[col].std(ddof=1))
                    agg[f"{col}_min"] = float(sdf[col].min())
                    agg[f"{col}_max"] = float(sdf[col].max())
            agg["n_seeds"] = len(sdf)
            agg["dataset"] = dataset
            agg["arm"] = arm
            agg["cond"] = c
            rows.append(agg)
    return pd.DataFrame(rows), pd.DataFrame(seed_rows)


def paired_speaker_bootstrap(
    cand_runs: list[dict],
    ref_runs: list[dict],
    dataset: str,
    conds: tuple[str, ...],
    n_boot: int = 1000,
) -> pd.DataFrame:
    """B=1,000 speaker-clustered paired bootstrap CIs on matched-FAR and clean-calibrated metrics."""
    c_run = cand_runs[0]
    sub = c_run["v_null"]["sub_df"]
    langs = sub["lang"].to_numpy()
    cal = sub["calib"].astype(str).to_numpy() == "1"
    en_cal = (langs == "en") & cal
    held_idx = np.where(~cal)[0]
    spks = sub["speaker_id"].iloc[held_idx].to_numpy()
    uniq_spks = np.unique(spks)
    spk_rows = {s: np.where(spks == s)[0] for s in uniq_spks}

    def eval_fn(run, cond, rows_rel, full_sub, tau_sw, tau_s5):
        dc = run[cond]
        g_idx = held_idx[rows_rel]
        lg_g = full_sub["lang"].to_numpy()[g_idx]
        m_en = g_idx[lg_g == "en"]
        swp_en = dc["swp"][m_en].ravel() if len(m_en) > 0 else dc["swp"][g_idx].ravel()
        mtau_sw1 = float(np.nanquantile(swp_en, 0.99)) if np.isfinite(swp_en).any() else float("nan")
        mtau_s51 = float(np.nanquantile(dc["sh5"][g_idx].ravel(), 0.99))
        out = {
            "frr_swap_pooled": float(np.nanmean(dc["pos"][g_idx] < tau_sw) * 100.0),
            "frr_sh5_pooled": float(np.nanmean(dc["pos"][g_idx] < tau_s5) * 100.0),
            "mfrr_swap_1pct": float(np.nanmean(dc["pos"][g_idx] < mtau_sw1) * 100.0),
            "mfrr_sh5_1pct": float(np.nanmean(dc["pos"][g_idx] < mtau_s51) * 100.0),
            "msh5_fa_at_1pct_swap": float(np.nanmean(dc["sh5"][g_idx].ravel() >= mtau_sw1) * 100.0),
            "sh5_fa_at_swap": float(np.nanmean(dc["sh5"][g_idx].ravel() >= tau_sw) * 100.0),
            "auc_sh5": fast_auc(dc["pos"][g_idx], dc["sh5"][g_idx].ravel()),
            "auc_swap": fast_auc(dc["pos"][g_idx], dc["swp"][g_idx].ravel()),
        }
        for lg in ("hi", "ja", "es", "pt"):
            m_lg = g_idx[lg_g == lg]
            if len(m_lg) > 0:
                out[f"frr_swap_{lg}"] = float(np.nanmean(dc["pos"][m_lg] < tau_sw) * 100.0)
                out[f"frr_sh5_{lg}"] = float(np.nanmean(dc["pos"][m_lg] < tau_s5) * 100.0)
                out[f"mfrr_swap_1pct_{lg}"] = float(np.nanmean(dc["pos"][m_lg] < mtau_sw1) * 100.0)
                out[f"mfrr_sh5_1pct_{lg}"] = float(np.nanmean(dc["pos"][m_lg] < mtau_s51) * 100.0)
        return out

    def avg_run(runs):
        out = {}
        for cond in conds:
            if cond not in runs[0]:
                continue
            out[cond] = {
                k: np.nanmean([r[cond][k] for r in runs if cond in r], axis=0)
                for k in ("pos", "swp", "sh3", "sh5")
            }
            out[cond]["sub_df"] = runs[0][cond]["sub_df"]
        return out

    C = avg_run(cand_runs)
    R = avg_run(ref_runs)
    if "v_null" not in C or "v_null" not in R:
        return pd.DataFrame()
    tau_c_sw = float(np.nanquantile(C["v_null"]["swp"][en_cal].ravel(), 0.99))
    tau_c_s5 = float(np.nanquantile(C["v_null"]["sh5"][en_cal].ravel(), 0.99))
    tau_r_sw = float(np.nanquantile(R["v_null"]["swp"][en_cal].ravel(), 0.99))
    tau_r_s5 = float(np.nanquantile(R["v_null"]["sh5"][en_cal].ravel(), 0.99))

    rng = np.random.default_rng(12345)
    boot_spks = [rng.choice(uniq_spks, size=len(uniq_spks), replace=True) for _ in range(n_boot)]

    ci_rows = []
    for cond in conds:
        if cond not in C or cond not in R:
            continue
        all_rel = np.arange(len(held_idx))
        mc = eval_fn(C, cond, all_rel, sub, tau_c_sw, tau_c_s5)
        mr = eval_fn(R, cond, all_rel, sub, tau_r_sw, tau_r_s5)
        diffs = {k: [] for k in mc}
        for bs in boot_spks:
            sel = np.concatenate([spk_rows[s] for s in bs])
            bc = eval_fn(C, cond, sel, sub, tau_c_sw, tau_c_s5)
            br = eval_fn(R, cond, sel, sub, tau_r_sw, tau_r_s5)
            for k in mc:
                if np.isfinite(bc[k]) and np.isfinite(br[k]):
                    diffs[k].append(bc[k] - br[k])
        for k in mc:
            arr = np.array(diffs[k], dtype=np.float64)
            if len(arr) == 0:
                continue
            ci_rows.append(dict(
                dataset=dataset, cond=cond, metric=k,
                val_cand=mc[k], val_ref=mr[k], diff=mc[k] - mr[k],
                ci_lo=float(np.nanquantile(arr, 0.025)), ci_hi=float(np.nanquantile(arr, 0.975)),
            ))
    return pd.DataFrame(ci_rows)


def latency_benchmark(ckpts: list[tuple[str, Path]], sw_root: str, dev: str) -> pd.DataFrame:
    """Measure trainable parameters, head+adapter latency ms/clip, throughput, and peak VRAM."""
    rows = []
    T = 100
    mv = torch.randn(1, T, 768, device=dev)
    vt = torch.randn(1, T, 512, device=dev)
    mm = torch.randn(1, T, 1024, device=dev)
    for nm, p in ckpts:
        if not p.exists():
            continue
        m, cfg = load_ckpt_model(p, dev, sw_root)
        is_ft = cfg.get("finetune_mvsr", False)
        n_train = sum(x.numel() for x in m.parameters() if x.requires_grad)
        n_total = sum(x.numel() for x in m.parameters())
        with torch.no_grad():
            for _ in range(10):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda" and is_ft)):
                    zv = m.encode_v(None if is_ft else mv, vt if cfg["use_vtp"] else None, vt if is_ft else None)
                    za = m.encode_a(mm)
                    _ = m.score_cost_volume(zv, za)
            if dev == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(80):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda" and is_ft)):
                    zv = m.encode_v(None if is_ft else mv, vt if cfg["use_vtp"] else None, vt if is_ft else None)
                    za = m.encode_a(mm)
                    _ = m.score_cost_volume(zv, za)
            if dev == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 80.0
            vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if dev == "cuda" else 0.0
        rows.append(dict(
            tier=nm, device=dev, trainable_params=n_train, total_params=n_total,
            ms_per_clip=round(dt * 1000.0, 3), clips_per_sec=round(1.0 / dt, 1), peak_vram_mb=round(vram, 1),
        ))
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def save_clip_scores(arm_runs: dict, ds_name: str, out_dir: Path):
    """Per-clip scores for re-analysis off the cluster: one CSV per arm, rows = seed x condition x clip.
    Wrong-speaker scores are kept for English clips only (they set the thresholds)."""
    for arm, runs in arm_runs.items():
        rows = []
        for seed, run in enumerate(runs):
            for cond, d in run.items():
                sd = d["sub_df"]
                en = sd["lang"].to_numpy() == "en"
                for i, r in enumerate(sd.itertuples()):
                    rows.append(dict(
                        uid=r.uid, speaker_id=r.speaker_id, lang=r.lang, calib=getattr(r, "calib", ""), cond=cond, seed=seed,
                        pos=d["pos"][i], sh5m=d["sh5"][i, 0], sh5p=d["sh5"][i, 1], sh3m=d["sh3"][i, 0], sh3p=d["sh3"][i, 1],
                        pos_off=d["pos_off"][i],
                        lag_mean=d["lag_mean"][i] if "lag_mean" in d else np.nan,
                        lag_peak=d["lag_peak"][i] if "lag_peak" in d else np.nan,
                        swp=";".join(f"{x:.4f}" for x in d["swp"][i] if np.isfinite(x)) if en[i] else "",
                    ))
        if rows:
            pd.DataFrame(rows).round(4).to_csv(out_dir / f"clip_scores_{ds_name}_{arm}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--phase", required=True, choices=["dev", "holdout"])
    ap.add_argument("--flagship", default="ArticSync-ACV-FT", help="Candidate arm for paired bootstrap CIs & permuted control on holdout")
    ap.add_argument("--out", default="")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=0, help="CPU parallel workers (0 = auto: 8 on CPU, 1 on CUDA)")
    ap.add_argument("--datasets", default="vb2_b1,zeroshot_6lang", help="Holdout sets to score (comma-separated)")
    ap.add_argument("--skip_extras", action="store_true", help="Holdout: skip bilingual, LatentSync, permuted and latency blocks")
    ap.add_argument("--refs", default="", help="Holdout: comma-separated reference arms for paired CIs (default: the standard list)")
    ap.add_argument("--save_clip_scores", action="store_true", help="write per-clip scores for every arm (clip_scores_*.csv)")
    ap.add_argument("--arms", default="", help="Comma-separated subset of trained arms to score (default: all in ARMS)")
    ap.add_argument("--conds", default="", help="Score only these video conditions (comma-separated; default: all)")
    args = ap.parse_args()
    keep_conds = lambda cs: tuple(c for c in cs if not args.conds or c in args.conds.split(","))

    wdir = Path(args.work)
    sw_root = str(wdir / "software")
    ckpt_dir = wdir / "articsync_v3/checkpoints"
    out_dir = Path(args.out) if args.out else (wdir / f"articsync_v3/results_{args.phase}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    workers = args.workers if args.workers > 0 else (8 if dev == "cpu" else 1)

    from train import ARMS
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()] or list(ARMS.keys())
    has_ft_ckpts = any((ckpt_dir / f"{a}_s{s}.pt").exists() for a in arm_names if ARMS.get(a, {}).get("finetune_mvsr") for s in (0, 1, 2))
    # Arms may use an English speech encoder or the Synchformer-style head: read each arm's config from its checkpoint.
    arm_cfgs = {}
    for a in arm_names:
        b = a.partition("@")[0]  # NAME@MODE = checkpoint NAME scored with readout MODE
        cps = [ckpt_dir / f"{b}_s{s}.pt" for s in (0, 1, 2) if (ckpt_dir / f"{b}_s{s}.pt").exists()]
        if cps:
            arm_cfgs[a] = torch.load(cps[0], map_location="cpu")["cfg"]
    alt_keys = sorted({c.get("speech", "mms") for c in arm_cfgs.values()} - {"mms"})
    need_raw = any(c.get("arch") in ("sfhead", "snhead") for c in arm_cfgs.values())
    alt_for = lambda ds: {k: wdir / "articsync_v3/feats_speech" / k / ds for k in alt_keys}
    sf_dir_for = lambda ds: (lambda tag: wdir / "articsync_v3/feats_sf" / tag / ds)
    print(f"[ARMS] {sorted(arm_cfgs)} English speech={alt_keys} raw={need_raw}", flush=True)

    if args.phase == "dev":
        datasets = [
            ("talkvid", wdir / "factorsync/manifests/eval_talkvid.csv", wdir / "factorsync/articsync_feats/talkvid",
             ("v_null", "v_fps8", "v_crf34", "v_crf40", "v_occ75")),
            ("vb2_dev", wdir / "factorsync/manifests/eval_vb2_dev.csv", wdir / "factorsync/articsync_feats/vb2_dev",
             ("v_null", "v_fps8", "v_crf34", "v_occ75")),
            # dev with wrong audio from the same speaker's other clips, and from the clip's own distant moments
            ("vb2_dev_ss", wdir / "factorsync/manifests/eval_vb2_dev.csv", wdir / "factorsync/articsync_feats/vb2_dev", ("v_null",)),
            ("vb2_dev_self", wdir / "factorsync/manifests/eval_vb2_dev.csv", wdir / "factorsync/articsync_feats/vb2_dev", ("v_null",)),
        ]
        if os.environ.get("DEV_SETS"):
            datasets = [d for d in datasets if d[0] in os.environ["DEV_SETS"].split(",")]
        all_lbs, all_seeds = [], []
        for ds_name, man_p, fdir, conds in datasets:
            conds = keep_conds(conds)
            df = pd.read_csv(man_p, dtype=str)
            feat_ds = ds_name.removesuffix("_ss").removesuffix("_self")
            if ds_name.endswith("_self"):
                df["donors"] = "@self"
            if ds_name.endswith("_ss"):
                df["donors"] = same_speaker_donors(df)
                df = df[df["donors"] != ""].reset_index(drop=True)
                print(f"[SAME-SPEAKER DONORS {ds_name}] {len(df)} clips, {(df['lang'] == 'en').sum()} English", flush=True)
            if feat_ds == "vb2_dev":
                assert_no_split_b2(df["speaker_id"].unique(), "dev_vb2")
            t_load = time.time()
            cache, arm_runs = eval_grouped(arm_names, arm_cfgs, ckpt_dir, df, fdir, conds, dev, sw_root, workers,
                                           dict(need_raw_vtp=has_ft_ckpts, alt_speech=alt_for(feat_ds), need_raw=need_raw), sf_dir_for(feat_ds))
            print(f"[PRELOAD {ds_name}] {len(cache['sub_df'])} clips loaded in {time.time()-t_load:.1f}s (workers={workers}, dev={dev})", flush=True)
            t_ev = time.time()
            print(f"[EVAL {ds_name}] evaluated {sum(len(v) for v in arm_runs.values())} checkpoints in {time.time()-t_ev:.1f}s", flush=True)

            cca_p = ckpt_dir / "ArticSync-CCA.npz"
            if cca_p.exists():
                arm_runs["ArticSync-CCA"] = [eval_cca_feature_dir(dict(np.load(cca_p)), df, fdir, conds, cache=cache)]

            sdir = wdir / "syncjudge/csv"
            lagj_runs = [load_baseline_arrays([sdir / f"lagj_no_lagnet_s{s}_{ds_name}.csv"], df, conds, "conf_loc2", off_sign=1.0)
                         for s in (0, 1, 2) if (sdir / f"lagj_no_lagnet_s{s}_{ds_name}.csv").exists()]
            if lagj_runs:
                arm_runs["lagj_no_lagnet"] = lagj_runs

            for jname, scol, osign in [
                ("synchformer_as_p0", "coherence", 1.0),
                ("synchformer_lrs3_p0", "coherence", 1.0),
                ("avh_base_en", "conf_loc2", -1.0),
                ("delta_cos", "conf_loc2", -1.0),
                ("stock_syncnet", "conf_loc2", -1.0),
            ]:
                p = sdir / f"{jname.replace('_p0','')}_{ds_name}.csv"
                if p.exists():
                    arm_runs[jname] = [load_baseline_arrays([p], df, conds, scol, off_sign=osign)]

            lb, s_df = summarize_dataset(ds_name, arm_runs, conds)
            all_lbs.append(lb)
            all_seeds.append(s_df)
            if args.save_clip_scores:
                save_clip_scores(arm_runs, ds_name, out_dir)

        full_lb = pd.concat(all_lbs, ignore_index=True)
        full_lb.to_csv(out_dir / "leaderboard_dev.csv", index=False)
        pd.concat(all_seeds, ignore_index=True).to_csv(out_dir / "per_seed_dev.csv", index=False)

        for ds in ("talkvid", "vb2_dev"):
            sub = full_lb[(full_lb["dataset"] == ds) & (full_lb["cond"] == "v_null")].sort_values("mfrr_sh5_1pct")
            cols = [c for c in ("arm", "mfrr_swap_1pct", "mfrr_sh5_1pct", "msh5_fa_at_1pct_swap", "mfrr_swap_1pct_hi", "mfrr_swap_1pct_ja", "mfrr_sh5_1pct_ja", "auc_swap", "auc_sh5", "off_rel_acc1", "off_rel_mae_ms") if c in sub.columns]
            print(f"\n=== DEV v_null MATCHED-FAR ({ds}) ===", flush=True)
            print(sub[cols].round(3).to_string(index=False), flush=True)

            nonclean = full_lb[(full_lb["dataset"] == ds) & (full_lb["cond"] != "v_null")]
            if not nonclean.empty:
                mean_deg = nonclean.groupby("arm", as_index=False).mean(numeric_only=True).sort_values("mfrr_swap_1pct")
                cols_d = [c for c in ("arm", "mfrr_swap_1pct", "mfrr_sh5_1pct", "msh5_fa_at_1pct_swap", "auc_swap", "auc_sh5", "off_rel_acc1") if c in mean_deg.columns]
                print(f"\n=== DEV MEAN-DEGRADED MATCHED-FAR ({ds}) ===", flush=True)
                print(mean_deg[cols_d].round(3).to_string(index=False), flush=True)
        return

    # CONFIRMATORY HOLDOUT PHASE (strictly zero Split-B2!)
    man_dir = wdir / "articsync_v3/manifests"
    feat_root = wdir / "articsync_v3/feats"
    bdir = wdir / "articsync_v3/baseline_csv"

    holdout_sets = [
        ("vb2_b1", man_dir / "test_vb2_split_b1.csv", feat_root / "vb2_b1", ("v_null", "v_fps8", "v_crf34", "v_occ75")),
        # Split-B1 with same-speaker donors: wrong audio from the speaker's own other clips (identity-shortcut control)
        ("vb2_b1_ss", man_dir / "test_vb2_split_b1.csv", feat_root / "vb2_b1", ("v_null",)),
        ("zeroshot_6lang", man_dir / "test_zeroshot_6lang.csv", feat_root / "zeroshot_6lang", ("v_null", "v_fps8", "v_occ75")),
        ("zeroshot_6lang_ss", man_dir / "test_zeroshot_6lang.csv", feat_root / "zeroshot_6lang", ("v_null",)),
        # wrong audio = the clip's own audio from a distant moment (every clip, every language)
        ("vb2_b1_self", man_dir / "test_vb2_split_b1.csv", feat_root / "vb2_b1", ("v_null",)),
        ("zeroshot_6lang_self", man_dir / "test_zeroshot_6lang.csv", feat_root / "zeroshot_6lang", ("v_null",)),
        # same speaker in two languages; thresholds come from Split-B1 at analysis time (clip_scores)
        ("bilingual_b1", man_dir / "test_bilingual_b1.csv", feat_root / "bilingual_b1", ("v_null", "v_occ75")),
        ("bilingual_a", man_dir / "test_bilingual_a.csv", feat_root / "bilingual_a", ("v_null", "v_occ75")),
    ]
    all_lbs, all_seeds, all_cis = [], [], []
    vb2_b1_taus = {}

    wanted = set(args.datasets.split(","))
    holdout_sets = [h for h in holdout_sets if h[0] in wanted]
    tag = "_".join(h[0] for h in holdout_sets)
    for ds_name, man_p, fdir, conds in holdout_sets:
        conds = keep_conds(conds)
        df = pd.read_csv(man_p, dtype=str)
        feat_ds = ds_name.removesuffix("_ss").removesuffix("_self")
        if ds_name.endswith("_self"):
            df["donors"] = "@self"
        if ds_name.endswith("_ss"):
            df["donors"] = same_speaker_donors(df)
            n0 = len(df)
            df = df[df["donors"] != ""].reset_index(drop=True)
            print(f"[SAME-SPEAKER DONORS {ds_name}] kept {len(df)}/{n0} clips, {df['speaker_id'].nunique()} speakers, "
                  f"{(df['lang'] == 'en').sum()} English", flush=True)
        if ds_name in ("vb2_b1", "vb2_b1_ss", "vb2_b1_self", "bilingual_b1", "bilingual_a"):
            assert_no_split_b2(df["speaker_id"].unique(), f"holdout_{ds_name}")
        t_load = time.time()
        cache, arm_runs = eval_grouped(arm_names, arm_cfgs, ckpt_dir, df, fdir, conds, dev, sw_root, workers,
                                       dict(need_raw_vtp=has_ft_ckpts, alt_speech=alt_for(feat_ds), need_raw=need_raw), sf_dir_for(feat_ds))
        print(f"[PRELOAD {ds_name}] {len(cache['sub_df'])} clips loaded in {time.time()-t_load:.1f}s", flush=True)
        cca_p = ckpt_dir / "ArticSync-CCA.npz"
        if cca_p.exists():
            arm_runs["ArticSync-CCA"] = [eval_cca_feature_dir(dict(np.load(cca_p)), df, fdir, conds, cache=cache)]

        for jname, fn_pat, scol, osign in [
            ("stock_syncnet", f"stock_syncnet_{ds_name}_s*.csv", "shift_aware", 1.0),
            ("delta_cos", f"delta_cos_{ds_name}_s*.csv", "shift_aware", 1.0),
            ("avh_base_en", f"avh_base_en_{ds_name}_s*.csv", "shift_aware", 1.0),
            ("synchformer_as_p0", f"synchformer_as_{ds_name}_s*.csv", "p_zero", -1.0),
            ("synchformer_lrs3_p0", f"synchformer_lrs3_{ds_name}_s*.csv", "p_zero", -1.0),
        ]:
            csvs = sorted(bdir.glob(fn_pat))
            if csvs:
                # Align baselines to the clips our models could score (clips without features are dropped for every judge).
                arm_runs[jname] = [load_baseline_arrays(csvs, cache["sub_df"], conds, scol, off_sign=osign)]

        if ds_name == "vb2_b1":
            for k_arm, rlist in arm_runs.items():
                if rlist and "v_null" in rlist[0]:
                    sd0 = rlist[0]["v_null"]["sub_df"]
                    enc = (sd0["lang"].to_numpy() == "en") & (sd0["calib"].astype(str).to_numpy() == "1")
                    tsw = np.mean([np.nanquantile(r["v_null"]["swp"][enc].ravel(), 0.99) for r in rlist])
                    ts5 = np.mean([np.nanquantile(r["v_null"]["sh5"][enc].ravel(), 0.99) for r in rlist])
                    vb2_b1_taus[k_arm] = (float(tsw), float(ts5))

        lb, s_df = summarize_dataset(ds_name, arm_runs, conds)
        all_lbs.append(lb)
        all_seeds.append(s_df)
        if args.save_clip_scores:
            save_clip_scores(arm_runs, ds_name, out_dir)
        lb.to_csv(out_dir / f"leaderboard_holdout_{ds_name}.csv", index=False)
        s_df.to_csv(out_dir / f"per_seed_holdout_{ds_name}.csv", index=False)
        print(f"[SAVED] leaderboard_holdout_{ds_name}.csv", flush=True)

        cand = args.flagship if args.flagship in arm_runs else "ArticSync-ACV-Lite"
        refs = (
            "avh_base_en", "synchformer_as_p0", "delta_cos", "stock_syncnet",
            "ArticSync-CCA", "BiEncoder-1D", "ArticSync-ACV-Lite", "ArticSync-ACV",
            "ArticSync-ACV-NoDeconv", "ArticSync-ACV-NoPeakPool",
            "ArticSync-ACV-NoNullHead", "ArticSync-ACV-NoAug", "ArticSync-ACV-ENJA",
            "BiEncoder-1D-NoVTP", "BiEncoder-1D-VTPOnly",
        )
        if args.refs:
            refs = tuple(r.strip() for r in args.refs.split(",") if r.strip())
        for ref_nm in refs:
            if ref_nm == cand:
                continue
            if cand in arm_runs and ref_nm in arm_runs and arm_runs[cand] and arm_runs[ref_nm]:
                try:
                    ci = paired_speaker_bootstrap(arm_runs[cand], arm_runs[ref_nm], ds_name, conds, n_boot=args.n_boot)
                except Exception as e:  # one bad pairing must not lose the rest
                    print(f"[CI FAIL] {ds_name} {cand} vs {ref_nm}: {e}", flush=True)
                    continue
                if not ci.empty:
                    ci["cand"] = cand
                    ci["ref"] = ref_nm
                    all_cis.append(ci)
                    pd.concat(all_cis, ignore_index=True).to_csv(out_dir / f"paired_ci_holdout_{tag}.partial.csv", index=False)

    if all_cis:
        pd.concat(all_cis, ignore_index=True).to_csv(out_dir / f"paired_ci_holdout_{tag}.csv", index=False)
    if args.skip_extras:
        print(f"HOLDOUT EVALUATION COMPLETE ({tag}) -> {out_dir}", flush=True)
        return

    # Bilingual within-speaker causal analysis on test_bilingual_b1
    bil_df = pd.read_csv(man_dir / "test_bilingual_b1.csv", dtype=str)
    assert_no_split_b2(bil_df["speaker_id"].unique(), "holdout_bilingual")
    bil_rows, bil_arms = [], {}
    for aname in ("ArticSync-ACV-FT", "ArticSync-ACV", "ArticSync-ACV-EN", "ArticSync-ACV-ENJA", "ArticSync-ACV-Lite", "BiEncoder-1D"):
        runs = []
        for s in (0, 1, 2):
            cp = ckpt_dir / f"{aname}_s{s}.pt"
            if cp.exists():
                m, cfg = load_ckpt_model(cp, dev, sw_root)
                runs.append(eval_articsync_feature_dir(m, cfg, bil_df, feat_root / "bilingual_b1", ("v_null",), dev))
                del m
                if dev == "cuda":
                    torch.cuda.empty_cache()
        if runs:
            bil_arms[aname] = runs
    for jname, fn_pat, scol in [
        ("stock_syncnet", "stock_syncnet_bilingual_b1_s*.csv", "shift_aware"),
        ("delta_cos", "delta_cos_bilingual_b1_s*.csv", "shift_aware"),
        ("avh_base_en", "avh_base_en_bilingual_b1_s*.csv", "shift_aware"),
        ("synchformer_as_p0", "synchformer_as_bilingual_b1_s*.csv", "p_zero"),
    ]:
        csvs = sorted(bdir.glob(fn_pat))
        if csvs:
            bil_arms[jname] = [load_baseline_arrays(csvs, bil_df, ("v_null",), scol, off_sign=1.0)]

    for arm, runs in bil_arms.items():
        if not runs or arm not in vb2_b1_taus:
            continue
        tsw, ts5 = vb2_b1_taus[arm]
        sub = runs[0]["v_null"]["sub_df"]
        pos = np.nanmean([r["v_null"]["pos"] for r in runs], axis=0)
        sub_s = sub.assign(pos=pos, fail_sw=(pos < tsw).astype(float) * 100.0, fail_s5=(pos < ts5).astype(float) * 100.0)
        for nonen in ("hi", "ja", "ko", "zh"):
            deltas_sw, deltas_s5, n_spk = [], [], 0
            for spk, g in sub_s.groupby("speaker_id"):
                lgs = set(g["lang"])
                if "en" in lgs and nonen in lgs:
                    n_spk += 1
                    deltas_sw.append(g[g["lang"] == nonen]["fail_sw"].mean() - g[g["lang"] == "en"]["fail_sw"].mean())
                    deltas_s5.append(g[g["lang"] == nonen]["fail_s5"].mean() - g[g["lang"] == "en"]["fail_s5"].mean())
            if n_spk > 0:
                bil_rows.append(dict(
                    arm=arm, pair=f"{nonen}_vs_en", n_speakers=n_spk,
                    delta_frr_swap_pp=float(np.mean(deltas_sw)),
                    delta_frr_sh5_pp=float(np.mean(deltas_s5)),
                ))
    if bil_rows:  # empty when the Split-B1 thresholds were not computed in this run
        pd.DataFrame(bil_rows).to_csv(out_dir / "bilingual_within_speaker.csv", index=False)

    # Real vs LatentSync 1.6 dubbed benchmark
    ls_man_p = man_dir / "test_latentsync_b1.csv"
    if ls_man_p.exists() and (feat_root / "latentsync_b1").is_dir() and any((feat_root / "latentsync_b1").glob("*.npz")):
        ls_df = pd.read_csv(ls_man_p, dtype=str)
        assert_no_split_b2(ls_df["speaker_id"].unique(), "holdout_latentsync")
        ls_df["donors"] = ""
        ls_rows = []
        for aname in ("ArticSync-ACV-FT", "ArticSync-ACV", "ArticSync-ACV-NoAug", "ArticSync-ACV-EN", "ArticSync-ACV-ENJA", "ArticSync-ACV-Lite", "BiEncoder-1D"):
            sc_list, is_real = [], None
            for s in (0, 1, 2):
                cp = ckpt_dir / f"{aname}_s{s}.pt"
                if cp.exists():
                    m, cfg = load_ckpt_model(cp, dev, sw_root)
                    d = eval_articsync_feature_dir(m, cfg, ls_df, feat_root / "latentsync_b1", ("v_null",), dev)
                    del m
                    if dev == "cuda":
                        torch.cuda.empty_cache()
                    if "v_null" in d:
                        sc_list.append(d["v_null"]["pos"])
                        # clips without features are dropped, so take labels from the scored subset
                        is_real = d["v_null"]["sub_df"]["label"].to_numpy() == "real"
            if sc_list:
                scores = np.nanmean(sc_list, axis=0)
                ok = np.isfinite(scores)
                auroc = fast_auc(scores[ok & is_real], scores[ok & (~is_real)])
                ls_rows.append(dict(
                    arm=aname, n_real=int((ok & is_real).sum()), n_fake=int((ok & (~is_real)).sum()),
                    auroc_real_vs_fake=auroc, mean_real=float(np.nanmean(scores[ok & is_real])),
                    mean_fake=float(np.nanmean(scores[ok & (~is_real)])),
                ))
        for jname, scol in [("stock_syncnet", "shift_aware"), ("delta_cos", "shift_aware"), ("avh_base_en", "shift_aware"), ("synchformer_as_p0", "p_zero"), ("synchformer_lrs3_p0", "p_zero")]:
            base_nm = jname.replace("_p0", "")
            csvs = sorted(bdir.glob(f"{base_nm}_latentsync_b1_s*.csv"))
            if csvs:
                bd = load_baseline_arrays(csvs, ls_df, ("v_null",), scol)
                if "v_null" in bd:
                    scores = bd["v_null"]["pos"]
                    is_real = bd["v_null"]["sub_df"]["label"].to_numpy() == "real"
                    ok = np.isfinite(scores)
                    auroc = fast_auc(scores[ok & is_real], scores[ok & (~is_real)])
                    ls_rows.append(dict(
                        arm=jname, n_real=int((ok & is_real).sum()), n_fake=int((ok & (~is_real)).sum()),
                        auroc_real_vs_fake=auroc, mean_real=float(np.nanmean(scores[ok & is_real])),
                        mean_fake=float(np.nanmean(scores[ok & (~is_real)])),
                    ))
        pd.DataFrame(ls_rows).to_csv(out_dir / "latentsync_detection.csv", index=False)

    # Permuted language-label negative control on Split-B1
    df_b1 = pd.read_csv(man_dir / "test_vb2_split_b1.csv", dtype=str)
    ctrl_cp = ckpt_dir / f"{args.flagship}_s0.pt"
    if not ctrl_cp.exists():
        ctrl_cp = ckpt_dir / "ArticSync-ACV_s0.pt"
    if ctrl_cp.exists():
        m_f, cfg_f = load_ckpt_model(ctrl_cp, dev, sw_root)
        b1_s0 = eval_articsync_feature_dir(m_f, cfg_f, df_b1, feat_root / "vb2_b1", ("v_null", "v_occ75"), dev)
        del m_f
        sd_vn = b1_s0["v_null"]["sub_df"]
        en_c = (sd_vn["lang"].to_numpy() == "en") & (sd_vn["calib"].astype(str).to_numpy() == "1")
        held = sd_vn["calib"].astype(str).to_numpy() != "1"
        tsw = float(np.nanquantile(b1_s0["v_null"]["swp"][en_c].ravel(), 0.99))
        ts5 = float(np.nanquantile(b1_s0["v_null"]["sh5"][en_c].ravel(), 0.99))
        rng_p = np.random.default_rng(777)
        spk_lg = sd_vn.groupby("speaker_id")["lang"].first()
        spk2perm = dict(zip(spk_lg.index, rng_p.permutation(spk_lg.to_numpy())))
        perm_arr = sd_vn["speaker_id"].map(spk2perm).to_numpy()
        p_rows = []
        for cnd in ("v_null", "v_occ75"):
            sc = b1_s0[cnd]["pos"]
            for lg in sorted(spk_lg.unique()):
                msk = held & (perm_arr == lg)
                p_rows.append(dict(
                    cond=cnd, lang_perm=lg,
                    frr_swap_perm=float(np.nanmean(sc[msk] < tsw) * 100.0),
                    frr_sh5_perm=float(np.nanmean(sc[msk] < ts5) * 100.0),
                ))
        pd.DataFrame(p_rows).to_csv(out_dir / "permuted_b1.csv", index=False)

    lat_df = latency_benchmark([
        ("BiEncoder-1D", ckpt_dir / "BiEncoder-1D_s0.pt"),
        ("ArticSync-ACV-Lite", ckpt_dir / "ArticSync-ACV-Lite_s0.pt"),
        ("ArticSync-ACV", ckpt_dir / "ArticSync-ACV_s0.pt"),
        ("ArticSync-ACV-FT", ckpt_dir / "ArticSync-ACV-FT_s0.pt"),
    ], sw_root, dev)
    lat_df.to_csv(out_dir / "latency_tiers.csv", index=False)
    print(f"HOLDOUT EVALUATION COMPLETE -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
