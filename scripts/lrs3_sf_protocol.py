"""LRS3 offset classification on Synchformer's own protocol, for released Synchformer and for every head.

Protocol (Iashin et al., Synchformer, ICASSP 2024; code github.com/v-iashin/Synchformer): test clips are the 10%
video-level hold-out of LRS3 pretrain in `data/lrs3_test.txt` (5,966 clips). For each clip a fixed offset and video
start come from `data/fixed_offsets_lrs3/test_size21_crop5_min-2.00_max2.00.csv`: 21 classes from -2.0 s to +2.0 s in
0.2 s steps, a 4.8 s video crop (14 segments of 16 frames, stride 8). Reported: accuracy (exact class) and accuracy
within +-1 class. The paper reports 86.6 / 99.6 for the LRS3 checkpoint (random offsets, 2 iterations).

Modes
- manifest: rows of the fixed-offset csv whose mp4 exists under WORK/lrs3/sf (the mirror holds 89% of LRS3
  pretrain), written to articsync_v3/manifests/test_lrs3sf.csv. Coverage is printed and must be reported.
- released: the released Synchformer checkpoints with their own test transforms, including TemporalCropAndOffset
  driven by the fixed offsets. This is the reproduction check for our clip copies and readers.
- heads: every listed head on the cached frozen features of the same clips. A head has no 21-way classifier, so each
  candidate class c is scored as a pair: the 4.8 s video crop against audio moved by (offset - c); the prediction is
  the candidate with the highest sync log-odds. This is how a binary sync judge is used for offset search, and it
  gives the head the same 21 choices and the same crops as Synchformer.
Nothing here is trained or tuned on LRS3.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from articsync.features import FPS, SR, delta_rms_f32, read_video_frames_224, read_wav_float32  # noqa: E402

GRID = np.round(np.linspace(-2.0, 2.0, 21), 2)
CROP_F = 120  # 4.8 s at 25 fps: 14 segments of 16 frames with stride 8
OFFS_CSV = "software/Synchformer/data/fixed_offsets_lrs3/test_size21_crop5_min-2.00_max2.00.csv"


def cls_of(off: float) -> int:
    return int(np.argmin(np.abs(GRID - off)))


def build_manifest(wdir: Path) -> pd.DataFrame:
    offs = pd.read_csv(wdir / OFFS_CSV)
    root = wdir / "lrs3/sf"
    offs["mp4_path"] = [str(root / f"{p}.mp4") for p in offs["path"]]
    have = offs[[os.path.exists(p) for p in offs["mp4_path"]]].copy()
    rel = have["path"].str.replace(r"^pretrain/", "", regex=True)
    have["uid"] = "lrs3sf_" + rel.str.replace("/", "__", regex=False)
    have["speaker_id"] = "lrs3_" + rel.str.split("/").str[0]
    have["lang"] = "en"
    out = wdir / "articsync_v3/manifests/test_lrs3sf.csv"
    have[["uid", "mp4_path", "speaker_id", "lang", "path", "offset_sec", "vstart_sec"]].to_csv(out, index=False)
    print(f"coverage: {len(have)}/{len(offs)} clips, {have['speaker_id'].nunique()} videos -> {out}", flush=True)
    return have


def summarise(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    df = df.assign(exact=(df.pred == df.true).astype(float), within1=((df.pred - df.true).abs() <= 1).astype(float))
    g = df.groupby(keys).agg(acc=("exact", "mean"), acc_pm1=("within1", "mean"), clips=("exact", "size")).reset_index()
    g[["acc", "acc_pm1"]] *= 100.0
    return g.round(2)


@torch.no_grad()
def run_released(wdir: Path, man: pd.DataFrame, tags: list[str], out: Path):
    import torchvision
    from omegaconf import OmegaConf

    exps = {"sf_as": "24-01-04T16-39-21", "sf_lrs3": "23-12-23T18-33-57"}
    sy, ls = wdir / "software/Synchformer", wdir / "software/LatentSync"
    for p in (str(sy), str(ls), f"{sy}/model/modules/feat_extractors/visual"):
        if p not in sys.path:
            sys.path.insert(0, p)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for tag in tags:
        old = os.getcwd()
        os.chdir(ls)  # same import setup as scripts/eval_baselines.py
        from utils.utils import instantiate_from_config

        exp = exps[tag]
        cfg = OmegaConf.load(f"{sy}/logs/sync_models/{exp}/cfg-{exp}.yaml")
        for k in ("afeat_extractor", "vfeat_extractor"):
            cfg.model.params[k].params.ckpt_path = None
        cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
            ".modules.feature_selector.", ".sync_model.")
        m = instantiate_from_config(cfg.model)
        m.load_state_dict(torch.load(f"{sy}/logs/sync_models/{exp}/{exp}.pt", map_location="cpu", weights_only=False)["model"])
        os.chdir(old)
        m = m.to(dev).eval()
        tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
        half = bool(cfg.training.use_half_precision) and dev == "cuda"
        grid = np.round(np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls)), 2)
        assert np.allclose(grid, GRID), grid
        n_err = 0
        for i, r in enumerate(man.itertuples(), 1):
            try:
                fr = read_video_frames_224(Path(r.mp4_path), max_t=11 * FPS, face_crop_if_wide=False, mp_detector=None)
                wav = read_wav_float32(Path(r.mp4_path), wdir)[: 11 * SR]
                v = torch.from_numpy(fr[..., ::-1].copy()).permute(0, 3, 1, 2)
                item = tf(dict(video=v, audio=torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32)),
                               meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                               path=r.mp4_path, split="test",
                               targets={"offset_sec": float(r.offset_sec), "v_start_i_sec": float(r.vstart_sec)}))
                with torch.autocast("cuda", enabled=half):
                    vf = m.vproj(m.extract_vfeats(item["video"][None].to(dev).float(), False))
                    af = m.aproj(m.extract_afeats(item["audio"][None].to(dev), False))
                    B, S, tv, D = vf.shape
                    lg = m.transformer(vf.view(B, S * tv, D), af.view(B, -1, D))
                lg = lg[0] if isinstance(lg, tuple) else lg
                pred = int(lg.float().argmax(-1)[0])
                if i <= 3:
                    print(f"[{tag} check] {r.uid} offset={r.offset_sec} label={item['targets'].get('offset_label')} "
                          f"true={cls_of(float(r.offset_sec))} pred={pred} logits={tuple(lg.shape)}", flush=True)
                # the true class always comes from the fixed offset; offset_label is a float (seconds) unless the
                # transform's offset_type is "grid", so it is only used as a cross-check
                true = cls_of(float(r.offset_sec))
                rows.append(dict(model=f"synchformer_{tag}", seed=0, uid=r.uid, true=true, pred=pred))
            except Exception as exc:  # reported, never silently dropped
                n_err += 1
                if n_err <= 5:
                    print(f"[{tag} WARN] {r.uid}: {exc}", flush=True)
            if i % 500 == 0:
                print(f"{tag} {i}/{len(man)} errors={n_err}", flush=True)
        print(f"{tag}: scored {sum(1 for x in rows if x['model'] == f'synchformer_{tag}')}, errors {n_err}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "lrs3sf_released_clips.csv", index=False)
    s = summarise(df, ["model", "seed"])
    s.to_csv(out / "lrs3sf_released.csv", index=False)
    print(s.to_string(index=False), flush=True)


def load_feats(wdir: Path, cfg: dict, uid: str):
    a3 = wdir / "articsync_v3"
    feats = cfg.get("feats", "native")
    base = a3 / "feats/lrs3_sf" if feats == "native" else a3 / "feats_sf" / feats / "lrs3_sf"
    v = np.load(base / f"{uid}__v_null.npz")
    sp = cfg.get("speech", "mms")
    if sp == "mms" or feats != "native":
        a = np.load(base / f"{uid}__aud.npz")["mms_0"]
    else:
        a = np.load(a3 / "feats_speech" / sp / "lrs3_sf" / f"{uid}__aud.npz")["sp_0"]
    mv = delta_rms_f32(v["mvsr"]) if "mvsr" in v else None
    return mv, delta_rms_f32(v["vtp"]), delta_rms_f32(a)


@torch.no_grad()
def clip_pred(model, cfg, mv, vt, a, off: float, vstart: float, dev: str) -> int:
    t_mv = torch.from_numpy(mv).to(dev)[None] if mv is not None and cfg.get("use_mvsr", True) else None
    T = min(len(vt), len(a))
    zv = model.encode_v(mvsr=t_mv[:, :T] if t_mv is not None else None, vtp=torch.from_numpy(vt[:T]).to(dev)[None])[0]
    za = model.encode_a(torch.from_numpy(a[:T]).to(dev)[None])[0]
    s = int(round(vstart * FPS))
    s = max(0, min(s, T - CROP_F))
    zvs, zas = [], []
    for c in GRID:
        d = int(round((off - c) * FPS))  # audio displacement left after correcting by candidate c; 0 when c == off
        seg = torch.zeros((CROP_F,) + tuple(za.shape[1:]), device=za.device, dtype=za.dtype)
        lo, hi = s + d, s + d + CROP_F
        src_lo, src_hi = max(lo, 0), min(hi, T)
        if src_hi > src_lo:
            seg[src_lo - lo : src_hi - lo] = za[src_lo:src_hi]
        zvs.append(zv[s : s + CROP_F])
        zas.append(seg)
    res = model.score_cost_volume(torch.stack(zvs), torch.stack(zas))
    from articsync.model import bayesian_posterior_log_odds

    lo = bayesian_posterior_log_odds(res["logits_lag"].float(), res["logit_null"].float(), max_lag=model.max_lag,
                                     delta_in=2, delta_out=4)
    return int(lo.argmax())


def run_heads(wdir: Path, man: pd.DataFrame, arms_arg: str, ckpt_dir: Path, out: Path):
    from evaluate import load_ckpt_model
    from train import ARMS

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    arms = []
    for a in (x.strip() for x in arms_arg.split(",") if x.strip()):
        arms += [k for k in ARMS if k.startswith(a[:-1])] if a.endswith(("*", "+")) else [a]  # "+": prefix (queue env has no *)
    cfgs = {}
    for arm in arms:
        cps = [ckpt_dir / f"{arm}_s{s}.pt" for s in (0, 1, 2) if (ckpt_dir / f"{arm}_s{s}.pt").exists()]
        if cps:
            cfgs[arm] = torch.load(cps[0], map_location="cpu")["cfg"]
    cfgs = {k: c for k, c in cfgs.items() if c.get("arch") != "sfhead"}  # fixed 2 s input; released Synchformer covers it

    def has_all(uid):
        try:
            for c in cfgs.values():
                load_feats(wdir, c, uid)
        except FileNotFoundError:
            return False
        return True

    man = man[[has_all(u) for u in man["uid"]]]
    print(f"clips with every arm's features: {len(man)}", flush=True)
    man[["uid"]].to_csv(out / "lrs3sf_heads_clips_used.csv", index=False)
    rows = []
    for arm in cfgs:
        for seed in (0, 1, 2):
            cp = ckpt_dir / f"{arm}_s{seed}.pt"
            if not cp.exists():
                continue
            model, cfg = load_ckpt_model(cp, dev, str(wdir / "software"))
            for r in man.itertuples():
                mv, vt, a = load_feats(wdir, cfg, r.uid)
                rows.append(dict(model=arm, seed=seed, uid=r.uid, true=cls_of(float(r.offset_sec)),
                                 pred=clip_pred(model, cfg, mv, vt, a, float(r.offset_sec), float(r.vstart_sec), dev)))
            s = summarise(pd.DataFrame([x for x in rows if x["model"] == arm and x["seed"] == seed]), ["model", "seed"])
            print(s.to_string(index=False, header=False), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "lrs3sf_heads_clips.csv", index=False)
    per_seed = summarise(df, ["model", "seed"])
    per_seed.to_csv(out / "lrs3sf_heads_per_seed.csv", index=False)
    per_seed.groupby("model")[["acc", "acc_pm1"]].agg(["mean", "std", "count"]).round(2).to_csv(out / "lrs3sf_heads.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "/scratch/tanmay.mohan.ug24/indicsync_v2"))
    ap.add_argument("--mode", required=True, choices=["manifest", "released", "heads"])
    ap.add_argument("--tags", default="sf_lrs3,sf_as")
    ap.add_argument("--arms", default="")
    ap.add_argument("--ckpt_dir", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wdir, out = Path(args.work), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "manifest":
        build_manifest(wdir)
        return
    man = pd.read_csv(wdir / "articsync_v3/manifests/test_lrs3sf.csv", dtype={"offset_sec": float, "vstart_sec": float})
    if args.mode == "released":
        run_released(wdir, man, [t for t in args.tags.split(",") if t], out)
    else:
        run_heads(wdir, man, args.arms, Path(args.ckpt_dir) if args.ckpt_dir else wdir / "articsync_v3/checkpoints", out)


if __name__ == "__main__":
    main()
