"""LRS3 test, VocaLiST / SyncNet offset protocol, for every head on the same frozen features.

Protocol (Chung and Zisserman 2016; VocaLiST, Kadandale et al. 2022; IC-SyncNet; PVSync): clips are in sync. For a
context of c video frames, every window of c frames whose audio context reaches +-15 frames is scored against the
audio at offsets -15..+15; the prediction is correct if the best offset is within +-1 frame of 0. Accuracy is the
mean over all windows of all clips, reported per c in {5, 7, 9, 11, 13, 15}.

A window is passed to a head as a 2*15 + c frame segment: the video outside the c centre frames is zeroed and the audio
is the segment itself. The dot-product head only reads the centre frames, and the PhaseSync curve sees the zeroed
video as absent, so both score exactly the c-frame window. Heads trained on Split-A; LRS3 is never trained or tuned on.
Synchformer-style heads (fixed 2 s input) cannot score a 5-15 frame window and are reported on their own protocol.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from articsync.features import delta_rms_f32  # noqa: E402

M = 15
CONTEXTS = (5, 7, 9, 11, 13, 15)


def load_clip(wdir: Path, cfg: dict, uid: str):
    a3 = wdir / "articsync_v3"
    feats = cfg.get("feats", "native")
    base = a3 / "feats/lrs3_test" if feats == "native" else a3 / "feats_sf" / feats / "lrs3_test"
    v = np.load(base / f"{uid}__v_null.npz")
    sp = cfg.get("speech", "mms")
    if sp == "mms" or feats != "native":
        a = np.load(base / f"{uid}__aud.npz")["mms_0"]
    else:
        a = np.load(a3 / "feats_speech" / sp / "lrs3_test" / f"{uid}__aud.npz")["sp_0"]
    mv = delta_rms_f32(v["mvsr"]) if "mvsr" in v else None
    return mv, delta_rms_f32(v["vtp"]), delta_rms_f32(a)


@torch.no_grad()
def clip_windows(model, cfg, mv, vt, a, dev):
    """Return {c: (n_correct, n_windows)} for one clip."""
    t_mv = torch.from_numpy(mv).to(dev)[None] if mv is not None and cfg.get("use_mvsr", True) else None
    t_vt = torch.from_numpy(vt).to(dev)[None]
    T = min(len(vt), len(a))
    zv = model.encode_v(mvsr=t_mv[:, :T] if t_mv is not None else None, vtp=t_vt[:, :T])[0]
    za = model.encode_a(torch.from_numpy(a[:T]).to(dev)[None])[0]
    out = {}
    for c in CONTEXTS:
        starts = list(range(M, T - M - c + 1))
        if not starts:
            out[c] = (0, 0)
            continue
        L = c + 2 * M
        zvs, zas = [], []
        for s in starts:
            seg_v = zv[s - M : s - M + L].clone()
            seg_v[:M] = 0
            seg_v[M + c :] = 0
            zvs.append(seg_v)
            zas.append(za[s - M : s - M + L])
        corr = 0
        for i in range(0, len(zvs), 512):
            res = model.score_cost_volume(torch.stack(zvs[i : i + 512]), torch.stack(zas[i : i + 512]))
            pred = res["logits_lag"].argmax(-1) - M
            corr += int((pred.abs() <= 1).sum())
        out[c] = (corr, len(starts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--ckpt_dir", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from evaluate import load_ckpt_model

    wdir = Path(args.work)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else wdir / "articsync_v3/checkpoints"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(wdir / "articsync_v3/manifests/test_lrs3.csv", dtype=str)
    from train import ARMS

    arms = []
    for a in (x.strip() for x in args.arms.split(",") if x.strip()):
        arms += [k for k in ARMS if k.startswith(a[:-1])] if a.endswith(("*", "+")) else [a]  # "+": prefix (queue env has no *)
    cfgs = {}
    for arm in arms:
        cps = [ckpt_dir / f"{arm}_s{s}.pt" for s in (0, 1, 2) if (ckpt_dir / f"{arm}_s{s}.pt").exists()]
        if cps:
            cfgs[arm] = torch.load(cps[0], map_location="cpu")["cfg"]

    def has_all(uid):
        for cfg in cfgs.values():
            if cfg.get("arch") == "sfhead":
                continue
            try:
                load_clip(wdir, cfg, uid)
            except FileNotFoundError:
                return False
        return True

    uids = [u for u in man["uid"] if has_all(u)]  # every arm is scored on the same clips
    print(f"clips with every arm's features: {len(uids)}/{len(man)}", flush=True)
    rows = []
    for arm in arms:
        for seed in (0, 1, 2):
            cp = ckpt_dir / f"{arm}_s{seed}.pt"
            if not cp.exists():
                continue
            model, cfg = load_ckpt_model(cp, dev, str(wdir / "software"))
            if cfg.get("arch") == "sfhead":
                print(f"[skip] {arm}: fixed 2 s input, not scorable on 5-15 frame windows", flush=True)
                break
            tot = {c: [0, 0] for c in CONTEXTS}
            n_clips = 0
            for uid in uids:
                mv, vt, a = load_clip(wdir, cfg, uid)
                n_clips += 1
                for c, (k, n) in clip_windows(model, cfg, mv, vt, a, dev).items():
                    tot[c][0] += k
                    tot[c][1] += n
            for c, (k, n) in tot.items():
                rows.append(dict(arm=arm, seed=seed, context=c, acc=100.0 * k / max(n, 1), windows=n, clips=n_clips))
            print(arm, seed, {c: round(100.0 * k / max(n, 1), 1) for c, (k, n) in tot.items()}, f"clips={n_clips}", flush=True)
    df = pd.DataFrame(rows)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "lrs3_vocalist_per_seed.csv", index=False)
    if len(df):
        df.groupby(["arm", "context"])["acc"].agg(["mean", "std", "count"]).round(2).reset_index().to_csv(
            Path(args.out) / "lrs3_vocalist.csv", index=False)


if __name__ == "__main__":
    main()
