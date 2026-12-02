"""Train Synchformer's synchronisation head (articsync/sfhead.py) on frozen features, strictly on Split-A.

Same training clips, language-balanced batches, pixel augmentation (half the samples use lip features from
augmented frames) and seeds as scripts/train.py; the head and its objective are Synchformer's: offset
classification over -15..+15 frames with cross-entropy, offsets drawn uniformly, no wrong-speaker pairs.
The checkpoint kept is the one with the lowest validation loss (Split-A val clips).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_split_a_only
from articsync.sfhead import MAX_LAG, SyncTransformerHead

WIN = 50

# lips: "both" = MultiVSR (768) + VTP front end (512), as ArticSync; "vtp" = English-trained VTP front end only.
SF_ARMS = {
    "SF-ML": dict(arch="sfhead", lips="both", speech="mms"),
    "SF-AllEN": dict(arch="sfhead", lips="vtp", speech="w2v2en"),
    "SF-AllEN-HuBERT": dict(arch="sfhead", lips="vtp", speech="hubert_en"),
    "SF-SFEnc-LRS3": dict(arch="sfhead", lips="vtp", speech="mms", feats="sf_lrs3", dim_vtp=768, dim_a=768),
    "SF-SFEnc-AS": dict(arch="sfhead", lips="vtp", speech="mms", feats="sf_as", dim_vtp=768, dim_a=768),
}
for _name, _c in SF_ARMS.items():
    _c.update(langs=("en", "ja", "hi"), use_vtp=True, use_mvsr=_c["lips"] == "both", win=WIN, max_lag=MAX_LAG)
DIM_A = 1024


def lip_dim(cfg: dict) -> int:
    return cfg.get("dim_vtp", 512) + (768 if cfg["use_mvsr"] else 0)


def load_pools(wdir: Path, lips: str, speech: str, feats: str = "native") -> dict:
    a3 = wdir / "articsync_v3"
    df = pd.read_csv(a3 / "manifests/train_split_a.csv", dtype=str)
    assert_split_a_only(df["speaker_id"].unique(), "train_split_a")
    pools = {"train": {"en": [], "ja": [], "hi": []}, "val": {"en": [], "ja": [], "hi": []}}
    miss = 0
    for r in df.itertuples():
        cdir = (wdir / "factorsync/articsync_feats/mt") if r.cache_dir == "mt" else (a3 / "feats" / r.cache_dir)
        if feats != "native":
            cdir = a3 / "feats_sf" / feats / r.cache_dir
        fp = cdir / f"{r.uid}.npz"
        if not fp.exists() or r.lang not in pools["train"]:
            continue
        z = dict(np.load(fp))
        if feats != "native":
            z["mvsr_clean"] = z["vtp_clean"]  # frame count only (lips="vtp")
        if speech == "mms":
            a = z["mms"]
        else:
            sp_p = a3 / "feats_speech" / speech / r.cache_dir / f"{r.uid}.npz"
            if not sp_p.exists():
                miss += 1
                continue
            a = np.load(sp_p)["sp"]
        T = min(len(z["mvsr_clean"]), len(z["vtp_clean"]), len(a))
        if T < 60:  # same minimum as scripts/train.py (WIN_L + 4)
            continue

        def lip(kind):
            parts = ([z[f"mvsr_{kind}"][:T]] if lips == "both" else []) + [z[f"vtp_{kind}"][:T]]
            return np.concatenate(parts, axis=1).astype(np.float16)

        pools["val" if r.split == "val" else "train"][r.lang].append(
            dict(T=T, v_clean=lip("clean"), v_aug=lip("aug"), a=a[:T].astype(np.float16)))
    print(f"[pools lips={lips} speech={speech}] train={ {k: len(v) for k, v in pools['train'].items()} } "
          f"val={ {k: len(v) for k, v in pools['val'].items()} } missing speech={miss}", flush=True)
    return pools


def sample_batch(pool: dict, langs, rng: np.random.Generator, bs: int, dev: str, aug: bool = True):
    per = [bs // len(langs)] * len(langs)
    for i in range(bs - sum(per)):
        per[i] += 1
    vs, as_, ys = [], [], []
    for lg, n in zip(langs, per):
        items = pool[lg]
        for idx in rng.integers(0, len(items), size=n):
            c = items[idx]
            T = c["T"]
            kmax = min(MAX_LAG, T - WIN)
            k = int(rng.integers(-kmax, kmax + 1))
            s = int(rng.integers(max(0, k), T - WIN + min(0, k) + 1))
            src = c["v_aug"] if (aug and rng.random() < 0.5) else c["v_clean"]
            vs.append(src[s : s + WIN])
            as_.append(c["a"][s - k : s - k + WIN])  # audio delayed by k frames, as shift_audio_f32(+k)
            ys.append(k + MAX_LAG)
    to = lambda x: torch.from_numpy(np.stack(x)).to(dev).float()
    return to(vs), to(as_), torch.tensor(ys, device=dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--out", default="")
    ap.add_argument("--arm", required=True, choices=sorted(SF_ARMS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--tag", default="", help="suffix for the checkpoint name (learning-rate search on dev)")
    args = ap.parse_args()

    wdir = Path(args.work)
    out_dir = Path(args.out) if args.out else (wdir / "articsync_v3/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(SF_ARMS[args.arm], lr=args.lr, steps=args.steps, bs=args.bs)
    pools = load_pools(wdir, cfg["lips"], cfg["speech"], cfg.get("feats", "native"))
    name = args.arm + args.tag

    for seed in (int(s) for s in args.seeds.split(",")):
        ckpt_p = out_dir / f"{name}_s{seed}.pt"
        if ckpt_p.exists():
            print(f"[SKIP] {ckpt_p.name} exists", flush=True)
            continue
        torch.manual_seed(seed)
        rng_tr, rng_va = np.random.default_rng(1000 + seed), np.random.default_rng(9999)
        head = SyncTransformerHead(lip_dim(cfg), cfg.get("dim_a", DIM_A), win=WIN).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: min(1.0, (st + 1) / args.warmup) * 0.5 * (1 + np.cos(np.pi * min(st, args.steps) / args.steps)))
        val_batches = [sample_batch(pools["val"], cfg["langs"], rng_va, 64, dev) for _ in range(12)]
        best, best_sd, t0 = 1e9, None, time.time()
        for step in range(1, args.steps + 1):
            head.train()
            v, a, y = sample_batch(pools["train"], cfg["langs"], rng_tr, args.bs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                loss = F.cross_entropy(head(v, a).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)  # Synchformer max_clip_norm
            opt.step()
            sched.step()
            if step % 300 == 0 or step == args.steps:
                head.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    vl, acc = [], []
                    for vv, va, vy in val_batches:
                        lg = head(vv, va).float()
                        vl.append(F.cross_entropy(lg, vy).item())
                        acc.append(((lg.argmax(-1) - vy).abs() <= 1).float().mean().item())
                vl_m = float(np.mean(vl))
                print(f"  [{name} s{seed}] step {step} train {loss.item():.3f} val {vl_m:.3f} "
                      f"acc+-1 {np.mean(acc):.3f} ({time.time()-t0:.0f}s)", flush=True)
                if vl_m < best:
                    best, best_sd = vl_m, {k: t.detach().cpu().clone() for k, t in head.state_dict().items()}
        torch.save({"state": best_sd, "cfg": cfg, "best_val": best, "arm": name, "seed": seed}, ckpt_p)
        print(f"  [{name} s{seed}] best_val={best:.4f} saved {ckpt_p.name}", flush=True)


if __name__ == "__main__":
    main()
