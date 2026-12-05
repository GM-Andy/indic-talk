"""Smoke test (CPU, synthetic data, a few minutes) for the leak-free window arms.

Builds a throwaway WORK with a tiny Split-A manifest and random window banks for the three encoder sets, then:
 1. load_pools_win keeps only clips present in every bank;
 2. both samplers and both objectives (Synchformer's and ours) run forward and backward;
 3. a planted signal is learnable and needs both streams: audio window for offset k = the video window rolled
    by k frames (plus noise), so k can only be read by comparing audio with video. After training, own video
    must find k well above chance, another clip's video must fall to about chance (the leak test in miniature);
 4. eval_sfhead_win returns finite scores of the right shapes.
argv: scratch dir (made fresh).
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import train_sfhead as TS
from articsync.sfhead import MAX_LAG

base = Path(sys.argv[1])
shutil.rmtree(base, ignore_errors=True)
W, M = TS.WIN, MAX_LAG
rng = np.random.default_rng(0)
torch.manual_seed(0)
a3 = base / "articsync_v3"
(a3 / "manifests").mkdir(parents=True)
rows = [dict(uid=f"c{i}", lang=["en", "ja", "hi"][i % 3], speaker_id=f"spk{i}",
             split="val" if i % 10 == 0 else "train", cache_dir="vb2_train_a") for i in range(90)]
pd.DataFrame(rows).to_csv(a3 / "manifests/train_split_a.csv", index=False)


def bank(dv, da, ks, n, train=True):
    v = rng.normal(size=(n, W + 2 * M, 8)).astype(np.float32)  # 8 latent channels, longer than W for rolling
    Pv, Pa = PV[dv], PA[da]
    vw = v[:, M:M + W] @ Pv
    out = {f"a_{k}": (v[:, M - k:M - k + W] @ Pa + 0.3 * rng.normal(size=(n, W, da))).astype(np.float16) for k in ks}
    return vw.astype(np.float16), out


PV = {d: rng.normal(size=(8, d)).astype(np.float32) / 3 for d in (1280, 768)}
PA = {d: rng.normal(size=(8, d)).astype(np.float32) / 3 for d in (1024, 768)}
for r in rows:
    ks = [0] + sorted(rng.choice([k for k in range(-M, M + 1) if k], 6, replace=False).tolist())
    for enc in TS.WIN_COMMON:
        if enc != "ml" and r["uid"] == "c1":  # c1 missing from the Synchformer banks: must be dropped everywhere
            continue
        dv, da = (1280, 1024) if enc == "ml" else (768, 768)
        vw, aud = bank(dv, da, ks, 3)
        d = a3 / "feats_win" / enc / "vb2_train_a"
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{r['uid']}.npz", starts=np.arange(3), v_clean=vw, v_aug=vw, **aud)

pools = TS.load_pools_win(base, "ml")
n_all = sum(len(x) for p in pools.values() for x in p.values())
assert n_all == 89, n_all
print("1 ok: clips kept", n_all, flush=True)

for arm in ("SF-ML-Win", "SF-ML-Obj-Win", "SF-SFEnc-AS-Win"):
    cfg = dict(TS.SF_ARMS[arm])
    pl = TS.load_pools_win(base, cfg["winenc"]) if cfg["winenc"] != "ml" else pools
    head = TS.build_head(cfg)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    ours = cfg.get("obj") == "ours"
    sampler = TS.sample_batch_ours_win if ours else TS.sample_batch_win
    r = np.random.default_rng(1)
    steps = 400 if arm == "SF-ML-Win" else 30
    for st in range(steps):
        b = sampler(pl["train"], cfg["langs"], r, 32, "cpu")
        if ours:
            loss, _ = TS.loss_ours(head, *b)
        else:
            v, a, y = b
            loss = torch.nn.functional.cross_entropy(head(v, a), y)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"2 ok: {arm} trains, last loss {loss.item():.3f}", flush=True)
    if arm == "SF-ML-Win":
        head.eval()
        items = [c for lg in pl["train"].values() for c in lg]
        hit_own = hit_oth = tot = 0
        with torch.no_grad():
            for ci, c in enumerate(items[:60]):
                d = items[(ci + 7) % len(items)]
                for k in (x for x in c["a"] if x):
                    a = torch.from_numpy(c["a"][k][:1]).float()
                    for vv, acc in ((c["v_clean"][:1], "own"), (d["v_clean"][:1], "oth")):
                        p = int(head(torch.from_numpy(vv).float(), a)[0, : 2 * M + 1].argmax()) - M
                        ok = abs(p - k) <= 1
                        hit_own += ok and acc == "own"; hit_oth += ok and acc == "oth"
                    tot += 1
        own, oth = hit_own / tot, hit_oth / tot
        print(f"3 own video finds k (within 1): {own:.2f}; other clip's video: {oth:.2f}; chance ~{3 / (2 * M + 1):.2f}", flush=True)
        assert own > 0.5 and oth < 0.25, "planted signal not learned or found without the right video"
        print("3 ok", flush=True)
        trained = head

# 4: evaluation on window banks
import evaluate as EV
ds = "toyds"
ed = a3 / "feats_win" / "ml" / ds
ed.mkdir(parents=True)
ev_rows = []
for i in range(6):
    vw, aud = bank(1280, 1024, [0, -5, -3, 3, 5], 4)
    np.savez(ed / f"e{i}.npz", starts=np.arange(4), n_pad=np.array(0), T=np.array(200), v_v_null=vw, **aud)
    ev_rows.append(dict(uid=f"e{i}", lang="en", speaker_id=f"s{i}", donors=";".join(f"e{j}" for j in range(6) if j != i)))
EV._WIN.update(root=a3 / "feats_win", ds=ds)
res = EV.eval_sfhead_win(trained, dict(TS.SF_ARMS["SF-ML-Win"]), ("v_null",), "cpu", {"sub_df": pd.DataFrame(ev_rows)})
o = res["v_null"]
assert np.isfinite(o["pos"]).all() and np.isfinite(o["sh5"]).all() and np.isfinite(o["swp"][:, :5]).all() and np.isnan(o["swp"][:, 5:]).all()
print(f"4 ok: in-sync score mean {o['pos'].mean():.2f}, wrong-speaker mean {np.nanmean(o['swp']):.2f}, "
      f"offset error at +-5: {np.abs(o['sh5_off'] - np.array([-5, 5])).mean():.2f} frames", flush=True)
print("ALL SMOKE CHECKS PASSED", flush=True)
