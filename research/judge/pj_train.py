"""Train the predictive judge heads on frozen features of aligned training clips.

python pj_train.py --syncnet_dir EMB --mms_dir MMS --meta multitalk_train.csv --langs en \
    --target mms --lam_nce 1 --seed 0 --out RUN
Training clips: MultiTalk train tracks (speakers disjoint from every design clip). Files are matched
by stem (<uid>__t<k>); language from the uid prefix (mt_en_, mt_ja_ ...). 8% of speakers are held
out for validation (seeded), and early stopping uses validation loss only.
Writes RUN/model.pt (state, PCA, args), RUN/train_log.csv, RUN/summary.json.
"""
import argparse, csv, glob, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pj_lib import PJ, PCAW, losses, prep_stream, clip_state, curves  # noqa: E402

L = 40


def load_pairs(syn_dir, mms_dir, langs, target, clip_scale, meta):
    spk = {}
    if meta and os.path.exists(meta):
        for r in csv.DictReader(open(meta)):
            spk[r["uid"]] = r["speaker_id"]
    clips = []
    for f in sorted(glob.glob(os.path.join(syn_dir, "*.npz"))):
        key = os.path.basename(f)[:-4]
        lang = key.split("_")[1] if key.startswith("mt_") else "?"
        if lang not in langs:
            continue
        g = os.path.join(mms_dir, key + ".npz")
        if target == "mms" and not os.path.exists(g):
            continue
        s = np.load(f)
        v, a = s["v"], s["a"]
        y = np.load(g)["m"] if target == "mms" else a
        n = min(len(v), len(y))
        if n < L + 2:
            continue
        clips.append(dict(key=key, lang=lang, spk=spk.get(key.split("__")[0], key.split("__")[0]),
                          v=prep_stream(v[:n], clip_scale), y=prep_stream(y[:n], clip_scale, l2=(target != "mms"))))
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syncnet_dir", required=True); ap.add_argument("--mms_dir", default="")
    ap.add_argument("--meta", default=""); ap.add_argument("--langs", default="en")
    ap.add_argument("--target", default="mms", choices=["mms", "syncnet_a"])
    ap.add_argument("--lam_nce", type=float, default=1.0); ap.add_argument("--clip_scale", type=int, default=1)
    ap.add_argument("--dy", type=int, default=128); ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min_clips", type=int, default=50)
    ap.add_argument("--max_per_lang", type=int, default=0, help="subsample training clips per language (seeded), 0 = all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    langs = a.langs.split(",")
    clips = load_pairs(a.syncnet_dir, a.mms_dir, langs, a.target, bool(a.clip_scale), a.meta)
    spks = sorted({c["spk"] for c in clips})
    val_spk = set(np.random.default_rng(1234).choice(spks, max(2, int(0.08 * len(spks))), replace=False))
    tr = [c for c in clips if c["spk"] not in val_spk]; va = [c for c in clips if c["spk"] in val_spk]
    if a.max_per_lang:
        sub = []
        for l in langs:
            cl = [c for c in tr if c["lang"] == l]
            idx = np.random.default_rng(100 + a.seed).permutation(len(cl))[: a.max_per_lang]
            sub += [cl[i] for i in sorted(idx)]
        tr = sub
    print(f"clips train {len(tr)} val {len(va)} | speakers {len(spks)} | langs {langs} | device {dev}", flush=True)
    if len(tr) < a.min_clips:
        print("too few training clips", file=sys.stderr); sys.exit(2)
    pca_y = PCAW(a.dy).fit(np.concatenate([c["y"] for c in tr]), seed=a.seed)
    pca_u = PCAW(128).fit(np.concatenate([c["v"] for c in tr]), seed=a.seed)
    print(f"PCA explained: target {pca_y.explained:.3f}, lips {pca_u.explained:.3f}", flush=True)
    for c in clips:
        c["yy"] = pca_y(c["y"]); c["u"] = pca_u(c["v"])
    model = PJ(dv=tr[0]["v"].shape[1], dy=a.dy, du=128, h=a.h).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    by_lang = {l: [c for c in tr if c["lang"] == l] for l in langs}
    by_lang = {l: v for l, v in by_lang.items() if v}

    def batch(pool, bs, rng):
        xs, ys, us = [], [], []
        for _ in range(bs):
            lp = pool if isinstance(pool, list) else pool[list(pool)[rng.integers(len(pool))]]
            c = lp[rng.integers(len(lp))]
            s = rng.integers(0, len(c["v"]) - L + 1)
            xs.append(c["v"][s:s + L]); ys.append(c["yy"][s:s + L]); us.append(c["u"][s:s + L])
        f = lambda z: torch.from_numpy(np.stack(z)).float().to(dev)
        return f(xs), f(ys), f(us)

    @torch.no_grad()
    def validate():
        model.eval(); vr = np.random.default_rng(0); agg = {}
        for _ in range(8):
            out = losses(model, *batch(va, 64, vr), lam_nce=a.lam_nce)
            for k, v in out.items():
                agg[k] = agg.get(k, 0) + float(v) / 8
        # quick sync check: own audio vs another val clip's audio, A and G at offset 0
        sa = sg = n = 0
        for i, c in enumerate(va[:200]):
            o = va[(i + 7) % len(va)]
            if o["spk"] == c["spk"]:
                continue
            st = clip_state(model, torch.from_numpy(c["v"]).float().to(dev), torch.from_numpy(c["u"]).float().to(dev))
            A1, G1 = curves(model, st, torch.from_numpy(c["yy"]).float().to(dev), [0])
            A2, G2 = curves(model, st, torch.from_numpy(o["yy"]).float().to(dev), [0])
            sa += A1[0] > A2[0]; sg += G1[0] > G2[0]; n += 1
        model.train()
        agg["val_pair_acc_A"] = sa / max(n, 1); agg["val_pair_acc_G"] = sg / max(n, 1)
        return agg

    log = open(os.path.join(a.out, "train_log.csv"), "w", newline=""); w = None
    best, t0 = 1e9, time.time()
    model.train()
    for step in range(1, a.steps + 1):
        out = losses(model, *batch(by_lang, a.bs, rng), lam_nce=a.lam_nce)
        opt.zero_grad(set_to_none=True); out["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if not torch.isfinite(out["total"]):
            print("diverged at step", step, file=sys.stderr); sys.exit(3)
        if step % 250 == 0 or step == a.steps:
            v = validate()
            row = {"step": step, "sec": round(time.time() - t0, 1), **{f"tr_{k}": round(float(x), 5) for k, x in out.items()},
                   **{f"va_{k}": round(float(x), 5) for k, x in v.items()}}
            if w is None:
                w = csv.DictWriter(log, fieldnames=list(row)); w.writeheader()
            w.writerow(row); log.flush()
            print(row, flush=True)
            if v["total"] < best:
                best = v["total"]
                torch.save({"state": model.state_dict(), "pca_y": pca_y.state(), "pca_u": pca_u.state(),
                            "args": vars(a), "step": step}, os.path.join(a.out, "model.pt"))
    json.dump({"best_val_total": best, "params": nparam, "train_clips": len(tr), "val_clips": len(va),
               "langs": langs, "args": vars(a), "minutes": round((time.time() - t0) / 60, 1)},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("done; params", nparam, "best val", best, flush=True)


if __name__ == "__main__":
    main()
