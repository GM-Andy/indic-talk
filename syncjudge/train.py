"""Train LagJudge arms and seeds in one process (cached features are loaded once and shared).

python -m syncjudge.train --feat_dir FEAT/mt --manifest train_mt.csv --arms full,no_lagnet --seeds 0,1,2 --out RUNS

Per step, B clips (language-balanced when the arm trains on en+ja), one window of L=64 frames each, three pairs:
  pos   : own video, own audio                -> target "in sync", lags |d| <= 1 (native offsets)
  shift : own video, own audio moved k frames  -> target lags |d - k| <= 1, k in +-{3..8}
  swap  : own video, audio of another clip of the same language in the batch -> target "unrelated"
Loss = CE_pos + 0.5 CE_shift + CE_swap + 0.5 frame InfoNCE (each lip frame picks its audio frame among
the 31 lags and the same-time frames of other clips; the SyncNet offset task with cross-clip negatives).
Multi-positive CE: -log sum_{d in target} p_d. Early stopping on the speaker-disjoint val split (best val loss).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from syncjudge.model import NL, M, LagJudge, lag_map  # noqa: E402

L = 64
KS = np.array([-8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8])

# arm -> (encoders, mix, evnorm, lagnet, aug, data)
ARMS = {
    "full":        (("en", "ja"), True, True, True, True, "enja"),
    "enc_en":      (("en",), True, True, True, True, "enja"),
    "last_layer":  (("en", "ja"), False, True, True, True, "enja"),
    "no_evnorm":   (("en", "ja"), True, False, True, True, "enja"),
    "no_lagnet":   (("en", "ja"), True, True, False, True, "enja"),
    "no_aug":      (("en", "ja"), True, True, True, False, "enja"),
    "data_en2k":   (("en", "ja"), True, True, True, True, "en2k"),
    "data_enja2k": (("en", "ja"), True, True, True, True, "enja2k"),
    "plain_head":  (("en",), False, False, False, False, "en2k"),   # textbook: fine-tuned head on stock AV-HuBERT
}


class Data:
    def __init__(self, feat_dir, man):
        self.clips = []
        for r in man.itertuples():
            d = Path(feat_dir) / r.uid
            if not (d / "meta.json").exists():
                continue
            z = {}
            for enc in ("en", "ja"):
                for k in ("clean", "aug"):
                    z[f"v_{enc}_{k}"] = np.load(d / f"v_{enc}_{k}.npy")
                z[f"a_{enc}"] = np.load(d / f"a_{enc}_0.npy")
            T = min(x.shape[1] for x in z.values())
            if T < L + 6:
                continue
            self.clips.append(dict(uid=r.uid, lang=r.lang, spk=r.speaker_id, split=r.split, T=T, z=z))
        print(f"loaded {len(self.clips)} clips from {feat_dir}", flush=True)

    def subset(self, split, data, seed):
        c = [x for x in self.clips if x["split"] == split]
        if data == "enja":
            return c
        rng = np.random.default_rng(seed)
        if data == "en2k":
            c = [x for x in c if x["lang"] == "en"]
            return c if split == "val" else [c[i] for i in rng.permutation(len(c))[:2000]]
        en = [x for x in c if x["lang"] == "en"]; ja = [x for x in c if x["lang"] == "ja"]
        n = 100 if split == "val" else 1000
        return [en[i] for i in rng.permutation(len(en))[:n]] + [ja[i] for i in rng.permutation(len(ja))[:n]]


def make_batch(clips, rng, B, encs, aug, dev):
    by = {}
    for i, c in enumerate(clips):
        by.setdefault(c["lang"], []).append(i)
    langs = sorted(by)
    per = [B // len(langs)] * len(langs)
    per[0] += B - sum(per)
    idx = np.concatenate([rng.choice(by[l], size=n, replace=len(by[l]) < n) for l, n in zip(langs, per)])
    V, A, AS, ks = [], [], [], []
    for i in idx:
        c = clips[i]; T = c["T"]
        k = int(rng.choice(KS[np.abs(KS) <= T - L]))
        lo, hi = max(0, k), T - L + min(0, k)
        s = int(rng.integers(lo, hi + 1))
        ver = "aug" if (aug and rng.random() < 0.5) else "clean"
        V.append(np.stack([c["z"][f"v_{e}_{ver}"][:, s:s + L] for e in encs]))
        A.append(np.stack([c["z"][f"a_{e}"][:, s:s + L] for e in encs]))
        AS.append(np.stack([c["z"][f"a_{e}"][:, s - k:s - k + L] for e in encs]))
        ks.append(k)
    V, A, AS = (torch.from_numpy(np.stack(x)).to(dev).float() for x in (V, A, AS))
    # swap partner: next clip of the same language block (a cyclic roll inside each block)
    perm, o = [], 0
    for n in per:
        perm += list(np.roll(np.arange(o, o + n), 1)); o += n
    return V, A, AS, torch.tensor(ks, device=dev), torch.tensor(perm, device=dev)


def mp_ce(logits, mask):
    lp = torch.log_softmax(logits, -1)
    return -(torch.logsumexp(lp.masked_fill(~mask, -1e4), -1)).mean()


def loss_fn(model, V, A, AS, ks, perm):
    v, a = model.embed(V, A)
    as_ = model.sa(AS)
    B = v.shape[0]
    dev = v.device
    d = torch.arange(-M, M + 1, device=dev)
    lg_pos, C = model.logits_from(v, a)
    lg_sh, _ = model.logits_from(v, as_)
    lg_sw, _ = model.logits_from(v, a[perm])
    m_pos = torch.zeros(B, NL + 1, dtype=torch.bool, device=dev); m_pos[:, :NL] = (d.abs() <= 1)[None]
    m_sh = torch.zeros_like(m_pos); m_sh[:, :NL] = (d[None] - ks[:, None]).abs() <= 1
    m_sw = torch.zeros_like(m_pos); m_sw[:, NL] = True
    ce = mp_ce(lg_pos, m_pos) + 0.5 * mp_ce(lg_sh, m_sh) + mp_ce(lg_sw, m_sw)
    # frame InfoNCE on the pos embeddings
    T = v.shape[1]
    q = v[:, M:T - M]
    x = torch.einsum("btd,ctd->btc", q, a[:, M:T - M])
    eye = torch.eye(B, dtype=torch.bool, device=dev)[:, None, :].expand_as(x)
    fl = torch.cat([C, x.masked_fill(eye, -1e4)], -1) * 10.0
    tgt = torch.full(fl.shape[:2], M, dtype=torch.long, device=dev)
    aux = F.cross_entropy(fl.reshape(-1, fl.shape[-1]), tgt.reshape(-1))
    acc = ((lg_pos[:, :NL].argmax(-1) - M).abs() <= 1).float().mean()
    sw_ok = (lg_sw.argmax(-1) == NL).float().mean()
    return ce + 0.5 * aux, acc, sw_ok


def train_one(arm, seed, data, a, dev):
    encs, mix, evn, lagnet, aug, dsel = ARMS[arm]
    out = Path(a.out) / f"{arm}_s{seed}"
    if (out / "summary.json").exists():
        print("skip", out, flush=True); return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr, va = data.subset("train", dsel, seed), data.subset("val", dsel, seed)
    model = LagJudge(n_enc=len(encs), n_lay=4, mix=mix, evnorm=evn, lagnet=lagnet).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    scal = [model.scale, model.null]
    rest = [p for n, p in model.named_parameters() if n not in ("scale", "null")]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": 0.01}, {"params": scal, "weight_decay": 0.0}], lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 30 * a.lr], total_steps=a.steps, pct_start=0.05)
    vrng = np.random.default_rng(999)
    vb = [make_batch(va, vrng, a.bs, encs, False, dev) for _ in range(6)]
    best, log, t0, best_step = 1e9, [], time.time(), 0
    for step in range(1, a.steps + 1):
        model.train()
        loss, acc, sw = loss_fn(model, *make_batch(tr, rng, a.bs, encs, aug, dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if not torch.isfinite(loss):
            json.dump({"arm": arm, "seed": seed, "failed": f"diverged at {step}"}, open(out / "summary.json", "w")); return
        if step % 250 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                r = [loss_fn(model, *b) for b in vb]
            vl = float(np.mean([x[0].item() for x in r]))
            log.append(dict(step=step, loss=loss.item(), acc=acc.item(), swap_ok=sw.item(), val_loss=vl,
                            val_acc=float(np.mean([x[1].item() for x in r])), val_swap_ok=float(np.mean([x[2].item() for x in r])),
                            sec=round(time.time() - t0)))
            print(arm, seed, log[-1], flush=True)
            if vl < best:
                best, best_step = vl, step
                torch.save({"state": model.state_dict(), "cfg": model.cfg, "encs": encs, "arm": arm, "seed": seed, "step": step},
                           out / "model.pt")
    sd = torch.load(out / "model.pt", map_location="cpu")["state"]
    lw = {k: torch.softmax(sd[k], -1).tolist() for k in ("sv.w", "sa.w")}
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    json.dump(dict(arm=arm, seed=seed, n_train=len(tr), n_val=len(va), params=npar, best_val_loss=best, best_step=best_step,
                   minutes=round((time.time() - t0) / 60, 1), layer_weights=lw,
                   langs={l: sum(c["lang"] == l for c in tr) for l in ("en", "ja")}), open(out / "summary.json", "w"), indent=1)
    print("done", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--arms", default="full"); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    man = pd.read_csv(a.manifest, dtype=str).fillna("")
    data = Data(a.feat_dir, man)
    for arm in [x for x in a.arms.split(",") if x]:
        for seed in [int(s) for s in a.seeds.split(",") if s]:
            train_one(arm, seed, data, a, dev)
    print("DONE_TRAIN", flush=True)


if __name__ == "__main__":
    main()
