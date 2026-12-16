"""Label-free fix pilot: what a judge's decision head is allowed to see (ArticSync relfix/DESIGN.md).

A frozen pilot judge (trainlang sn or tf, trained on English only) gives per-frame video and audio embeddings. A small
transformer head (4 layers, width 256, trained from scratch on the judge's own English arm, same examples and typed
readouts as research/dmhead/dmhead.py: offset over 31 lags + accept) is trained once per input mode:

  tok     video and audio embedding tokens only (content pathway)
  toksim  tokens + each video token's cosine row over the 31 lags (the combined fix's head input)
  rel     the cosine band only: W rows x 31 lags (no content; relational input)
  relc    rel with the window's mean removed (invariant to an additive per-window shift)
  relz    rel standardised per window (mean and sd over the W x 31 band; invariant to any per-window affine map)

Hypothesis: the language gap of an English judge is (partly) a per-input affine change of its similarity structure;
rel/relz heads cannot read it, so their accept decision has a smaller gap with the same offset accuracy.
Uses no language labels and no non-English training clips.

--curves also writes scores_own.csv (the judge's own confidence, lag-curve peak minus median, for every
candidate) and, per eval clip, the judge's mean cosine at each lag for the aligned, first same-speaker and
own-rotation candidates (diagnostic of the affine hypothesis and the no-training prominence readout).
"""
import argparse, csv, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dmhead"))
from dmhead import M, W, embed_clip, make_batch, score_pair   # noqa: E402
from tfjudge import build                                     # noqa: E402

MODES = ("tok", "toksim", "rel", "relc", "relz")


def band(ev, ea):
    """Cosine of each video token with the 2M+1 audio tokens around it: [B, W, 2M+1]."""
    evn = F.normalize(ev.float(), dim=-1); ean = F.normalize(ea.float(), dim=-1)
    return torch.einsum("bid,bikd->bik", evn, ean.unfold(1, 2 * M + 1, 1).transpose(2, 3)[:, :W])


class RelHead(nn.Module):
    def __init__(self, mode, d_in, H=256, L=4):
        super().__init__()
        self.mode = mode
        content = mode in ("tok", "toksim")
        if content:
            self.inv = nn.Linear(d_in, H); self.ina = nn.Linear(d_in, H)
            self.pos_a = nn.Parameter(torch.randn(W + 2 * M, H) * 0.02)
        if mode != "tok":
            self.sim = nn.Linear(2 * M + 1, H)
        self.pos_v = nn.Parameter(torch.randn(W, H) * 0.02)
        self.query = nn.Parameter(torch.randn(1, 1, H) * 0.02)
        layer = nn.TransformerEncoderLayer(H, 4, 4 * H, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L)
        self.norm = nn.LayerNorm(H)
        self.off = nn.Linear(H, 2 * M + 1); self.acc = nn.Linear(H, 1)

    def forward(self, ev, ea):            # ev [B, W, d], ea [B, W + 2M, d]
        B = ev.shape[0]
        parts = []
        if self.mode != "tok":
            s = band(ev, ea)
            if self.mode == "relc":
                s = s - s.mean((1, 2), keepdim=True)
            elif self.mode == "relz":
                s = (s - s.mean((1, 2), keepdim=True)) / (s.std((1, 2), keepdim=True) + 1e-4)
        if self.mode in ("tok", "toksim"):
            tv = self.inv(ev.float()) + self.pos_v
            if self.mode == "toksim":
                tv = tv + self.sim(s)
            parts = [tv, self.ina(ea.float()) + self.pos_a]
        else:
            parts = [self.sim(s) + self.pos_v]
        x = torch.cat(parts + [self.query.expand(B, -1, -1)], 1)
        h = self.norm(self.enc(x)[:, -1])
        return self.off(h), self.acc(h).squeeze(-1)


@torch.no_grad()
def lag_curve(ev, ea_src, shift, roll=0):
    if roll:
        ea_src = torch.roll(ea_src, roll, 0)
    n = min(len(ev), len(ea_src))
    ts = torch.arange(M + max(0, -shift), n - M - max(0, shift))
    if len(ts) < 5:
        return None
    evn = F.normalize(ev.float(), dim=-1); ean = F.normalize(ea_src.float(), dim=-1)
    return [float((evn[ts] * ean[ts + shift + k]).sum(1).mean()) for k in range(-M, M + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True); ap.add_argument("--utts", required=True)
    ap.add_argument("--judge", required=True); ap.add_argument("--arm_list", required=True)
    ap.add_argument("--eval_utts", required=True, help="pilot dev, or wave 2 only under a committed preregistration")
    ap.add_argument("--out", required=True); ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stride", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--curves", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = "cuda"
    ck = torch.load(os.path.join(a.judge, "model.pt"), map_location=dev, weights_only=False)
    judge = build(ck["args"].get("arch", "syncnet"), ck["args"].get("head", "w2l")).to(dev)
    sd = ck["model"]; sd.setdefault("log_s", judge.log_s.data); sd.setdefault("b", judge.b.data)
    judge.load_state_dict(sd); judge.eval()
    rows = [r for f in a.utts.split(",") for r in csv.DictReader(open(f))]
    meta = {r["uid"]: r for r in rows}; spk_of = {r["uid"]: r["spk"] for r in rows}

    def load(uids):
        E = {}
        for u in uids[: a.limit or None]:
            p = os.path.join(a.crops, f"{u}.npz")
            if os.path.exists(p):
                z = np.load(p); e = embed_clip(judge, z["frames"], z["mel"], dev)
                if e is not None:
                    E[u] = e
        return E

    t0 = time.time()
    Eev = load([r["uid"] for r in csv.DictReader(open(a.eval_utts)) if r.get("role") == "eval"])
    Etr = load([u for u in open(a.arm_list).read().split() if u])
    print(f"embedded eval {len(Eev)} train {len(Etr)} in {time.time() - t0:.0f}s", flush=True)
    by_spk = {}
    for u in Etr:
        by_spk.setdefault(spk_of.get(u, u), []).append(u)
    keys = list(Etr); d_in = next(iter(Etr.values()))[0].shape[-1]
    by_spk_ev = {}
    for u in Eev:
        by_spk_ev.setdefault(spk_of[u], []).append(u)

    def cands(u):
        ev, ea = Eev[u]; r = meta[u]
        c = [("sync", ea, s, 0) for s in (0, -5, -3, 3, 5)]
        c += [("ss", Eev[o][1], 0, 0) for o in sorted(o for o in by_spk_ev[r["spk"]] if o != u)[:4]]
        return c + [("self", ea, 0, len(ev) // 2)]

    if a.curves:
        with open(os.path.join(a.out, "curves.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["uid", "spk", "lang", "cand"] + [f"l{k}" for k in range(-M, M + 1)])
            for u, (ev, ea) in Eev.items():
                seen_ss = False
                for c, src, s, rl in cands(u):
                    if (c == "sync" and s != 0) or (c == "ss" and seen_ss):
                        continue
                    seen_ss |= c == "ss"
                    cv = lag_curve(ev, src, s, rl)
                    if cv is not None:
                        w.writerow([u, meta[u]["spk"], meta[u]["lang"], c] + [f"{x:.5f}" for x in cv])

    if a.curves:
        with open(os.path.join(a.out, "scores_own.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["uid", "spk", "lang", "cand", "shift", "score", "offset"])
            for u, (ev, ea) in Eev.items():
                for c, src, s, rl in cands(u):
                    cv = lag_curve(ev, src, s, rl)
                    if cv is not None:
                        w.writerow([u, meta[u]["spk"], meta[u]["lang"], c, s, f"{max(cv) - float(np.median(cv)):.5f}",
                                    int(np.argmax(cv)) - M])

    summary = []
    for mode in a.modes.split(","):
        torch.manual_seed(a.seed); rng = random.Random(a.seed)
        head = RelHead(mode, d_in).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        log = open(os.path.join(a.out, f"train_{mode}.jsonl"), "w"); t1 = time.time()
        for step in range(a.steps):
            V, A, off, acc, ho = make_batch(Etr, keys, spk_of, by_spk, a.bs, rng, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, la = head(V, A)
            l_off = (F.cross_entropy(lo.float(), off, reduction="none") * ho).sum() / ho.sum().clamp(min=1)
            l_acc = F.binary_cross_entropy_with_logits(la.float(), acc)
            loss = l_off + l_acc
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step()
            if step % 200 == 0 or step == a.steps - 1:
                with torch.no_grad():
                    oa = ((lo.argmax(-1) - off).abs() <= 1).float().mul(ho).sum() / ho.sum().clamp(min=1)
                    aa = ((la > 0).float() == acc).float().mean()
                rec = dict(mode=mode, step=step, loss=float(loss), l_off=float(l_off), l_acc=float(l_acc), off_acc1=float(oa),
                           acc_acc=float(aa), s_per_step=(time.time() - t1) / (step + 1), mem_gb=torch.cuda.max_memory_allocated() / 1e9)
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        torch.save(head.state_dict(), os.path.join(a.out, f"head_{mode}.pt"))
        head.eval(); t2 = time.time()
        with open(os.path.join(a.out, f"scores_{mode}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["uid", "spk", "lang", "cand", "shift", "score", "offset"])
            for u in Eev:
                for c, src, s, rl in cands(u):
                    res = score_pair(head, Eev[u][0], src, s, a.stride, rl)
                    if res is not None:
                        w.writerow([u, meta[u]["spk"], meta[u]["lang"], c, s, f"{res[0]:.5f}", res[1]])
        summary.append(dict(mode=mode, train_s=round(t2 - t1), eval_s=round(time.time() - t2), final=rec))
        print(f"{mode} done train {t2 - t1:.0f}s eval {time.time() - t2:.0f}s", flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
