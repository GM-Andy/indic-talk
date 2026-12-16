"""Decision-model head on a frozen pilot sync judge (ArticSync fix/DM_HEAD.md, fix/PREREG_GATE.md gate set 2).

A frozen judge (trainlang sn or tf) gives per-frame video and audio embeddings. A head reads W video tokens and
W + 30 audio tokens (audio offsets -15..+15 around the window) and a query token, and returns two typed readouts
from the query position: offset choice over 31 lags and accept (in sync within 1 frame, same audio source).

  --body jev     Qwen-Audio-3.1-Jev-Tiny language backbone, pretrained (decision fine-tuned) weights
  --body rand    the same backbone shape, randomly initialised (control for size)
  --body none    no backbone: the judge's own score (cosine curve) is the readout (evaluation only)

Training examples, per batch: 40% aligned within 1 frame (accept), 30% shifted 2..15 frames (reject, offset known),
30% wrong audio: same speaker's other clip, or the clip's own audio from >= 30 frames away (reject, no offset).
Evaluation (--eval): per clip, windows every STRIDE frames; accept logit and offset log-probs averaged over windows.
Candidates per clip: aligned, audio shifted by -5,-3,+3,+5 frames, up to 4 same-speaker other clips, own rotation.
"""
import argparse, csv, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sync import MEL_PER_FRAME
from tfjudge import build

M = 15            # max lag
W = 16            # video tokens per window


@torch.no_grad()
def embed_clip(judge, frames, mel, dev):
    v = torch.from_numpy(frames).to(dev)
    a = torch.from_numpy(mel.T.astype(np.float32)).to(dev)
    nf = len(v); last = min(nf - judge.t_v, int(math.floor((len(a) - judge.t_a) / MEL_PER_FRAME)))
    if last < W + 2 * M + 2:
        return None
    allt = torch.arange(0, last + 1, device=dev)
    vx = v[allt[:, None] + torch.arange(judge.t_v, device=dev)].permute(0, 1, 4, 2, 3).flatten(1, 2).float().div_(255)
    ms = torch.floor(allt.float() * MEL_PER_FRAME).long()
    ax = a[ms[:, None] + torch.arange(judge.t_a, device=dev)].transpose(1, 2).unsqueeze(1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ev = torch.cat([judge.embed_v(x) for x in vx.split(512)]).float()
        ea = torch.cat([judge.embed_a(x) for x in ax.split(512)]).float()
    return ev.half(), ea.half()


class Head(nn.Module):
    def __init__(self, body, jev_dir, d_in=512, sim=False):
        super().__init__()
        from transformers import AutoModel
        jev = AutoModel.from_pretrained(jev_dir, trust_remote_code=True, dtype=torch.bfloat16)
        lm = jev.language_model
        if body in ("rand", "randfrozen"):
            lm = type(lm)(lm.config).to(torch.bfloat16)     # post_init gives the library's own initialisation
        self.lm = lm.requires_grad_(body not in ("jevfrozen", "randfrozen"))   # the released model loads frozen; jevfrozen keeps it so
        H = lm.config.hidden_size
        self.inv = nn.Linear(d_in, H); self.ina = nn.Linear(d_in, H)
        self.pos_v = nn.Parameter(torch.randn(W, H) * 0.02)
        self.pos_a = nn.Parameter(torch.randn(W + 2 * M, H) * 0.02)
        self.query = nn.Parameter(torch.randn(1, 1, H) * 0.02)
        self.off = nn.Linear(H, 2 * M + 1); self.acc = nn.Linear(H, 1)
        # sim: each video token also gets the judge's own cosine similarities to the 2M+1 audio tokens around it,
        # so the readouts start from the judge's evidence instead of rediscovering it (the accept loss otherwise
        # sits at chance for thousands of steps and some seeds never leave it)
        self.sim = nn.Linear(2 * M + 1, H) if sim else None

    def forward(self, ev, ea):            # ev [B, W, d], ea [B, W + 2M, d]
        B = ev.shape[0]
        tv = self.inv(ev) + self.pos_v
        if self.sim is not None:
            ean = F.normalize(ea.float(), dim=-1); evn = F.normalize(ev.float(), dim=-1)
            sim = torch.einsum("bid,bikd->bik", evn, ean.unfold(1, 2 * M + 1, 1).transpose(2, 3)[:, :W])
            tv = tv + self.sim(sim.to(tv.dtype))
        x = torch.cat([tv, self.ina(ea) + self.pos_a, self.query.expand(B, -1, -1)], 1)
        h = self.lm(inputs_embeds=x.to(torch.bfloat16)).last_hidden_state[:, -1].float()
        return self.off(h), self.acc(h).squeeze(-1)


def windows(ev, ea, t, src_ea, shift):
    """Video tokens t..t+W-1; audio tokens from src_ea at t+shift-M .. t+shift+W-1+M."""
    a0 = t + shift - M
    return ev[t:t + W], src_ea[a0:a0 + W + 2 * M]


def make_batch(E, keys, spk_of, by_spk, B, rng, dev, p_wrong=0.3):
    V, A, off, acc, has_off = [], [], [], [], []
    for _ in range(B):
        k = keys[rng.randrange(len(keys))]
        ev, ea = E[k]; n = len(ev)
        r = rng.random()
        p_acc = (1 - p_wrong) * 4 / 7
        if r < 1 - p_wrong:
            s = rng.randint(-1, 1) if r < p_acc else rng.choice([-1, 1]) * rng.randint(2, M)
            lo, hi = max(0, M - s), n - W - M - max(0, s)
            if hi <= lo:
                s, lo, hi = 0, M, n - W - M
            t = rng.randrange(lo, hi)
            v, a = windows(ev, ea, t, ea, s)
            # target: the lag at which audio matches video; audio token j aligns with video when j = M - s
            V.append(v); A.append(a); off.append(M - s); acc.append(1.0 if abs(s) <= 1 else 0.0); has_off.append(1.0)
        else:
            others = [o for o in by_spk.get(spk_of[k], []) if o != k and o in E]
            t = rng.randrange(M, n - W - M)
            if others and rng.random() < 0.67:
                o = others[rng.randrange(len(others))]; ea2 = E[o][1]
                t2 = rng.randrange(0, len(ea2) - W - 2 * M)
                a = ea2[t2:t2 + W + 2 * M]
            else:
                rot = rng.randint(30, n - 30) if n > 60 else n // 2
                a = torch.roll(ea, rot, 0)[t - M:t + W + M]
            V.append(ev[t:t + W]); A.append(a); off.append(0); acc.append(0.0); has_off.append(0.0)
    f = lambda xs: torch.stack(xs).to(dev).float()
    return f(V), f(A), torch.tensor(off, device=dev), torch.tensor(acc, device=dev), torch.tensor(has_off, device=dev)


@torch.no_grad()
def score_pair(head, ev, ea_src, shift, stride, roll=0):
    """Mean accept logit and summed offset log-probs over windows; ea_src may be another clip (shift=0)."""
    if roll:
        ea_src = torch.roll(ea_src, roll, 0)
    n = min(len(ev), len(ea_src))
    ts = list(range(M + max(0, -shift), n - W - M - max(0, shift), stride))
    if not ts:
        return None
    V = torch.stack([ev[t:t + W] for t in ts]).float()
    A = torch.stack([ea_src[t + shift - M:t + shift - M + W + 2 * M] for t in ts]).float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lo, la = head(V, A)
    lp = F.log_softmax(lo.float(), -1).sum(0)
    return float(la.float().mean()), int(lp.argmax()) - M


def judge_curve_score(ev, ea_src, shift, roll=0):
    """The judge's own readout: SyncNet confidence (median - min distance over lags), offset at min."""
    if roll:
        ea_src = torch.roll(ea_src, roll, 0)
    n = min(len(ev), len(ea_src))
    ts = torch.arange(M + max(0, -shift), n - M - max(0, shift))
    if len(ts) < 5:
        return None
    d = torch.stack([(1 - (ev[ts].float() * ea_src[ts + shift + k].float()).sum(1)).mean() for k in range(-M, M + 1)])
    return float(d.median() - d.min()), int(d.argmin()) - M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True); ap.add_argument("--utts", required=True, help="one or more utts.csv, comma-separated")
    ap.add_argument("--judge", required=True, help="pilot run dir with model.pt (frozen)")
    ap.add_argument("--arm_list", default="", help="training clips (the judge's own arm)")
    ap.add_argument("--jev", required=True); ap.add_argument("--body", default="jev", choices=["jev", "jevfrozen", "rand", "randfrozen", "none"])
    ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--lr_new", type=float, default=1e-3)
    ap.add_argument("--eval_role", default="eval"); ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--p_wrong", type=float, default=0.3, help="share of wrong-audio examples per batch; the rest split 4:3 aligned:shifted")
    ap.add_argument("--load_head", default="", help="head.pt of a trained head: skip training, only score --eval_utts")
    ap.add_argument("--sim", type=int, default=0, help="1: add the judge's cosine-similarity curve to each video token")
    ap.add_argument("--emb_dir", default="", help="precomputed per-frame embeddings <uid>.npz (ev, ea) from any judge, "
                    "e.g. ls_judge.py export; replaces --judge and --crops")
    ap.add_argument("--eval_utts", required=True, help="utts.csv whose eval rows are scored (pilot dev; wave 2 only with --load_head)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); dev = "cuda"
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    if not a.emb_dir:
        ck = torch.load(os.path.join(a.judge, "model.pt"), map_location=dev, weights_only=False)
        judge = build(ck["args"].get("arch", "syncnet"), ck["args"].get("head", "w2l")).to(dev)
        sd = ck["model"]; sd.setdefault("log_s", judge.log_s.data); sd.setdefault("b", judge.b.data)
        judge.load_state_dict(sd); judge.eval()
    rows = [r for f in a.utts.split(",") for r in csv.DictReader(open(f))]
    meta = {r["uid"]: r for r in rows}
    spk_of = {r["uid"]: r["spk"] for r in rows}

    def load(uids):
        E = {}
        for u in uids[: a.limit or None]:
            if a.emb_dir:
                p = os.path.join(a.emb_dir, f"{u}.npz")
                if os.path.exists(p):
                    z = np.load(p)
                    if len(z["ev"]) >= W + 2 * M + 2:
                        E[u] = (torch.from_numpy(z["ev"]).to(dev), torch.from_numpy(z["ea"]).to(dev))
                continue
            p = os.path.join(a.crops, f"{u}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p); e = embed_clip(judge, z["frames"], z["mel"], dev)
            if e is not None:
                E[u] = e
        return E

    t0 = time.time()
    ev_uids = [r["uid"] for r in csv.DictReader(open(a.eval_utts)) if r.get("role") == a.eval_role]
    Eev = load(ev_uids)
    print(f"eval clips embedded: {len(Eev)} of {len(ev_uids)} in {time.time() - t0:.0f}s", flush=True)
    head = None
    if a.body != "none" and a.load_head:
        head = Head(a.body, a.jev, next(iter(Eev.values()))[0].shape[-1], bool(a.sim)).to(dev).float()
        head.load_state_dict(torch.load(a.load_head, map_location=dev)); head.eval()
        print("loaded head", a.load_head, flush=True)
    elif a.body != "none":
        tr = [u for u in open(a.arm_list).read().split() if u]
        Etr = load(tr)
        by_spk = {}
        for u in Etr:
            by_spk.setdefault(spk_of.get(u, u), []).append(u)
        keys = list(Etr)
        print(f"train clips embedded: {len(Etr)}, {sum(len(e[0]) for e in Etr.values())} frames", flush=True)
        head = Head(a.body, a.jev, next(iter(Etr.values()))[0].shape[-1], bool(a.sim)).to(dev).float()   # fp32 master weights, bf16 autocast
        new = [p for n, p in head.named_parameters() if not n.startswith("lm.")]
        print("trainable params: backbone", sum(p.numel() for p in head.lm.parameters() if p.requires_grad),
              "new", sum(p.numel() for p in new), flush=True)
        opt = torch.optim.AdamW([{"params": [p for p in head.lm.parameters() if p.requires_grad], "lr": a.lr}, {"params": new, "lr": a.lr_new}],
                                weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
        log = open(os.path.join(a.out, "train_log.jsonl"), "w"); t1 = time.time()
        for step in range(a.steps):
            V, A, off, acc, ho = make_batch(Etr, keys, spk_of, by_spk, a.bs, rng, dev, a.p_wrong)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, la = head(V, A)
            l_off = (F.cross_entropy(lo.float(), off, reduction="none") * ho).sum() / ho.sum().clamp(min=1)
            l_acc = F.binary_cross_entropy_with_logits(la.float(), acc)
            loss = l_off + l_acc
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step()
            if step % 100 == 0 or step == a.steps - 1:
                with torch.no_grad():
                    oa = ((lo.argmax(-1) - off).abs() <= 1).float().mul(ho).sum() / ho.sum().clamp(min=1)
                    aa = ((la > 0).float() == acc).float().mean()
                rec = dict(step=step, loss=float(loss), l_off=float(l_off), l_acc=float(l_acc), off_acc1=float(oa),
                           acc_acc=float(aa), s_per_step=(time.time() - t1) / (step + 1),
                           mem_gb=torch.cuda.max_memory_allocated() / 1e9)
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        torch.save({k: v for k, v in head.state_dict().items()}, os.path.join(a.out, "head.pt"))
        head.eval()

    # evaluation: one row per clip and candidate
    by_spk_ev = {}
    for u in Eev:
        by_spk_ev.setdefault(spk_of[u], []).append(u)
    out = open(os.path.join(a.out, "scores.csv"), "w", newline=""); w = csv.writer(out)
    w.writerow(["uid", "spk", "lang", "cand", "shift", "score", "offset"])
    t2 = time.time()
    for u, (ev, ea) in Eev.items():
        r = meta[u]; n = len(ev)
        cands = [("sync", ea, s, 0) for s in (0, -5, -3, 3, 5)]
        cands += [("ss", Eev[o][1], 0, 0) for o in sorted(o for o in by_spk_ev[r["spk"]] if o != u)[:4]]
        cands += [("self", ea, 0, n // 2)]
        for c, src, s, rl in cands:
            res = judge_curve_score(ev, src, s, rl) if head is None else score_pair(head, ev, src, s, a.stride, rl)
            if res is not None:
                w.writerow([u, r["spk"], r["lang"], c, s, f"{res[0]:.5f}", res[1]])
    out.close()
    print(f"eval done in {time.time() - t2:.0f}s", flush=True)


if __name__ == "__main__":
    main()
