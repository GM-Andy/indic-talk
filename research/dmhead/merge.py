"""Merge an English-branch and a Japanese-branch fine-tune of one English pilot judge (ArticSync fix/README.md, 5).

usage: python merge.py --base BASE/model.pt --en EN/model.pt --ja JA/model.pt --crops DIR --en_list EN.txt
       --ja_list JA.txt --out DIR [--clips 300]
Writes DIR/<method>/model.pt for: avg (weight averaging), ties (TIES-merging, Yadav et al. 2023: trim to the top
20% of each task vector, elect signs, mean of agreeing entries), dare (DARE, Yu et al. 2024: drop 90% of each task
vector, rescale, add), fisher (diagonal Fisher-weighted averaging, Matena & Raffel 2022, Fisher from each branch's
own arm), regmean (RegMean, Jin et al. 2023, for every conv layer as a linear map on its input patches, off-diagonal
Gram scaled by 0.9; other tensors averaged). BatchNorm running statistics are averaged in every method.
"""
import argparse, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sync import GPUData, sync_loss
from tfjudge import build

ap = argparse.ArgumentParser()
for k in ("base", "en", "ja", "crops", "en_list", "ja_list", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--clips", type=int, default=300); ap.add_argument("--batches", type=int, default=20)
a = ap.parse_args()
dev = "cuda"; torch.manual_seed(0)


def load_ck(p):
    ck = torch.load(p, map_location=dev, weights_only=False)
    m = build(ck["args"].get("arch", "syncnet"), ck["args"].get("head", "mw")).to(dev)
    sd = ck["model"]; sd.setdefault("log_s", m.log_s.data); sd.setdefault("b", m.b.data)
    m.load_state_dict(sd); return m, ck


def data_for(lst):
    us = [u for u in open(lst).read().split() if u]
    rng = np.random.default_rng(0); rng.shuffle(us)
    cl = []
    for u in us:
        p = os.path.join(a.crops, f"{u}.npz")
        if os.path.exists(p):
            z = np.load(p); cl.append(dict(frames=z["frames"], mel=z["mel"]))
        if len(cl) >= a.clips:
            break
    return GPUData(cl, dev)


base, ck = load_ck(a.base); en, _ = load_ck(a.en); ja, _ = load_ck(a.ja)
sb, se, sj = base.state_dict(), en.state_dict(), ja.state_dict()
float_keys = [k for k in sb if sb[k].is_floating_point() and "running" not in k]
stat_keys = [k for k in sb if k not in float_keys]
D = {"en": data_for(a.en_list), "ja": data_for(a.ja_list)}


def save(name, sd):
    os.makedirs(os.path.join(a.out, name), exist_ok=True)
    torch.save(dict(model=sd, args=ck["args"], merged=name), os.path.join(a.out, name, "model.pt"))
    print("saved", name, flush=True)


def with_stats(sd):
    for k in stat_keys:
        sd[k] = (se[k].float() + sj[k].float()).div(2).to(sb[k].dtype) if sb[k].is_floating_point() else se[k]
    return sd


save("avg", with_stats({k: (se[k] + sj[k]) / 2 for k in float_keys}))

tv = {k: (se[k] - sb[k], sj[k] - sb[k]) for k in float_keys}
out = {}
for k, (t1, t2) in tv.items():
    T = torch.stack([t1, t2])
    thr = T.abs().flatten(1).quantile(0.8, dim=1).view(-1, *[1] * t1.dim()) if t1.numel() > 1 else torch.zeros(2, *t1.shape, device=dev)
    T = torch.where(T.abs() >= thr, T, torch.zeros_like(T))
    sign = torch.sign(T.sum(0))
    agree = (torch.sign(T) == sign) & (T != 0)
    out[k] = sb[k] + (T * agree).sum(0) / agree.sum(0).clamp(min=1)
save("ties", with_stats(out))

g = torch.Generator(device=dev); g.manual_seed(0)
out = {}
for k, (t1, t2) in tv.items():
    keep = lambda t: t * (torch.rand(t.shape, device=dev, generator=g) >= 0.9) / 0.1
    out[k] = sb[k] + keep(t1) + keep(t2)
save("dare", with_stats(out))


def fisher(m, data):
    m.train(); fs = {n: torch.zeros_like(p) for n, p in m.named_parameters()}
    gg = torch.Generator(device=dev); gg.manual_seed(1)
    for _ in range(a.batches):
        v, au, y = data.batch_mw(64, gg)
        loss = sync_loss(m(v, au), y, m)
        m.zero_grad(); loss.backward()
        for n, p in m.named_parameters():
            if p.grad is not None:
                fs[n] += p.grad.detach() ** 2 / a.batches
    m.eval(); return fs


fe, fj = fisher(en, D["en"]), fisher(ja, D["ja"])
pn = dict(en.named_parameters())
out = {k: (fe[k] * se[k] + fj[k] * sj[k] + 1e-8 * (se[k] + sj[k]) / 2) / (fe[k] + fj[k] + 1e-8) if k in fe else (se[k] + sj[k]) / 2
       for k in float_keys}
save("fisher", with_stats(out))


@torch.no_grad()
def grams(m, data):
    G, hooks = {}, []
    for n, mod in m.named_modules():
        if isinstance(mod, nn.Conv2d):
            def h(mod, inp, outp, n=n):
                x = F.unfold(inp[0].float(), mod.kernel_size, padding=mod.padding, stride=mod.stride)   # [B, CK, L]
                x = x.transpose(1, 2).reshape(-1, x.shape[1])
                G[n] = G.get(n, 0) + x.T @ x
            hooks.append(mod.register_forward_hook(h))
    m.eval(); gg = torch.Generator(device=dev); gg.manual_seed(2)
    for _ in range(max(1, a.batches // 4)):
        v, au, _ = data.batch_mw(32, gg); m(v, au)
    for h_ in hooks:
        h_.remove()
    return G


Ge, Gj = grams(en, D["en"]), grams(ja, D["ja"])
out = {k: (se[k] + sj[k]) / 2 for k in float_keys}
for n in Ge:
    k = n + ".weight"; W1, W2 = se[k], sj[k]; shp = W1.shape
    A1, A2 = Ge[n], Gj[n]
    sc = lambda G: G * 0.9 + torch.diag(torch.diag(G)) * 0.1
    A1, A2 = sc(A1), sc(A2)
    num = W1.flatten(1) @ A1 + W2.flatten(1) @ A2
    out[k] = torch.linalg.solve((A1 + A2 + 1e-6 * torch.eye(len(A1), device=dev)).T, num.T).T.reshape(shp)
save("regmean", with_stats(out))
save("en_branch", dict(se)); save("ja_branch", dict(sj))
