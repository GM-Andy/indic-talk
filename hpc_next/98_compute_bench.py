"""Compute comparison: ArticSync (frozen VTP + MultiVSR encoder + MMS-300M layer 15 + trained head) vs Synchformer.

For a 5 s window (Synchformer's input) and a 10 s clip: parameters that actually run, GFLOPs (torch FlopCounterMode),
median GPU latency (fp16 autocast, as in our eval), peak memory. Face cropping and decoding are excluded for both.
Writes compute_bench.csv.
"""
import os
import sys
import time
from pathlib import Path

sys.path = [p for p in sys.path if "modern/pylib" not in p] + [p for p in sys.path if "modern/pylib" in p]
import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
WORK = Path(os.environ.get("WORK", "work")); OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
MODE = sys.argv[2] if len(sys.argv) > 2 else "both"
dev = "cuda"
FPS, SR = 25, 16000


def used_params(fn, modules):
    seen, hooks = set(), []
    for root in modules:
        for m in root.modules():
            if not list(m.children()):
                hooks.append(m.register_forward_hook(lambda mod, i, o: seen.add(mod)))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        fn()
    for h in hooks:
        h.remove()
    ps = {id(p): p.numel() for m in seen for p in m.parameters(recurse=False)}
    # parameters held directly by non-leaf modules (e.g. positional embeddings, cls tokens)
    for root in modules:
        for m in root.modules():
            if list(m.children()) and any(c in seen for c in m.modules()):
                for p in m.parameters(recurse=False):
                    ps[id(p)] = p.numel()
    return sum(ps.values())


def measure(name, fn, modules, total_params, trainable, seconds):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        fc = FlopCounterMode(display=False)
        with fc:
            fn()
        flops = fc.get_total_flops()
        torch.cuda.reset_peak_memory_stats(); ts = []
        for _ in range(20):
            torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    r = dict(model=name, clip_s=seconds, params_run=used_params(fn, modules), params_loaded=total_params, params_trained=trainable,
             gflops=flops / 1e9, ms_median=1000 * float(np.median(ts)), ms_p90=1000 * float(np.percentile(ts, 90)),
             peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20, gpu=torch.cuda.get_device_name(0))
    print(r, flush=True)
    OUT.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows + [r]).to_csv(OUT / "compute_bench_partial.csv", index=False)
    return r


rows = []
# ---------------- ArticSync ----------------
if MODE in ("both", "art"):
    from articsync.features import MVSRWrapper, MMSWrapper
    from evaluate import load_ckpt_model
    mv = MVSRWrapper(WORK / "software", dev); mm = MMSWrapper(dev)
    model, cfg = load_ckpt_model(WORK / "articsync_v3/checkpoints/BiEncoder-1D_s0.pt", dev, str(WORK / "software"))
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad) or 856579
    loaded = sum(p.numel() for p in list(mv.enc.parameters()) + list(mv.model.parameters()) + list(mm.model.parameters())) + n_tr
    for sec in (5, 10):
        T = sec * FPS
        x = torch.rand(1, 3, T, 96, 96, device=dev); w = torch.randn(1, sec * SR, device=dev) * 0.1

        def art():
            vtp = mv.enc(x)
            mask = torch.ones(1, 1, vtp.shape[1], dtype=torch.long, device=dev)
            mem, _ = mv.model.encode(vtp, mask)
            hs, _ = mm.model.extract_features(w, num_layers=15)
            n = min(hs[-1].shape[1] // 2, T)
            h = hs[-1][:, : 2 * n].reshape(1, n, 2, -1).mean(2)
            if n < T:
                h = torch.cat([h, h[:, -1:].expand(1, T - n, h.shape[-1])], 1)
            v = torch.cat([mem.float(), vtp.float()], -1) if cfg["use_vtp"] else mem.float()
            v = (v / v.norm(dim=-1, keepdim=True)); v = (v - v.mean(1, keepdim=True)); v = v / v.pow(2).sum(-1).mean().sqrt()
            a = h.float(); a = a / a.norm(dim=-1, keepdim=True); a = a - a.mean(1, keepdim=True); a = a / a.pow(2).sum(-1).mean().sqrt()
            zv = model.encode_v(mvsr=v[..., :768], vtp=v[..., 768:] if cfg["use_vtp"] else None); za = model.encode_a(a)
            return model.score_cost_volume(zv, za)

        rows.append(measure("ArticSync (encoders + head)", art, [mv.enc, mv.model, mm.model, model], loaded, n_tr, sec))
        zv0 = torch.randn(1, T, 256, device=dev); za0 = torch.randn(1, T, 256, device=dev)
        rows.append(measure("ArticSync head only (cached features)", lambda: model.score_cost_volume(model.encode_v(mvsr=torch.randn(1, T, 768, device=dev), vtp=torch.randn(1, T, 512, device=dev) if cfg["use_vtp"] else None), model.encode_a(torch.randn(1, T, 1024, device=dev))), [model], n_tr, n_tr, sec))
    del mv, mm, model; torch.cuda.empty_cache()

if MODE in ("both", "synch"):
    pass
# ---------------- Synchformer ----------------
from omegaconf import OmegaConf
if MODE == "art":
    pd.DataFrame(rows).to_csv(OUT / "compute_bench_art.csv", index=False); sys.exit(0)
sy = WORK / "software/Synchformer"; ls = WORK / "software/LatentSync"
for p in (str(sy), str(ls), f"{sy}/model/modules/feat_extractors/visual"):
    sys.path.insert(0, p)
old = os.getcwd(); os.chdir(ls)
from utils.utils import instantiate_from_config
exp = "24-01-04T16-39-21"
c = OmegaConf.load(f"{sy}/logs/sync_models/{exp}/cfg-{exp}.yaml")
for k in ("afeat_extractor", "vfeat_extractor"):
    c.model.params[k].params.ckpt_path = None
c.model.params.transformer.target = str(c.model.params.transformer.target).replace(".modules.feature_selector.", ".sync_model.")
m = instantiate_from_config(c.model).to(dev).eval()
m.load_state_dict(torch.load(f"{sy}/logs/sync_models/{exp}/{exp}.pt", map_location="cpu", weights_only=False)["model"])
os.chdir(old)
import torchvision
tf = torchvision.transforms.Compose([instantiate_from_config(t) for t in c.transform_sequence_test])
v_t = (torch.rand(125, 3, 224, 224) * 255).to(torch.uint8); a_t = torch.randn(5 * SR) * 0.1
b0 = torch.utils.data.default_collate([tf(dict(video=v_t, audio=a_t, meta={"video": {"fps": [25.0]}, "audio": {"framerate": [float(SR)]}},
                                              path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0}))])
vid = b0["video"].to(dev).float(); aud = b0["audio"].to(dev)
print("synchformer input", vid.shape, aud.shape, flush=True)


def syn():
    vf = m.vproj(m.extract_vfeats(vid, False)); af = m.aproj(m.extract_afeats(aud, False))
    B, S, tv, D = vf.shape
    return m.transformer(vf.reshape(B, S * tv, D), af.reshape(B, -1, D))


tot = sum(p.numel() for p in m.parameters())
r = measure("Synchformer (AudioSet), one 4.8 s window", syn, [m], tot, 0, 5)
rows.append(r)
r10 = dict(r); r10.update(model="Synchformer, 10 s clip = 2 windows", clip_s=10, gflops=2 * r["gflops"], ms_median=2 * r["ms_median"], ms_p90=2 * r["ms_p90"])
rows.append(r10)
OUT.mkdir(parents=True, exist_ok=True)
prev = OUT / "compute_bench_art.csv"
if prev.exists():
    rows = pd.read_csv(prev).to_dict("records") + rows
pd.DataFrame(rows).to_csv(OUT / "compute_bench.csv", index=False)
print(pd.DataFrame(rows)[["model", "clip_s", "params_run", "params_loaded", "params_trained", "gflops", "ms_median", "peak_mem_mb"]].round(2).to_string(index=False))
