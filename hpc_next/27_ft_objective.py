"""Fix candidate: fine-tune StableSyncNet with an offset-contrastive objective vs the BCE control
(prereg research/backlog/PREREG_OBJECTIVE.md).

Both arms start from the public checkpoint, see the same data (MultiTalk train tracks, English and
Japanese lists merged 1:1), the same windows, steps, batch, learning rate and seed. Each sample is
one 16-frame video window at start s and the 31 mel windows at s + d, d = -15..15.
  OBJ=bce  LatentSync's objective: cosine similarity -> BCE, positive d = 0, one negative d != 0
           drawn uniformly (same candidate set as nce, so only the objective differs)
  OBJ=nce  softmax over the 31 offsets of cos / tau (tau learnable, init 0.07), target d = 0
  OBJ=nce_x  nce plus in-batch negatives: the aligned audio of the other clips in the batch is
           added to the candidate set (cross-clip contrast as well as cross-offset)
Frames follow the LatentSync data path (decord RGB, resize 256, [-1, 1], lower half).
Checkpoints every SAVE steps ({"state_dict", "step", "opt", "scaler", "tau"}); rerunning resumes.
Output: FT_OUT/final.pt ({"state_dict"} for 08_judges STABLE_CKPT) and FT_OUT/val.csv.
Env: LS_DIR, FT_LISTS (dir with train_en.txt, train_ja.txt, val_en.txt, val_ja.txt), FT_OUT, OBJ,
FT_SEED (42), FT_STEPS (3000), FT_BS (32), FT_LR (1e-5), SAVE (500), NUM_WORKERS (6).
"""
import csv, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf

LS = os.environ["LS_DIR"]
sys.path.insert(0, LS)
os.chdir(LS)                                   # latentsync.utils.audio reads configs/audio.yaml
from latentsync.models.stable_syncnet import StableSyncNet
from latentsync.utils.audio import melspectrogram

OBJ = os.environ.get("OBJ", "nce")
assert OBJ in ("bce", "nce", "nce_x"), OBJ
SEED, STEPS = int(os.environ.get("FT_SEED", "42")), int(os.environ.get("FT_STEPS", "3000"))
BS, LR = int(os.environ.get("FT_BS", "32")), float(os.environ.get("FT_LR", "1e-5"))
SAVE, NW = int(os.environ.get("SAVE", "500")), int(os.environ.get("NUM_WORKERS", "6"))
OUT = Path(os.environ["FT_OUT"]); OUT.mkdir(parents=True, exist_ok=True)
LISTS = Path(os.environ["FT_LISTS"])
VS, NF, FPS, RES = 15, 16, 25, 256
MELW = math.ceil(NF / 5 * 16)
DEV = "cuda"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


def read_list(split):
    out = {}
    for L in ("en", "ja"):
        p = LISTS / f"{split}_{L}.txt"
        out[L] = [x.strip() for x in open(p) if x.strip()]
    n = min(len(v) for v in out.values())          # 1:1 languages
    print(split, {k: len(v) for k, v in out.items()}, "-> each", n, flush=True)
    return [p for L in out for p in out[L][:n]]


class OffsetDataset(torch.utils.data.Dataset):
    def __init__(self, paths, cache, train=True):
        self.paths, self.cache, self.train = paths, Path(cache), train
        self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.paths) if not self.train else 10 ** 8

    def mel(self, path):
        f = self.cache / (Path(path).stem + "_mel.pt")
        if f.exists():
            try:
                return torch.load(f, weights_only=True)
            except Exception:
                f.unlink(missing_ok=True)
        from decord import AudioReader, cpu
        m = torch.from_numpy(melspectrogram(AudioReader(path, ctx=cpu(0), sample_rate=16000)[:].asnumpy().squeeze(0)))
        tmp = f.with_suffix(f".{os.getpid()}.tmp"); torch.save(m, tmp); os.replace(tmp, f)
        return m

    def __getitem__(self, i):
        from decord import VideoReader, cpu
        rng = random.Random(i) if not self.train else random
        for _ in range(50):
            path = self.paths[rng.randrange(len(self.paths))] if self.train else self.paths[i % len(self.paths)]
            try:
                vr = VideoReader(path, ctx=cpu(0))
                T = len(vr)
                mel = self.mel(path)
                hi = min(T - NF - VS, int((mel.shape[1] - MELW) * FPS / 80) - VS)
                if hi <= VS:
                    if not self.train:
                        return None
                    continue
                s = rng.randint(VS, hi)
                fr = torch.from_numpy(vr.get_batch(list(range(s, s + NF))).asnumpy()).permute(0, 3, 1, 2).float()
                vr.seek(0)
                fr = F.interpolate(fr, size=(RES, RES), mode="bicubic", align_corners=False, antialias=True)
                fr = (fr / 127.5 - 1).clamp(-1, 1)[:, :, RES // 2:, :]
                a = torch.stack([mel[:, int(80 * (s + d) / FPS):int(80 * (s + d) / FPS) + MELW]
                                 for d in range(-VS, VS + 1)]).unsqueeze(1)
                if a.shape[-1] != MELW:
                    continue
                return dict(frames=rearrange(fr, "f c h w -> (f c) h w"), audio=a.float())
            except Exception as e:
                print("sample failed:", path, type(e).__name__, str(e)[:100], flush=True)
        raise RuntimeError("50 failed samples in a row")


def collate(b):
    b = [x for x in b if x is not None]
    return {k: torch.stack([x[k] for x in b]) for k in b[0]} if b else None


cfg = OmegaConf.load(f"{LS}/configs/syncnet/syncnet_16_pixel_attn.yaml")
net = StableSyncNet(OmegaConf.to_container(cfg.model)).to(DEV)
sd = torch.load(f"{LS}/checkpoints/stable_syncnet.pt", map_location="cpu", weights_only=True)
net.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
log_tau = torch.nn.Parameter(torch.tensor(math.log(0.07), device=DEV))
params = list(net.parameters()) + ([log_tau] if OBJ != "bce" else [])
opt = torch.optim.AdamW(params, lr=LR)
scaler = torch.amp.GradScaler("cuda")
step = 0
ck = OUT / "last.pt"
if ck.exists():
    c = torch.load(ck, map_location="cpu", weights_only=False)
    net.load_state_dict(c["state_dict"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
    log_tau.data.fill_(c["tau"]); step = c["step"]
    torch.set_rng_state(c["rng"]); random.setstate(c["py_rng"])
    print("resumed at step", step, flush=True)


def embed(frames, audio):
    b, k = audio.shape[:2]
    ve = F.normalize(net.visual_encoder(frames).reshape(b, -1).float(), dim=1)
    ae = F.normalize(net.audio_encoder(audio.reshape(b * k, *audio.shape[2:])).reshape(b * k, -1).float(), dim=1)
    return ve, ae.reshape(b, k, -1)


def loss_fn(ve, ae, gen):
    sims = (ve.unsqueeze(1) * ae).sum(-1)                                  # [b, 31]
    b = sims.shape[0]
    if OBJ == "bce":
        neg = torch.randint(0, 2 * VS, (b,), device=DEV, generator=gen)
        neg = neg + (neg >= VS).long()                                     # any d != 0
        pos_s, neg_s = sims[:, VS], sims[torch.arange(b), neg]
        p = torch.cat([pos_s, neg_s]).clamp(1e-6, 1 - 1e-6)                # LatentSync log_loss on cos
        y = torch.cat([torch.ones(b), torch.zeros(b)]).to(DEV)
        return F.binary_cross_entropy(p, y), (sims.argmax(1) == VS).float().mean()
    logits = sims / log_tau.exp().clamp(min=0.01)
    if OBJ == "nce_x":
        other = (ve @ ae[:, VS].T) / log_tau.exp().clamp(min=0.01)           # [b, b] aligned audio of all clips
        other = other.masked_fill(torch.eye(b, dtype=torch.bool, device=DEV), float("-inf"))
        logits = torch.cat([logits, other], 1)
    tgt = torch.full((b,), VS, device=DEV)
    return F.cross_entropy(logits, tgt), (sims.argmax(1) == VS).float().mean()


@torch.no_grad()
def validate(dl):
    net.eval()
    tot, acc, n, conf = 0.0, 0.0, 0, []
    gen = torch.Generator(device=DEV).manual_seed(0)
    for batch in dl:
        if batch is None:
            continue
        with torch.autocast("cuda", dtype=torch.float16):
            ve, ae = embed(batch["frames"].to(DEV), batch["audio"].to(DEV))
        l, a = loss_fn(ve, ae, gen)
        m = len(ve); tot += l.item() * m; acc += a.item() * m; n += m
        dcurve = 1 - (ve.unsqueeze(1) * ae).sum(-1)
        conf.append((dcurve.median(1).values - dcurve.min(1).values).cpu())
    net.train()
    return tot / max(n, 1), acc / max(n, 1), torch.cat(conf).mean().item() if conf else float("nan")


train = torch.utils.data.DataLoader(OffsetDataset(read_list("train"), OUT / "mel"), batch_size=BS,
                                    num_workers=NW, collate_fn=collate, persistent_workers=NW > 0,
                                    worker_init_fn=lambda w: random.seed(SEED * 1000 + step * 10 + w))
vds = OffsetDataset(read_list("val"), OUT / "mel", train=False)
val = torch.utils.data.DataLoader(torch.utils.data.Subset(vds, range(min(len(vds), 512))), batch_size=BS,
                                  num_workers=NW, collate_fn=collate)
vf = OUT / "val.csv"
if not vf.exists():
    csv.writer(open(vf, "w", newline="")).writerow(["step", "obj", "seed", "val_loss", "val_offset_acc", "val_conf", "tau"])
if step == 0:
    vl, va, vc = validate(val)
    csv.writer(open(vf, "a", newline="")).writerow([0, OBJ, SEED, vl, va, vc, math.exp(log_tau.item())])
    print(f"step 0 val loss {vl:.4f} offset acc {va:.3f} conf {vc:.4f}", flush=True)
net.train()
gen = torch.Generator(device=DEV).manual_seed(SEED + step)
t0, it = time.time(), iter(train)
while step < STEPS:
    batch = next(it)
    if batch is None:
        continue
    with torch.autocast("cuda", dtype=torch.float16):
        ve, ae = embed(batch["frames"].to(DEV, non_blocking=True), batch["audio"].to(DEV, non_blocking=True))
    loss, acc = loss_fn(ve, ae, gen)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt); scaler.update()
    step += 1
    if step % 50 == 0:
        print(f"step {step} loss {loss.item():.4f} acc {acc.item():.3f} tau {math.exp(log_tau.item()):.4f} "
              f"{(time.time() - t0) / 50:.2f} s/step peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        t0 = time.time()
    if step % SAVE == 0 or step == STEPS:
        vl, va, vc = validate(val)
        csv.writer(open(vf, "a", newline="")).writerow([step, OBJ, SEED, vl, va, vc, math.exp(log_tau.item())])
        print(f"step {step} val loss {vl:.4f} offset acc {va:.3f} conf {vc:.4f}", flush=True)
        tmp = OUT / "last.tmp.pt"
        torch.save(dict(state_dict=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        tau=log_tau.item(), step=step, rng=torch.get_rng_state(), py_rng=random.getstate()), tmp)
        os.replace(tmp, ck)
torch.save({"state_dict": net.state_dict()}, OUT / "final.tmp.pt")
os.replace(OUT / "final.tmp.pt", OUT / "final.pt")
print("final checkpoint:", OUT / "final.pt", flush=True)
