"""Train one SyncNet-style judge from scratch on one arm (trainlang/PREREG.md).

usage: python train.py --crops DIR --arm_list ARM.txt --out DIR --seed K [--steps N] [--bs 256] [--lr 1e-4]
       [--val_list uids.txt --val_every 2000]
Every clip of the arm sits on the GPU (uint8 frames), so a step costs one gather. bf16 autocast.
Fixed step budget, the same for every arm and seed; the last checkpoint is the one evaluated.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sync import GPUData, sync_loss, clip_curve
from tfjudge import build

ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--arm_list", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--steps", type=int, default=40000); ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--val_list", default="")
ap.add_argument("--val_every", type=int, default=2000); ap.add_argument("--compile", type=int, default=1)
ap.add_argument("--arch", default="syncnet", choices=["syncnet", "w2l", "tf", "tf2"])
ap.add_argument("--warmup", type=int, default=0)
ap.add_argument("--init", default="", help="checkpoint to start from: our model.pt, or Wav2Lip's lipsync_expert.pth")
ap.add_argument("--train_part", default="all", choices=["all", "audio", "video"], help="fine-tune one tower only")
ap.add_argument("--grl", type=float, default=0.0, help="weight of a language adversary on the in-sync confidence, through gradient reversal")
ap.add_argument("--utts", default="", help="utts.csv files (comma-separated) giving each clip's language, for --grl")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--head", default="w2l", choices=["w2l", "logit", "mw"])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


import csv
LANG = {r["uid"]: r["lang"] for f in a.utts.split(",") if f for r in csv.DictReader(open(f))}


class _Rev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def load(lst):
    us = [u for u in open(lst).read().split() if u]
    if a.limit:
        us = us[: a.limit]
    cl = []
    for u in us:
        p = os.path.join(a.crops, f"{u}.npz")
        if not os.path.exists(p):          # val lists hold every eval clip; some failed the crop
            continue
        z = np.load(p)
        cl.append(dict(uid=u, frames=z["frames"], mel=z["mel"], lang=LANG.get(u, "")))
    return cl


model = build(a.arch, a.head)
if a.init:
    sd = torch.load(a.init, map_location="cpu", weights_only=False)
    if "model" in sd:                                    # one of our checkpoints
        sd = sd["model"]
    else:                                                # Wav2Lip's SyncNet_color: same layers, other names
        sd = sd.get("state_dict", sd)
        sd = {k.replace("module.", "", 1).replace("face_encoder.", "face.").replace("audio_encoder.", "audio.")
              .replace(".conv_block.", ".c."): v for k, v in sd.items()}
    sd.setdefault("log_s", model.log_s.data); sd.setdefault("b", model.b.data)
    model.load_state_dict(sd)
    print("initialised from", a.init, flush=True)
FROZEN = {"audio": "face", "video": "audio"}.get(a.train_part)   # the tower that stays fixed
if FROZEN:
    for p_ in getattr(model, FROZEN).parameters():
        p_.requires_grad_(False)
model = model.to(dev).to(memory_format=torch.channels_last)
t0 = time.time()
clips = load(a.arm_list)
data = GPUData(clips, dev, model.t_v, model.t_a)
is_ja = torch.tensor([c["lang"] == "ja" for c in clips], device=dev).float()
if a.grl:
    print(f"GRL {a.grl}: {int(is_ja.sum())} ja clips of {len(clips)}", flush=True)
adv = torch.nn.Linear(1, 1).to(dev)
print(f"arm {a.arm_list}: {len(clips)} clips, {int(data.nf.sum())} frames, "
      f"{data.frames.numel() / 1e9:.1f} GB frames on GPU, load {time.time() - t0:.0f} s", flush=True)
val = load(a.val_list) if a.val_list else []
del clips

opt = torch.optim.Adam([p_ for p_ in model.parameters() if p_.requires_grad] + list(adv.parameters()), lr=a.lr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) if a.warmup else 1.0)
step_model = torch.compile(model) if a.compile else model
g = torch.Generator(device=dev); g.manual_seed(1000 + a.seed)
log = open(os.path.join(a.out, "train_log.jsonl"), "a")


def val_metrics():
    model.eval(); acc, conf = [], []
    for c in val:
        d, n = clip_curve(model, c["frames"], c["mel"], dev)
        if d is not None:
            acc.append(abs(int(np.argmin(d)) - 15) <= 1); conf.append(float(np.median(d) - d.min()))
    model.train(); FROZEN and getattr(model, FROZEN).eval()
    return dict(val_acc1=float(np.mean(acc)) if acc else None, val_conf=float(np.mean(conf)) if conf else None)


model.train(); FROZEN and getattr(model, FROZEN).eval()   # frozen tower keeps its BatchNorm statistics
t1 = time.time(); run = 0.0; racc = 0.0
for step in range(1, a.steps + 1):
    mw = a.head == "mw"
    if a.grl and mw:
        c_, L_, t_ = data.starts(a.bs, g)
        tv_ = torch.stack([t_] + [data.shifted(t_, L_, g) for _ in range(4)], 1)
        v = data.video(c_[:, None].expand_as(tv_).flatten(), tv_.flatten()); au = data.audio(c_, t_)
        y = torch.zeros(a.bs, device=dev); lang_y = is_ja[c_]
    else:
        v, au, y = data.batch_mw(a.bs, g) if mw else data.batch(a.bs, g)
    v = v.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cos = step_model(v, au)                   # [B] or, for "mw", [B, 1 + N_NEG]
    loss = sync_loss(cos, y, model)
    if a.grl and mw:
        conf = model.log_s.exp() * cos.float()[:, 0:1]          # in-sync confidence (the logit the threshold reads)
        l_adv = F.binary_cross_entropy_with_logits(adv(_Rev.apply(conf, a.grl)).squeeze(1), lang_y)
        loss = loss + l_adv
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    if step % 200 == 0:          # host sync only every 200 steps
        run = float(loss); thr = (-model.b / model.log_s.exp()).detach() if a.head == "logit" else 0.5
        if mw:     # share of samples whose in-sync window scores highest
            racc = float((cos.float().argmax(1) == 0).float().mean())
        else:
            racc = float(((cos.float() > thr).float() == y).float().mean())
        rec = dict(step=step, loss=round(run, 4), acc=round(racc, 4), s_per_step=round((time.time() - t1) / step, 4))
        if step == 200:
            rec["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if val and step % a.val_every == 0:
            rec.update(val_metrics())
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 2000 == 0 or step == 200:
            print(rec, flush=True)
torch.save(dict(model=model.state_dict(), args=vars(a), steps=a.steps), os.path.join(a.out, "model.pt"))
json.dump(dict(done=True, steps=a.steps, minutes=round((time.time() - t0) / 60, 1)), open(os.path.join(a.out, "done.json"), "w"))
print("saved", a.out, flush=True)
