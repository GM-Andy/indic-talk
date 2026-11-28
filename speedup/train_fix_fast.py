"""FAST COPY of course/train_fix.py (speedup/README.md). Same arguments, same random draws, same batches;
two changes that do not alter the maths:
  --fast_data 1   per clip, the frame count and the full-clip MFCC are computed once (cached to
                  OUT/../_clipmeta_<hash>.npz, shared by every arm and seed on the same crops) and each
                  item decodes only frames 0..t0+L+3 instead of the whole clip. The old loader decoded
                  every frame and recomputed the MFCC of the whole clip for one 20-frame segment, and
                  the 0.55 s/step runs were loader-bound on 4 CPUs.
  --sliding_lip 1 the lip tower runs once over the L+4 frames of a segment instead of on L stacked
                  5-frame windows (exact: only the first conv has temporal extent 5). Saves the 5x
                  float copy of the input (~0.6 GB at bs 16, L 16). ClipBN statistics are the same.
speedup/test_train_fast.py checks both against the original loader and embed on synthetic clips.

Course fix arm (research/course/PREREG_COURSE.md): SyncNet v2 fine-tuned end to end on English
TalkVid crops, with or without per-clip normalisation (--norm clip_conv). Copy of
fix/e2e_syncnet.py (research/fix/PREREG_E2E.md) with two changes: the --norm option below, and
fp16 autocast with a grad scaler on GPUs without bf16 (Kaggle T4).

--norm run        stock SyncNet: BatchNorm with fixed running statistics (the control)
--norm clip_conv  every conv BatchNorm (both towers) normalises with the statistics of the clip
                  itself (mean and variance over that clip's windows and spatial positions), and
                  keeps its learned scale and shift. Known idea: instance-style normalisation
                  (Ulyanov 2016; AdaBN, Li 2016, at the clip level). fc BatchNorm1d stays frozen.
                  At step 0 this equals the zero-training condition bn_clip_conv of course/diag.py.
Original docstring follows.

Arms (ARM): contrastive | softmax | softmax_decor. All start from the public syncnet_v2.model
and update every weight (lip and audio towers); BatchNorm statistics stay frozen (eval mode),
the usual choice when fine-tuning with small, correlated batches.
  contrastive:   SyncNet's own loss on embedding distance, y*d^2 + (1-y)*max(m-d,0)^2, the
                 positive at offset 0 and one random offset |k| >= 2 per window (m = 20).
  softmax:       cross-entropy over the 31 offsets per window, logits -d / tau (learned tau).
  softmax_decor: softmax plus lam * corr(margin, log motion)^2 over the clips of a batch, where
                 margin = mean over windows of median_k d - d_0 (the LSE-C form at the true offset)
                 and motion = mouth-ROI motion of the clip (fix/extract.py roi_motion, no gradient).
                 A known idea (decorrelation penalty, as in fairness regularisers) applied here.
Input: crops written by fix/extract.py --save_crops (DIR/<uid>.mp4 224x224 BGR, DIR/<uid>.wav)
and its extract log (roi_motion). Output: OUT/last.pt (resume), OUT/final.pt, OUT/train_log.csv.
python fix/e2e_syncnet.py --crops DIR --log DIR/extract_log_0.csv --manifest fix/manifest_train.csv
       --exclude_speakers judge_sample.csv --syncnet_dir SN --arm softmax --seed 0 --out OUT
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.io import wavfile

VS, W, SR = 15, 31, 16000


def load_crops(stem):
    cap = cv2.VideoCapture(f"{stem}.mp4")
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)  # BGR, as SyncNetInstance reads crops
    cap.release()
    _, au = wavfile.read(f"{stem}.wav")
    return np.stack(fr), au


def mfcc(audio):
    import python_speech_features
    return np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, SR))]).astype(np.float32)


class Clips(torch.utils.data.Dataset):
    """One random segment per item: L lip windows plus the 2*VS extra audio windows around them.
    meta (fast path): {stem: (n_frames, mfcc)} computed once; then only the needed prefix is decoded."""

    def __init__(self, stems, motion, L, seed, meta=None):
        self.stems, self.motion, self.L, self.seed = stems, motion, L, seed
        self.epoch = 0
        self.meta = meta

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        if self.meta is None:
            fr, au = load_crops(self.stems[i])
            mf = mfcc(au)
            nfr, nau = len(fr), len(au)
        else:
            nfr, nau, mf = self.meta[self.stems[i]]
        n = min(nfr, nau // 640, (mf.shape[1] - 20) // 4 + 1) - 4  # windows; capped so the last audio window fits the MFCC
        if n < self.L + 2 * VS:
            raise RuntimeError(f"too short: {self.stems[i]}")
        t0 = int(rng.integers(VS, n - self.L - VS + 1))
        if self.meta is None:
            v = fr[t0:t0 + self.L + 4]  # L windows of 5 frames
        else:
            v = read_prefix(self.stems[i], t0 + self.L + 4)[t0:]
        a0 = t0 - VS
        m = mf[:, a0 * 4:(a0 + self.L + 2 * VS - 1) * 4 + 20]  # L + 2VS windows of 20 MFCC steps
        assert m.shape[1] == (self.L + 2 * VS - 1) * 4 + 20 and len(v) == self.L + 4, self.stems[i]
        return torch.from_numpy(v), torch.from_numpy(m), torch.tensor(self.motion[i], dtype=torch.float32)


def read_prefix(stem, k):
    """First k frames of DIR/<uid>.mp4 (sequential decode, no seeking, so frame indices are exact)."""
    cap = cv2.VideoCapture(f"{stem}.mp4")
    fr = []
    while len(fr) < k:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    return np.stack(fr)


def _meta_one(stem):
    fr, au = load_crops(stem)
    return stem, len(fr), len(au), mfcc(au)


def clip_meta(stems, cache, workers):
    """{stem: (n_frames, n_audio_samples, mfcc float32)}, cached in an npz keyed on the stem list."""
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        meta = z["meta"].item()
        if all(s in meta for s in stems):
            return meta
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max(1, workers)) as ex:
        meta = {s: (nf, na, m) for s, nf, na, m in ex.map(_meta_one, stems, chunksize=8)}
    if cache:
        tmp = cache + f".tmp{os.getpid()}.npz"
        np.savez(tmp, meta=np.array(meta, dtype=object))
        os.replace(tmp, cache)
    return meta


class ClipBN(torch.nn.Module):
    """BatchNorm whose statistics come from each clip: input [B*g, C, ...], g windows per clip.
    g is set on the module before each forward (None = the whole input is one clip)."""

    def __init__(self, bn):
        super().__init__()
        self.bn, self.g = bn, None

    def forward(self, x):
        b = self.bn
        g = self.g or x.shape[0]
        xs = x.float().view(x.shape[0] // g, g, *x.shape[1:])
        dims = [1] + list(range(3, xs.dim()))
        m = xs.mean(dims, keepdim=True)
        v = xs.var(dims, unbiased=False, keepdim=True)
        sh = (1, 1, -1) + (1,) * (xs.dim() - 3)
        y = (xs - m) / torch.sqrt(v + b.eps) * b.weight.view(sh) + b.bias.view(sh)
        return y.view(x.shape).to(x.dtype)


def apply_norm(net, norm):
    """Swap conv BatchNorms for ClipBN; returns the lists of lip and audio ClipBN modules."""
    out = {"lip": [], "aud": []}
    if norm == "run":
        return out
    for tower, key in (("netcnnlip", "lip"), ("netcnnaud", "aud")):
        seq = getattr(net, tower)
        for i, mod in enumerate(seq):
            if isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
                seq[i] = ClipBN(mod)
                out[key].append(seq[i])
    return out


CBN = {"lip": [], "aud": []}


def set_group(key, g):
    for mod in CBN[key]:
        mod.g = g


SLIDING = False


def embed(net, v, m, L):
    """v [B,L+4,224,224,3] uint8, m [B,13,F] -> lip [B,L,D], aud [B,L+2VS,D]."""
    B = v.shape[0]
    x = v.float().permute(0, 4, 1, 2, 3)  # B,3,T,H,W
    nA = L + 2 * VS
    aw = torch.stack([m[:, None, :, j * 4:j * 4 + 20] for j in range(nA)], 1).flatten(0, 1)
    if SLIDING:
        # one pass over the L+4 frames: conv1 (temporal kernel 5, stride 1) yields the L windows on the
        # time axis; every later lip layer has temporal kernel 1. ClipBN with g=1 then normalises each
        # clip over (time, H, W), the same statistics as over (windows, H, W) in the stacked form.
        set_group("lip", 1); set_group("aud", nA)
        mid = net.netcnnlip(x)                                   # B,512,L,1,1
        lip = net.netfclip(mid.flatten(2).transpose(1, 2).flatten(0, 1)).view(B, L, -1)
        aud = net.forward_aud(aw).view(B, nA, -1)
        set_group("lip", None); set_group("aud", None)
        return lip, aud
    lw = torch.stack([x[:, :, j:j + 5] for j in range(L)], 1).flatten(0, 1)
    set_group("lip", L); set_group("aud", nA)
    out = net.forward_lip(lw).view(B, L, -1), net.forward_aud(aw).view(B, nA, -1)
    set_group("lip", None); set_group("aud", None)
    return out


def dist(lip, aud, L):
    """d[b,t,k] = ||lip_t - aud_{t+k}|| for k in 0..30 (k = VS is in sync), as calc_pdist."""
    idx = torch.arange(L)[:, None] + torch.arange(W)[None]
    return torch.linalg.norm(lip[:, :, None] - aud[:, idx] + 1e-6, dim=-1)


def loss_fn(arm, d, logm, log_tau, lam, rng):
    B, L, _ = d.shape
    out = {}
    if arm == "contrastive":
        k = torch.from_numpy(rng.choice(np.r_[np.arange(0, VS - 1), np.arange(VS + 2, W)], (B, L))).to(d.device)
        neg = torch.gather(d, 2, k[..., None])[..., 0]
        loss = (d[..., VS] ** 2).mean() + (F.relu(20.0 - neg) ** 2).mean()
    else:
        logits = -d / log_tau.exp()
        loss = F.cross_entropy(logits.flatten(0, 1), torch.full((B * L,), VS, device=d.device))
    margin = (d.median(2).values - d[..., VS]).mean(1)  # per clip, LSE-C form at the true offset
    mc, lc = margin - margin.mean(), logm - logm.mean()
    corr = (mc * lc).sum() / (mc.norm() * lc.norm() + 1e-6)
    out["corr"] = float(corr)
    if arm == "softmax_decor":
        loss = loss + lam * corr ** 2
    out["acc"] = float((d.argmin(2) == VS).float().mean())
    return loss, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--log", required=True, help="extract log(s) of the crop run, comma list")
    ap.add_argument("--manifest", required=True, help="training manifest with uid, speaker")
    ap.add_argument("--exclude_speakers", default="", help="CSV with speaker_id or speaker to drop")
    ap.add_argument("--syncnet_dir", required=True)
    ap.add_argument("--arm", required=True, choices=["contrastive", "softmax", "softmax_decor"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm", default="run", choices=["run", "clip_conv"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--fast_data", type=int, default=1)
    ap.add_argument("--sliding_lip", type=int, default=1)
    ap.add_argument("--meta_cache", default="", help="npz path; default OUT/../_clipmeta_<hash>.npz")
    a = ap.parse_args()
    global SLIDING
    SLIDING = bool(a.sliding_lip)
    sys.path.insert(0, a.syncnet_dir)
    from SyncNetModel import S
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    m = pd.read_csv(a.manifest, dtype=str)
    lg = pd.concat([pd.read_csv(f) for f in a.log.split(",")])
    lg = lg[lg.ok.astype(str).eq("True")].drop_duplicates("uid", keep="last")
    d = m.merge(lg[["uid", "roi_motion"]], on="uid")
    ok = lambda u: (os.path.exists(f"{a.crops}/{u}.mp4") and os.path.exists(f"{a.crops}/{u}.wav")
                    and os.path.getsize(f"{a.crops}/{u}.wav") > 2000)
    d = d[[ok(u) for u in d.uid]]
    n0 = len(d)
    if a.exclude_speakers:
        ex = pd.read_csv(a.exclude_speakers, dtype=str)
        col = "speaker_id" if "speaker_id" in ex else "speaker"
        bad = set(ex[col].dropna().str.replace(r"\.0$", "", regex=True))
        d = d[~d.speaker.str.replace(r"\.0$", "", regex=True).isin(bad)]
    # speaker-disjoint validation split, fixed (seed 0) so every arm and seed sees the same split
    spk = np.sort(d.speaker.unique())
    val_spk = set(np.random.default_rng(0).choice(spk, max(1, int(a.val_frac * len(spk))), replace=False))
    tr, va = d[~d.speaker.isin(val_spk)], d[d.speaker.isin(val_spk)]
    print(f"clips with crops {n0}, after speaker exclusion {len(d)}, train {len(tr)}, val {len(va)}", flush=True)
    pd.DataFrame({"uid": d.uid, "split": np.where(d.speaker.isin(val_spk), "val", "train")}).to_csv(
        f"{a.out}/split.csv", index=False)

    net = S(num_layers_in_fc_layers=1024).to(dev)
    sd = torch.load(f"{a.syncnet_dir}/data/syncnet_v2.model", map_location=dev)
    net.load_state_dict(sd if not hasattr(sd, "state_dict") else sd.state_dict())
    CBN.update(apply_norm(net, a.norm))
    net = net.to(dev)
    log_tau = torch.nn.Parameter(torch.tensor(0.0, device=dev))
    opt = torch.optim.AdamW(list(net.parameters()) + [log_tau], lr=a.lr, weight_decay=0.01)
    step = 0
    if os.path.exists(f"{a.out}/last.pt"):
        ck = torch.load(f"{a.out}/last.pt", map_location=dev)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        log_tau.data.fill_(ck["log_tau"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    rng = np.random.default_rng([a.seed, step])

    stems = lambda df: [f"{a.crops}/{u}" for u in df.uid]
    meta = None
    if a.fast_data:
        import hashlib
        allst = sorted(stems(d))
        h = hashlib.md5("\n".join(allst).encode()).hexdigest()[:10]
        cache = a.meta_cache or os.path.join(os.path.dirname(os.path.abspath(a.out)), f"_clipmeta_{h}.npz")
        t = time.time()
        meta = clip_meta(allst, cache, a.workers)
        print(f"clip meta for {len(meta)} clips in {time.time() - t:.0f} s ({cache})", flush=True)
    ds = Clips(stems(tr), np.log(tr.roi_motion.astype(float).values), a.L, a.seed, meta)
    vds = Clips(stems(va), np.log(va.roi_motion.astype(float).values), a.L, 10_000, meta)
    mk = lambda x, sh: torch.utils.data.DataLoader(x, a.bs, shuffle=sh, num_workers=a.workers, drop_last=sh,
                                                   pin_memory=dev == "cuda", persistent_workers=False)
    use_amp = dev == "cuda"
    adt = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() and \
        torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and adt == torch.float16)
    print("autocast dtype", adt, "norm", a.norm, "fast_data", a.fast_data, "sliding_lip", a.sliding_lip, flush=True)
    logf = f"{a.out}/train_log.csv"
    cols = ["step", "split", "loss", "acc", "corr", "sec", "peak_gb"]
    write = lambda rec: pd.DataFrame([rec]).reindex(columns=cols).to_csv(
        logf, mode="a", header=not os.path.exists(logf), index=False)

    def validate():
        net.eval()
        acc, lo, cs = [], [], []
        vrng = np.random.default_rng(1)
        with torch.no_grad(), torch.autocast("cuda", adt, enabled=use_amp):
            for v, mm, lm in mk(vds, False):
                lip, aud = embed(net, v.to(dev), mm.to(dev), a.L)
                l, o = loss_fn(a.arm, dist(lip.float(), aud.float(), a.L), lm.to(dev), log_tau, a.lam, vrng)
                lo.append(float(l)); acc.append(o["acc"]); cs.append(o["corr"])
        return float(np.mean(lo)), float(np.mean(acc)), float(np.mean(cs))

    if step == 0:
        vl, vacc, vc = validate()
        write(dict(step=0, split="val", loss=vl, acc=vacc, corr=vc, sec=0))
        print(f"val step 0 loss {vl:.4f} acc {vacc:.3f} corr {vc:.3f}", flush=True)
    t0, ep = time.time(), step * a.bs // max(1, len(ds))
    while step < a.steps:
        ds.epoch = ep
        for v, mm, lm in mk(ds, True):
            net.eval()  # frozen BatchNorm statistics; gradients still flow to every weight
            with torch.autocast("cuda", adt, enabled=use_amp):
                lip, aud = embed(net, v.to(dev, non_blocking=True), mm.to(dev, non_blocking=True), a.L)
            dd = dist(lip.float(), aud.float(), a.L)
            loss, o = loss_fn(a.arm, dd, lm.to(dev), log_tau, a.lam, rng)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 50 == 0 or step == 1:
                rec = dict(step=step, split="train", loss=float(loss), acc=o["acc"], corr=o["corr"],
                           sec=round(time.time() - t0, 1))
                if dev == "cuda":
                    rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                write(rec)
                print(rec, flush=True)
            if step % a.save_every == 0 or step == a.steps:
                vl, vacc, vc = validate()
                write(dict(step=step, split="val", loss=vl, acc=vacc, corr=vc, sec=round(time.time() - t0, 1)))
                print(f"val step {step} loss {vl:.4f} acc {vacc:.3f} corr {vc:.3f}", flush=True)
                if not np.isfinite(vl):
                    sys.exit("diverged (non-finite val loss)")
                torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), log_tau=float(log_tau), step=step),
                           f"{a.out}/last.tmp")
                os.replace(f"{a.out}/last.tmp", f"{a.out}/last.pt")
            if step >= a.steps:
                break
        ep += 1
    torch.save(dict(model=net.state_dict(), log_tau=float(log_tau), step=step, norm=a.norm), f"{a.out}/final.pt")
    print("final", step, flush=True)


if __name__ == "__main__":
    main()
