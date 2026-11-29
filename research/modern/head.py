"""One sync head for every frozen visual backbone (PREREG_MODERN.md, M1/M2).

python head.py --feat_dir DIR --train train.csv --vfeat mvsr --seed 0 --out RUN
The head and the audio input are identical across arms; only the visual feature changes:
  sn_v (SyncNet v2, English, 2016), vtp (VTP lip reader, English), mvsr (MultiVSR, 13 languages), pe_v (PE-AV, 2025).
Audio = frozen MMS layer 15 (multilingual). Both streams get per-clip normalisation (common.prep).
Model: per stream Conv1d(k=5) -> GELU -> Conv1d(k=1) to 128 dims, L2-normalised, learnable temperature.
Loss: InfoNCE where each lip frame must pick its own audio frame among 31 lags of the same clip (-15..15)
and the same-time audio frames of the other clips in the batch (SyncNet's offset task plus cross-clip
negatives; a textbook contrastive objective). English training tracks only. 8% of speakers held out for
early stopping. Writes RUN/model.pt, RUN/train_log.csv, RUN/summary.json.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_feats, prep  # noqa: E402

L, M = 60, 15          # window length in frames; lag margin


class Head(nn.Module):
    def __init__(self, dv, da=1024, h=256, e=128):
        super().__init__()
        self.fv = nn.Sequential(nn.Conv1d(dv, h, 5, padding=2), nn.GELU(), nn.Dropout(0.1), nn.Conv1d(h, e, 1))
        self.fa = nn.Sequential(nn.Conv1d(da, h, 5, padding=2), nn.GELU(), nn.Dropout(0.1), nn.Conv1d(h, e, 1))
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(10.0))))

    def ev(self, v):        # [B, T, dv] -> [B, T, e]
        return F.normalize(self.fv(v.transpose(1, 2)).transpose(1, 2), dim=-1)

    def ea(self, a):
        return F.normalize(self.fa(a.transpose(1, 2)).transpose(1, 2), dim=-1)


def load_clips(feat_dir, uids, vfeat):
    out = []
    for u in uids:
        zv, za = load_feats(feat_dir, u, "clean"), load_feats(feat_dir, u, "audio")
        if zv is None or za is None or vfeat not in zv or "mms" not in za:
            continue
        v = zv[vfeat]; a = za["mms"]
        n = min(len(v), len(a))
        if n >= L:
            out.append((prep(v[:n]), prep(a[:n], l2=False)))
    return out


def batch(clips, rng, bs, dev):
    idx = rng.integers(len(clips), size=bs)
    V, A = [], []
    for i in idx:
        v, a = clips[i]
        s = rng.integers(0, len(v) - L + 1)
        V.append(v[s:s + L]); A.append(a[s:s + L])
    return torch.from_numpy(np.stack(V)).to(dev), torch.from_numpy(np.stack(A)).to(dev)


def loss_fn(model, V, A):
    ev, ea = model.ev(V), model.ea(A)                               # [B, L, e]
    B = ev.shape[0]
    q = ev[:, M:L - M]                                               # [B, Tq, e] lip frames with every lag valid
    Tq = q.shape[1]
    t = torch.arange(M, L - M, device=V.device)
    lags = torch.arange(-M, M + 1, device=V.device)
    own = ea[:, (t[:, None] + lags[None, :])]                        # [B, Tq, 31, e]
    s_own = (q[:, :, None] * own).sum(-1)                            # [B, Tq, 31]
    s_x = torch.einsum("btd,ctd->btc", q, ea[:, M:L - M])            # [B, Tq, B] same time, other clips
    eye = torch.eye(B, dtype=torch.bool, device=V.device)[:, None, :].expand(B, Tq, B)
    scale = model.logit_scale.exp().clamp(max=100)
    logits = torch.cat([s_own * scale, (s_x * scale).masked_fill(eye, -1e4)], -1)   # finite mask: -inf gives NaN grads
    tgt = torch.full((B, Tq), M, dtype=torch.long, device=V.device)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
    acc = (s_own.argmax(-1) == M).float().mean()
    return loss, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True, help="comma list of feature dirs"); ap.add_argument("--train", required=True)
    ap.add_argument("--vfeat", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--min_train", type=int, default=50); ap.add_argument("--min_val", type=int, default=5)  # smoke lowers these
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    S = pd.read_csv(a.train, dtype=str)
    spk = S.speaker.drop_duplicates().sample(frac=1.0, random_state=a.seed).tolist()
    val_spk = set(spk[: max(2, int(0.08 * len(spk)))])
    tr = load_clips(a.feat_dir, S[~S.speaker.isin(val_spk)].uid, a.vfeat)
    va = load_clips(a.feat_dir, S[S.speaker.isin(val_spk)].uid, a.vfeat)
    print(f"{a.vfeat} seed {a.seed}: train clips {len(tr)}, val clips {len(va)}, dv {tr[0][0].shape[1] if tr else 0}", flush=True)
    if len(tr) < a.min_train or len(va) < a.min_val:
        raise SystemExit("too few training clips")
    if not va:                                   # smoke only: no held-out speakers have features
        print("WARNING: no validation clips, validating on training clips (smoke only)", flush=True); va = tr
    model = Head(tr[0][0].shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    vrng = np.random.default_rng(1234)
    vb = [batch(va, vrng, min(a.bs, 32), dev) for _ in range(8)]
    best, log, t0 = 1e9, [], time.time()
    for step in range(1, a.steps + 1):
        model.train()
        V, A = batch(tr, rng, a.bs, dev)
        loss, acc = loss_fn(model, V, A)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if not torch.isfinite(loss):
            raise SystemExit(f"diverged at step {step}")
        if step % 200 == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                vl = [loss_fn(model, *b) for b in vb]
            vloss = float(np.mean([x[0].item() for x in vl])); vacc = float(np.mean([x[1].item() for x in vl]))
            log.append(dict(step=step, loss=loss.item(), acc=acc.item(), val_loss=vloss, val_acc=vacc, sec=round(time.time() - t0)))
            print(log[-1], flush=True)
            if vloss < best:
                best = vloss
                torch.save({"state": model.state_dict(), "dv": tr[0][0].shape[1], "vfeat": a.vfeat, "args": vars(a), "step": step},
                           os.path.join(a.out, "model.pt"))
    pd.DataFrame(log).to_csv(os.path.join(a.out, "train_log.csv"), index=False)
    json.dump(dict(vfeat=a.vfeat, seed=a.seed, n_train=len(tr), n_val=len(va), best_val_loss=best,
                   best_step=int(torch.load(os.path.join(a.out, "model.pt"), map_location="cpu")["step"]),
                   minutes=round((time.time() - t0) / 60, 1)), open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
