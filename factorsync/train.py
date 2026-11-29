"""Unified 5-seed trainer for SyncNet-FT (textbook baseline) and FactorSync (phase-evidence decoupled).

Arms:
  --arch syncnet_ft  : Stock SyncNet v2 backbone, frozen BN, 31-way offset CE + in-batch swap CE.
  --arch factorsync  : SyncNet v2 backbone + FactorSyncHead (Delta-RMS, [z,dz] dilated phase encoder,
                       bounded tau, joint AV evidence head + precision-weighted pooling) +
                       evidence-dose invariance augmentations (AmpAtten, fps-drop, blur) +
                       evidence-calibration loss.
Language mixes (matched 2,000 train clips, 200 val clips for single-lang; 1,000+1,000=2,000 for enja):
  --langs en | ja | en,ja

Selection: best validation total loss checkpoint (`best.pt`), fixing Audit Flaw F17 (fixed-step bias).
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorsync.common import VSHIFT, WIN_SIZE, compute_mfcc, load_syncnet_v2, read_frames_224, read_wav_16k
from factorsync.model import FactorSyncJudge


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_evidence_augs(v_np: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Timing-preserving evidence-dose augmentations (exact frame correspondence preserved).
    v_np: [L+4, 224, 224, 3] uint8 BGR.
    """
    fr = v_np.astype(np.float32)
    # 1. AmpAtten: blend lower face / whole crop toward clip temporal mean with alpha in [0.30, 1.0]
    if rng.random() < 0.65:
        alpha = float(rng.uniform(0.30, 1.0))
        mu = fr.mean(axis=0, keepdims=True)
        fr = np.clip(mu + alpha * (fr - mu), 0.0, 255.0)
    # 2. Simulated lower frame rate (8-12.5 fps via zero-order hold every 2 or 3 frames)
    if rng.random() < 0.30:
        stride = int(rng.choice([2, 3]))
        for k in range(len(fr)):
            src = (k // stride) * stride
            if src != k:
                fr[k] = fr[src]
    # 3. Spatial blur / resolution drop (downscale to 64..128 and upsample back)
    if rng.random() < 0.30:
        sz = int(rng.integers(64, 144))
        for k in range(len(fr)):
            small = cv2.resize(fr[k], (sz, sz), interpolation=cv2.INTER_AREA)
            fr[k] = cv2.resize(small, (224, 224), interpolation=cv2.INTER_LINEAR)
    return fr.astype(np.uint8)


class MTClipsDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, L: int, seed: int, augment: bool = False):
        self.rows = df.reset_index(drop=True)
        self.L = L
        self.seed = seed
        self.augment = augment
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        for attempt in range(5):
            r = self.rows.iloc[(idx + attempt) % len(self.rows)]
            try:
                fr = read_frames_224(r.video_path)
                wav = read_wav_16k(r.wav_path if getattr(r, "wav_path", "") else r.video_path)
                mf = compute_mfcc(wav)
                nwin = min(len(fr) - 4, len(wav) // 640, (mf.shape[1] - 20) // 4 + 1)
                need = self.L + 2 * VSHIFT
                if nwin < need:
                    continue
                rng = np.random.default_rng([self.seed, self.epoch, idx, attempt])
                t0 = int(rng.integers(VSHIFT, nwin - self.L - VSHIFT + 1))
                v_seg = fr[t0 : t0 + self.L + 4]
                if self.augment:
                    v_seg = apply_evidence_augs(v_seg, rng)
                a0 = t0 - VSHIFT
                m_seg = mf[:, a0 * 4 : (a0 + self.L + 2 * VSHIFT - 1) * 4 + 20]
                if v_seg.shape[0] != self.L + 4 or m_seg.shape[1] != (self.L + 2 * VSHIFT - 1) * 4 + 20:
                    continue
                return torch.from_numpy(np.ascontiguousarray(v_seg)), torch.from_numpy(np.ascontiguousarray(m_seg))
            except Exception:
                continue
        raise RuntimeError(f"Failed 5 attempts around idx={idx}")


def syncnet_ft_forward(net, v_frames: torch.Tensor, m_mfcc: torch.Tensor, log_tau: torch.Tensor, L: int):
    B = v_frames.shape[0]
    x = v_frames.float().permute(0, 4, 1, 2, 3)  # [B, 3, L+4, 224, 224]
    mid = net.netcnnlip(x)[:, :, :, 0, 0].transpose(1, 2)  # [B, L, 512]
    v_emb = net.netfclip(mid.reshape(B * L, 512)).view(B, L, 1024)

    nA = L + 2 * VSHIFT
    aw = torch.stack([m_mfcc[:, None, :, j * 4 : j * 4 + 20] for j in range(nA)], dim=1).reshape(B * nA, 1, 13, 20)
    a_emb = net.forward_aud(aw).view(B, nA, 1024)

    idx = torch.arange(L, device=v_emb.device)[:, None] + torch.arange(WIN_SIZE, device=v_emb.device)[None]
    d = torch.linalg.norm(v_emb[:, :, None, :] - a_emb[:, idx, :] + 1e-6, dim=-1)  # [B, L, 31]
    tau = torch.clamp(log_tau.exp(), 0.5, 20.0)
    win_logits = -d / tau
    clip_logits = win_logits.mean(dim=1)  # [B, 31]

    # In-batch swap matrix at offset 0 (centre window a_emb[:, VSHIFT:VSHIFT+L])
    a_c = a_emb[:, VSHIFT : VSHIFT + L, :]  # [B, L, 1024]
    # Negative distance averaged across L -> [B, B]
    d_swap = torch.linalg.norm(v_emb[:, None, :, :] - a_c[None, :, :, :] + 1e-6, dim=-1).mean(dim=-1)  # [B, B]
    swap_logits = -d_swap / tau
    return win_logits, clip_logits, swap_logits


def compute_syncnet_ft_loss(win_logits, clip_logits, swap_logits):
    B, L, _ = win_logits.shape
    tgt_w = torch.full((B * L,), VSHIFT, dtype=torch.long, device=win_logits.device)
    tgt_c = torch.full((B,), VSHIFT, dtype=torch.long, device=win_logits.device)
    loss_off = 0.5 * F.cross_entropy(win_logits.reshape(-1, WIN_SIZE), tgt_w) + 0.5 * F.cross_entropy(clip_logits, tgt_c)
    tgt_sw = torch.arange(B, device=win_logits.device)
    loss_sw = 0.5 * (F.cross_entropy(swap_logits, tgt_sw) + F.cross_entropy(swap_logits.T, tgt_sw))
    loss = loss_off + 0.5 * loss_sw
    acc = float((clip_logits.argmax(dim=-1) == VSHIFT).float().mean())
    return loss, acc


def compute_factorsync_loss(model: FactorSyncJudge, v_frames: torch.Tensor, m_mfcc: torch.Tensor, L: int):
    B = v_frames.shape[0]
    res = model.forward_train(v_frames, m_mfcc, L=L, vshift=VSHIFT)
    win_logits = res["win_logits"]  # [B, L, 31]
    clip_logits = res["clip_logits"]  # [B, 31]
    ev_logits = res["ev_logits"]  # [B, L]

    tgt_w = torch.full((B * L,), VSHIFT, dtype=torch.long, device=win_logits.device)
    tgt_c = torch.full((B,), VSHIFT, dtype=torch.long, device=win_logits.device)
    loss_off = 0.5 * F.cross_entropy(win_logits.reshape(-1, WIN_SIZE), tgt_w) + 0.5 * F.cross_entropy(clip_logits, tgt_c)

    # In-batch swap discrimination on normalized clip-dynamic streams reused from forward_train
    zv = res["zv_c"]
    za = res["za_c"]
    tau = model.head.tau()
    sim_mat = torch.einsum("blh,mlh->bm", zv, za) / (L * tau)
    tgt_sw = torch.arange(B, device=sim_mat.device)
    loss_sw = 0.5 * (F.cross_entropy(sim_mat, tgt_sw) + F.cross_entropy(sim_mat.T, tgt_sw))

    # Evidence calibration auxiliary loss: did window t localize true offset within +-1 frame?
    with torch.no_grad():
        pred_w = win_logits.argmax(dim=-1)
        y_ev = ((pred_w - VSHIFT).abs() <= 1).float()
    loss_ev = F.binary_cross_entropy_with_logits(ev_logits, y_ev)

    loss = loss_off + 0.5 * loss_sw + 0.25 * loss_ev
    acc = float((clip_logits.argmax(dim=-1) == VSHIFT).float().mean())
    return loss, acc


def select_mt_rows(manifest_path: str, langs_str: str, max_train: int = 2000, max_val: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(manifest_path, dtype=str).fillna("")
    langs = [x.strip() for x in langs_str.split(",") if x.strip()]
    df = df[df["lang"].isin(langs)].copy()
    tr_parts, va_parts = [], []
    per_tr = max_train // len(langs)
    per_va = max_val // len(langs)
    for l in langs:
        sub_tr = df[(df["lang"] == l) & (df["split"] == "train")].iloc[:per_tr]
        sub_va = df[(df["lang"] == l) & (df["split"] == "val")].iloc[:per_va]
        tr_parts.append(sub_tr)
        va_parts.append(sub_va)
    tr = pd.concat(tr_parts, ignore_index=True)
    va = pd.concat(va_parts, ignore_index=True)
    assert set(tr["speaker_id"]).isdisjoint(set(va["speaker_id"])), "Speaker leak in train/val!"
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["syncnet_ft", "factorsync"])
    ap.add_argument("--langs", required=True, help="en | ja | en,ja")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=3e-4)
    ap.add_argument("--val_every", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_train", type=int, default=2000)
    ap.add_argument("--max_val", type=int, default=200)
    ap.add_argument("--no_aug", action="store_true")
    a = ap.parse_args()

    seed_all(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr_df, va_df = select_mt_rows(a.manifest, a.langs, a.max_train, a.max_val)
    print(f"[{a.arch} langs={a.langs} seed={a.seed}] train={len(tr_df)} val={len(va_df)} dev={dev}", flush=True)

    backbone = load_syncnet_v2(device=dev)
    if a.arch == "syncnet_ft":
        model = backbone
        log_tau = torch.nn.Parameter(torch.tensor(0.0, device=dev))
        opt = torch.optim.AdamW(list(model.parameters()) + [log_tau], lr=a.lr_backbone, weight_decay=0.01)
        freeze_bn = lambda: [m.eval() for m in model.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))]
    else:
        model = FactorSyncJudge(backbone, hid_dim=128).to(dev)
        log_tau = None
        opt = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": a.lr_backbone, "weight_decay": 0.01},
                {"params": model.head.parameters(), "lr": a.lr_head, "weight_decay": 1e-4},
            ]
        )
        freeze_bn = model.freeze_bn

    use_amp = dev == "cuda"
    adt = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and adt == torch.float16)

    ds_tr = MTClipsDataset(tr_df, L=a.L, seed=a.seed, augment=(a.arch == "factorsync" and not a.no_aug))
    ds_va = MTClipsDataset(va_df, L=a.L, seed=999, augment=False)
    mk = lambda d, sh: torch.utils.data.DataLoader(d, a.bs, shuffle=sh, num_workers=a.workers, drop_last=sh, pin_memory=(dev == "cuda"))

    step = 0
    best_val = 1e9
    if os.path.exists(f"{a.out}/last.pt"):
        ck = torch.load(f"{a.out}/last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if log_tau is not None and "log_tau" in ck:
            log_tau.data.fill_(ck["log_tau"])
        step = int(ck["step"])
        best_val = float(ck.get("best_val", 1e9))
        print(f"Resumed from step={step}, best_val={best_val:.4f}", flush=True)

    log_path = f"{a.out}/train_log.csv"
    cols = ["step", "split", "loss", "acc", "sec"]

    def log_rec(rec):
        pd.DataFrame([rec]).reindex(columns=cols).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)

    @torch.no_grad()
    def validate():
        model.eval()
        losses, accs = [], []
        for v, m in mk(ds_va, False):
            v, m = v.to(dev), m.to(dev)
            with torch.autocast("cuda", adt, enabled=use_amp):
                if a.arch == "syncnet_ft":
                    wl, cl, sw = syncnet_ft_forward(model, v, m, log_tau, a.L)
                    l, ac = compute_syncnet_ft_loss(wl.float(), cl.float(), sw.float())
                else:
                    l, ac = compute_factorsync_loss(model, v, m, a.L)
            losses.append(float(l))
            accs.append(ac)
        return float(np.mean(losses)), float(np.mean(accs))

    if step == 0:
        vl, vac = validate()
        log_rec({"step": 0, "split": "val", "loss": vl, "acc": vac, "sec": 0.0})
        print(f"val step=0 loss={vl:.4f} acc={vac:.3f}", flush=True)

    t0 = time.time()
    ep = step * a.bs // max(1, len(ds_tr))
    while step < a.steps:
        ds_tr.epoch = ep
        for v, m in mk(ds_tr, True):
            model.train()
            freeze_bn()
            v = v.to(dev, non_blocking=True)
            m = m.to(dev, non_blocking=True)
            with torch.autocast("cuda", adt, enabled=use_amp):
                if a.arch == "syncnet_ft":
                    wl, cl, sw = syncnet_ft_forward(model, v, m, log_tau, a.L)
                    loss, acc = compute_syncnet_ft_loss(wl.float(), cl.float(), sw.float())
                else:
                    loss, acc = compute_factorsync_loss(model, v, m, a.L)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1

            if step % 50 == 0 or step == 1:
                dt = round(time.time() - t0, 1)
                log_rec({"step": step, "split": "train", "loss": float(loss), "acc": acc, "sec": dt})
                print(f"step={step}/{a.steps} loss={float(loss):.4f} acc={acc:.3f} sec={dt}", flush=True)

            if step % a.val_every == 0 or step == a.steps:
                vl, vac = validate()
                dt = round(time.time() - t0, 1)
                log_rec({"step": step, "split": "val", "loss": vl, "acc": vac, "sec": dt})
                print(f"VAL step={step} loss={vl:.4f} acc={vac:.3f}", flush=True)
                if not np.isfinite(vl):
                    sys.exit("Non-finite validation loss; aborting.")
                ckpt = {
                    "arch": a.arch,
                    "langs": a.langs,
                    "seed": a.seed,
                    "step": step,
                    "val_loss": vl,
                    "best_val": min(best_val, vl),
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                }
                if log_tau is not None:
                    ckpt["log_tau"] = float(log_tau)
                torch.save(ckpt, f"{a.out}/last.tmp")
                os.replace(f"{a.out}/last.tmp", f"{a.out}/last.pt")
                if vl < best_val:
                    best_val = vl
                    torch.save(ckpt, f"{a.out}/best.tmp")
                    os.replace(f"{a.out}/best.tmp", f"{a.out}/best.pt")
            if step >= a.steps:
                break
        ep += 1
    print(f"Training complete. Best val_loss={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
