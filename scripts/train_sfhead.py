"""Train Synchformer's synchronisation head (articsync/sfhead.py) or SyncNet's design (articsync/snhead.py)
on frozen features, strictly on Split-A.

Same training clips, language-balanced batches, pixel augmentation (half the samples use lip features from
augmented frames) and seeds as scripts/train.py; the head and its objective are Synchformer's: offset
classification over -15..+15 frames with cross-entropy, offsets drawn uniformly, no wrong-speaker pairs.
The checkpoint kept is the one with the lowest validation loss (Split-A val clips).

Isolating head, objective and scoring (professor comparison, PREREG_ENCODER_DESIGN.md):
  SF-ML      Synchformer head, its objective, its score.
  SF-ML+LO   the same checkpoint scored with ArticSync's log-odds (written next to each SF checkpoint).
  SF-ML-Obj  Synchformer head trained with ArticSync's clip-level objective (31 lags + a no-sync state;
             in-sync, shifted and two same-language wrong-speaker pairs per sample; the posterior
             cross-entropy and log-odds terms of articsync/losses.py with their weights) and its score.
  SN-ML      SyncNet design: 5-frame streams, contrastive loss on in-sync and randomly shifted pairs,
             SGD with momentum and a log-decaying learning rate, median-minus-min confidence.
  SN-ML+LO   the same checkpoint scored near-against-far.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_split_a_only
from articsync.losses import multi_positive_ce
from articsync.model import bayesian_posterior_log_odds
from articsync.sfhead import MAX_LAG, N_EMBD as N_EMBD_SF, SyncTransformerHead
from articsync.snhead import SN_WIN, SyncNetHead, contrastive_loss

WIN = 50

# lips: "both" = MultiVSR (768) + VTP front end (512), as ArticSync; "vtp" = English-trained VTP front end only.
SF_ARMS = {
    "SF-ML": dict(arch="sfhead", lips="both", speech="mms"),
    "SF-AllEN": dict(arch="sfhead", lips="vtp", speech="w2v2en"),
    "SF-AllEN-HuBERT": dict(arch="sfhead", lips="vtp", speech="hubert_en"),
    "SF-SFEnc-LRS3": dict(arch="sfhead", lips="vtp", speech="mms", feats="sf_lrs3", dim_vtp=768, dim_a=768),
    "SF-SFEnc-AS": dict(arch="sfhead", lips="vtp", speech="mms", feats="sf_as", dim_vtp=768, dim_a=768),
}
SF_ARMS["SF-ML-Obj"] = dict(arch="sfhead", lips="both", speech="mms", obj="ours", n_null=1, score="lo")
SF_ARMS["SN-ML"] = dict(arch="snhead", lips="both", speech="mms")
# Shift-then-encode variants (Synchformer shifts raw signals before its encoders): shifted audio comes from
# scripts/extract_shifted_train.py, and wrong-speaker windows are taken at the same position as the video,
# as at evaluation. This removes the position cue that slicing one feature sequence leaves in both windows.
for _b in ("SF-ML", "SF-ML-Obj", "SN-ML"):
    SF_ARMS[_b + "-WS"] = dict(SF_ARMS[_b], wshift=True)
# Synchformer's full two-stage recipe on our encoders: stage 1 aligns the audio and visual streams with a
# segment-level contrastive loss (Synchformer pre-trains its segment encoders this way before the
# synchronisation module), stage 2 trains offset classification. Without stage 1 the offset head never learns
# audio-visual correspondence here: it predicts offset 0 for wrong-speaker audio as often as for in-sync audio
# (scripts/debug_sf_scores.py). Training windows also stay clear of the clip edges, where the zero padding
# of a shifted waveform gives the offset away from the audio alone.
SF_ARMS["SF-ML-WS2"] = dict(SF_ARMS["SF-ML"], wshift=True, stage1=2000, edge=MAX_LAG)
# Leak-free windows (scripts/extract_window_feats.py, results/encoder_design/leak_test_5dec.md): every video window
# and every audio window is encoded on its own from raw signals, audio always cut from the real signal, as
# Synchformer does. Neither padding nor position in the clip can give the offset away. Training clips are the
# ones present for every encoder set in WIN_COMMON, so all "-Win" arms see the same clips (data-matched).
WIN_COMMON = ("ml", "sf_as", "sf_lrs3")
SF_ARMS["SF-ML-Win"] = dict(SF_ARMS["SF-ML"], winenc="ml")
SF_ARMS["SF-ML-Obj-Win"] = dict(SF_ARMS["SF-ML-Obj"], winenc="ml")
for _t, _n in (("sf_as", "AS"), ("sf_lrs3", "LRS3")):
    SF_ARMS[f"SF-SFEnc-{_n}-Win"] = dict(SF_ARMS[f"SF-SFEnc-{_n}"], winenc=_t)
    SF_ARMS[f"SF-SFEnc-{_n}-Obj-Win"] = dict(SF_ARMS[f"SF-SFEnc-{_n}"], winenc=_t, obj="ours", n_null=1, score="lo")
KS_SHIFT = np.array([-12, -10, -8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8, 10, 12])  # as scripts/train.py
SN_SHIFT_MAX = 50  # SyncNet negatives: audio shifted at random by up to 2 s
for _name, _c in SF_ARMS.items():
    _c.update(langs=("en", "ja", "hi"), use_vtp=True, use_mvsr=_c["lips"] == "both", win=WIN, max_lag=MAX_LAG)
    _c.setdefault("score", "native")
DIM_A = 1024
EDGE = 0  # frames kept clear of each clip edge in shift-then-encode windows (set from cfg["edge"])
SEG = 16  # Synchformer segment: 0.64 s = 16 frames at 25 fps


def lip_dim(cfg: dict) -> int:
    return cfg.get("dim_vtp", 512) + (768 if cfg["use_mvsr"] else 0)


def load_pools(wdir: Path, lips: str, speech: str, feats: str = "native", wshift: bool = False) -> dict:
    a3 = wdir / "articsync_v3"
    df = pd.read_csv(a3 / "manifests/train_split_a.csv", dtype=str)
    assert_split_a_only(df["speaker_id"].unique(), "train_split_a")
    pools = {"train": {"en": [], "ja": [], "hi": []}, "val": {"en": [], "ja": [], "hi": []}}
    miss = 0
    for r in df.itertuples():
        cdir = (wdir / "factorsync/articsync_feats/mt") if r.cache_dir == "mt" else (a3 / "feats" / r.cache_dir)
        if feats != "native":
            cdir = a3 / "feats_sf" / feats / r.cache_dir
        fp = cdir / f"{r.uid}.npz"
        if not fp.exists() or r.lang not in pools["train"]:
            continue
        z = dict(np.load(fp))
        if feats != "native":
            z["mvsr_clean"] = z["vtp_clean"]  # frame count only (lips="vtp")
        if speech == "mms":
            a = z["mms"]
        else:
            sp_p = a3 / "feats_speech" / speech / r.cache_dir / f"{r.uid}.npz"
            if not sp_p.exists():
                miss += 1
                continue
            a = np.load(sp_p)["sp"]
        T = min(len(z["mvsr_clean"]), len(z["vtp_clean"]), len(a))
        if T < 60:  # same minimum as scripts/train.py (WIN_L + 4)
            continue
        sh = {}
        if wshift:
            sp = a3 / "feats_shift/mms" / r.cache_dir / f"{r.uid}.npz"
            if not sp.exists():
                miss += 1
                continue
            zs = np.load(sp)
            if "mms_0" not in zs.files:  # every window must come from one encoding pass (extract_shifted_train.py)
                miss += 1
                continue
            sh = {int(k[4:]): zs[k][:T].astype(np.float16) for k in zs.files if k != "mms_0"}
            a = zs["mms_0"]
            T = min(T, len(a))

        def lip(kind):
            parts = ([z[f"mvsr_{kind}"][:T]] if lips == "both" else []) + [z[f"vtp_{kind}"][:T]]
            return np.concatenate(parts, axis=1).astype(np.float16)

        pools["val" if r.split == "val" else "train"][r.lang].append(
            dict(T=T, v_clean=lip("clean"), v_aug=lip("aug"), a=a[:T].astype(np.float16), sh=sh))
    print(f"[pools lips={lips} speech={speech}] train={ {k: len(v) for k, v in pools['train'].items()} } "
          f"val={ {k: len(v) for k, v in pools['val'].items()} } missing speech={miss}", flush=True)
    return pools


def load_pools_win(wdir: Path, enc: str, common=WIN_COMMON) -> dict:
    """Window banks of scripts/extract_window_feats.py for Split-A clips; only clips every encoder in `common` has."""
    a3 = wdir / "articsync_v3"
    df = pd.read_csv(a3 / "manifests/train_split_a.csv", dtype=str)
    assert_split_a_only(df["speaker_id"].unique(), "train_split_a")
    pools = {"train": {"en": [], "ja": [], "hi": []}, "val": {"en": [], "ja": [], "hi": []}}
    miss = 0
    for r in df.itertuples():
        if r.lang not in pools["train"]:
            continue
        ps = {e: a3 / "feats_win" / e / r.cache_dir / f"{r.uid}.npz" for e in set(common) | {enc}}
        if not all(p.exists() for p in ps.values()):
            miss += 1
            continue
        z = np.load(ps[enc])
        a = {int(k[2:]): z[k].astype(np.float16) for k in z.files if k.startswith("a_")}
        pools["val" if r.split == "val" else "train"][r.lang].append(
            dict(n=len(z["starts"]), v_clean=z["v_clean"].astype(np.float16), v_aug=z["v_aug"].astype(np.float16), a=a))
    print(f"[win pools enc={enc} common={common}] train={ {k: len(v) for k, v in pools['train'].items()} } "
          f"val={ {k: len(v) for k, v in pools['val'].items()} } skipped (not in every bank)={miss}", flush=True)
    return pools


def sample_batch_win(pool: dict, langs, rng: np.random.Generator, bs: int, dev: str, aug: bool = True):
    """Synchformer's objective on independently encoded windows: one stored window and one offset, label = offset
    class. Offset 0 is drawn with probability 1/(2*MAX_LAG+1), otherwise one of the clip's stored nonzero offsets
    (random per clip), so all 31 classes are about equally frequent, as in the slicing sampler. (Drawing 0 as one
    of the 7 stored offsets made it 5x more frequent than any other class; heads collapsed to predicting 0.)"""
    per = [bs // len(langs)] * len(langs)
    for i in range(bs - sum(per)):
        per[i] += 1
    vs, as_, ys = [], [], []
    for lg, n in zip(langs, per):
        for idx in rng.integers(0, len(pool[lg]), size=n):
            c = pool[lg][idx]
            j = int(rng.integers(c["n"]))
            nz = [x for x in c["a"] if x != 0]
            k = 0 if (not nz or rng.random() < 1 / (2 * MAX_LAG + 1)) else int(rng.choice(nz))
            vs.append((c["v_aug"] if (aug and rng.random() < 0.5) else c["v_clean"])[j])
            as_.append(c["a"][k][j])
            ys.append(k + MAX_LAG)
    to = lambda x: torch.from_numpy(np.stack(x)).to(dev).float()
    return to(vs), to(as_), torch.tensor(ys, device=dev)


def sample_batch_ours_win(pool: dict, langs, rng: np.random.Generator, bs: int, dev: str, aug: bool = True):
    """ArticSync's clip-level pairs on independently encoded windows: in-sync audio, audio shifted by a stored
    |k| >= 3, and two wrong-speaker audios (unshifted windows of other clips of the same language)."""
    per = [bs // len(langs)] * len(langs)
    for i in range(bs - sum(per)):
        per[i] += 1
    vs, a0, ash, ks, sw1, sw2 = [], [], [], [], [], []
    for lg, n in zip(langs, per):
        items = pool[lg]
        for idx in rng.integers(0, len(items), size=n):
            c = items[idx]
            j = int(rng.integers(c["n"]))
            k = int(rng.choice([x for x in c["a"] if abs(x) >= 3] or [x for x in c["a"] if x != 0]))
            vs.append((c["v_aug"] if (aug and rng.random() < 0.5) else c["v_clean"])[j])
            a0.append(c["a"][0][j])
            ash.append(c["a"][k][j])
            ks.append(k)
            for dst in (sw1, sw2):
                d = items[int(rng.integers(len(items)))]
                while d is c and len(items) > 1:
                    d = items[int(rng.integers(len(items)))]
                dst.append(d["a"][0][int(rng.integers(d["n"]))])
    to = lambda x: torch.from_numpy(np.stack(x)).to(dev).float()
    p1 = torch.arange(len(vs), device=dev)  # unused when sw1/sw2 are given
    return to(vs), to(a0), to(ash), torch.tensor(ks, device=dev), p1, to(sw1), to(sw2)


def sample_batch(pool: dict, langs, rng: np.random.Generator, bs: int, dev: str, aug: bool = True):
    per = [bs // len(langs)] * len(langs)
    for i in range(bs - sum(per)):
        per[i] += 1
    vs, as_, ys = [], [], []
    for lg, n in zip(langs, per):
        items = pool[lg]
        for idx in rng.integers(0, len(items), size=n):
            c = items[idx]
            T = c["T"]
            src = c["v_aug"] if (aug and rng.random() < 0.5) else c["v_clean"]
            if c["sh"]:  # shift-then-encode: offsets from the stored set plus 0, window at the same position
                k = int(rng.choice([0] + list(c["sh"])))
                e = EDGE if T - WIN - 2 * EDGE >= 0 else 0
                s = int(rng.integers(e, T - WIN - e + 1))
                vs.append(src[s : s + WIN])
                as_.append((c["a"] if k == 0 else c["sh"][k])[s : s + WIN])
                ys.append(k + MAX_LAG)
                continue
            kmax = min(MAX_LAG, T - WIN)
            k = int(rng.integers(-kmax, kmax + 1))
            s = int(rng.integers(max(0, k), T - WIN + min(0, k) + 1))
            vs.append(src[s : s + WIN])
            as_.append(c["a"][s - k : s - k + WIN])  # audio delayed by k frames, as shift_audio_f32(+k)
            ys.append(k + MAX_LAG)
    to = lambda x: torch.from_numpy(np.stack(x)).to(dev).float()
    return to(vs), to(as_), torch.tensor(ys, device=dev)


def sample_batch_ours(pool: dict, langs, rng: np.random.Generator, bs: int, dev: str, aug: bool = True):
    """ArticSync's clip-level training pairs on Synchformer windows: for each sample, the in-sync audio, audio
    shifted by k from KS_SHIFT, and two wrong-speaker audios from other clips of the same language in the batch."""
    per = [bs // len(langs)] * len(langs)
    for i in range(bs - sum(per)):
        per[i] += 1
    vs, a0, ash, ks, starts, items_used = [], [], [], [], [], []
    for lg, n in zip(langs, per):
        items = pool[lg]
        for idx in rng.integers(0, len(items), size=n):
            c = items[idx]
            T = c["T"]
            src = c["v_aug"] if (aug and rng.random() < 0.5) else c["v_clean"]
            if c["sh"]:  # shift-then-encode; |k| >= 3 as KS_SHIFT
                k = int(rng.choice([x for x in c["sh"] if abs(x) >= 3] or list(c["sh"])))
                s = int(rng.integers(0, T - WIN + 1))
                sh_win = c["sh"][k][s : s + WIN]
            else:
                cands = KS_SHIFT[np.abs(KS_SHIFT) <= T - WIN]
                k = int(rng.choice(cands))
                s = int(rng.integers(max(0, k), T - WIN + min(0, k) + 1))
                sh_win = c["a"][s - k : s - k + WIN]
            vs.append(src[s : s + WIN])
            a0.append(c["a"][s : s + WIN])
            ash.append(sh_win)
            ks.append(k)
            starts.append(s)
            items_used.append(c)
    perm, off = [], 0
    for n in per:  # same-language wrong-speaker audio, as scripts/train.py (roll by 1 and by 2)
        perm.extend(list(np.roll(np.arange(off, off + n), 1)))
        off += n
    to = lambda x: torch.from_numpy(np.stack(x)).to(dev).float()
    p1 = torch.tensor(perm, device=dev)
    if items_used and items_used[0]["sh"]:
        # wrong-speaker audio at the video window's own position (as evaluation donors), not the donor's window
        def at_pos(j, s):
            c = items_used[j]
            s2 = min(s, c["T"] - WIN)
            return c["a"][s2 : s2 + WIN]
        sw1 = [at_pos(perm[i], starts[i]) for i in range(len(perm))]
        perm2 = list(np.array(perm)[np.roll(np.arange(len(perm)), 1)])
        sw2 = [at_pos(perm2[i], starts[i]) for i in range(len(perm))]
        return to(vs), to(a0), to(ash), torch.tensor(ks, device=dev), p1, to(sw1), to(sw2)
    return to(vs), to(a0), to(ash), torch.tensor(ks, device=dev), p1


def loss_ours(head, v, a0, ash, ks, p1, sw1=None, sw2=None, d_in=1, d_out=3):
    """Clip-level terms of articsync/losses.py (posterior CE over 31 lags + no-sync, log-odds BCE and tail guard),
    same weights. The frame-level InfoNCE needs per-frame embeddings, which this head has not, and the
    degraded-view term is left out to keep the run cheap; both are noted in the write-up."""
    B, M = v.shape[0], MAX_LAG
    a_sw, a_sw2 = (a0[p1], a0[torch.roll(p1, 1)]) if sw1 is None else (sw1, sw2)
    lg = head(torch.cat([v, v, v, v]), torch.cat([a0, ash, a_sw, a_sw2])).float()
    l_pos, l_sh, l_sw, l_sw2 = lg.split(B)
    lp = lambda x: torch.log_softmax(x, -1)
    lo = lambda x: bayesian_posterior_log_odds(lp(x)[:, : 2 * M + 1], lp(x)[:, 2 * M + 1], max_lag=M,
                                               delta_in=d_in, delta_out=d_out)
    d = torch.arange(-M, M + 1, device=v.device)
    NL = 2 * M + 1
    m_pos = torch.zeros(B, NL + 1, dtype=torch.bool, device=v.device)
    m_pos[:, :NL] = (d.abs() <= 1)[None]
    m_sh = torch.zeros_like(m_pos)
    m_sh[:, :NL] = (d[None] - ks[:, None]).abs() <= 1
    null = torch.full((B,), NL, dtype=torch.long, device=v.device)
    l_post = (multi_positive_ce(l_pos, m_pos) + 0.85 * multi_positive_ce(l_sh, m_sh)
              + 0.5 * (F.cross_entropy(l_sw, null) + F.cross_entropy(l_sw2, null))) / 2.85
    lo_pos, lo_sh, lo_sw, lo_sw2 = lo(l_pos), lo(l_sh), lo(l_sw), lo(l_sw2)
    bce = F.binary_cross_entropy_with_logits
    sh_w = torch.where(ks.abs() >= 4, torch.ones_like(lo_sh), torch.full_like(lo_sh, 0.5))
    l_tail = 0.40 * F.relu(lo_sw + 2.0).pow(2).mean() + 0.40 * F.relu(lo_sh + 2.0).pow(2).mean()
    l_lo = (bce(lo_pos, torch.ones_like(lo_pos)) + 1.15 * 0.5 * (bce(lo_sw, torch.zeros_like(lo_sw)) + bce(lo_sw2, torch.zeros_like(lo_sw2)))
            + 1.15 * (sh_w * bce(lo_sh, torch.zeros_like(lo_sh), reduction="none")).mean() + l_tail)
    loss = l_post + 0.90 * l_lo
    acc = ((l_sh[:, :NL].argmax(-1) - M - ks).abs() <= 1).float().mean()  # shifted pairs: offset found within 1 frame
    return loss, acc


def sample_batch_sn(pool: dict, langs, rng: np.random.Generator, bs: int, dev: str, aug: bool = True):
    """SyncNet pairs: half in sync, half with the audio window shifted by a random 3..50 frames (up to 2 s)."""
    per = [bs // len(langs)] * len(langs)
    for i in range(bs - sum(per)):
        per[i] += 1
    vs, as_, ys = [], [], []
    for lg, n in zip(langs, per):
        items = pool[lg]
        for idx in rng.integers(0, len(items), size=n):
            c = items[idx]
            T = c["T"]
            neg = rng.random() < 0.5
            k = 0
            if c["sh"]:  # shift-then-encode negatives (|k| >= 3 of the stored offsets), same position
                src = c["v_aug"] if (aug and rng.random() < 0.5) else c["v_clean"]
                s = int(rng.integers(0, T - SN_WIN + 1))
                if neg:
                    k = int(rng.choice([x for x in c["sh"] if abs(x) >= 3] or list(c["sh"])))
                vs.append(src[s : s + SN_WIN])
                as_.append((c["sh"][k] if neg else c["a"])[s : s + SN_WIN])
                ys.append(0.0 if neg else 1.0)
                continue
            if neg:
                kmax = min(SN_SHIFT_MAX, T - SN_WIN)
                k = int(rng.integers(3, kmax + 1)) * (1 if rng.random() < 0.5 else -1)
            s = int(rng.integers(max(0, k), T - SN_WIN + min(0, k) + 1))
            src = c["v_aug"] if (aug and rng.random() < 0.5) else c["v_clean"]
            vs.append(src[s : s + SN_WIN])
            as_.append(c["a"][s - k : s - k + SN_WIN])
            ys.append(0.0 if neg else 1.0)
    to = lambda x: torch.from_numpy(np.stack(x)).to(dev).float()
    return to(vs), to(as_), torch.tensor(ys, device=dev)


def build_head(cfg: dict):
    if cfg["arch"] == "snhead":
        return SyncNetHead(lip_dim(cfg), cfg.get("dim_a", DIM_A))
    return SyncTransformerHead(lip_dim(cfg), cfg.get("dim_a", DIM_A), win=WIN, n_null=cfg.get("n_null", 0))


def segment_infonce(head, v: torch.Tensor, a: torch.Tensor, logit_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Synchformer stage 1 on our features: in-sync windows are cut into SEG-frame segments, each stream's
    projected tokens are mean-pooled per segment, and a symmetric InfoNCE matches every visual segment to its own
    audio segment against all other segments in the batch (other times of the same clip and other clips)."""
    B, Wn = v.shape[0], (v.shape[1] // SEG) * SEG
    zv = head.vis_in_lnorm(head.vproj(v[:, :Wn])).view(B, -1, SEG, N_EMBD_SF).mean(2).reshape(-1, N_EMBD_SF)
    za = head.aud_in_lnorm(head.aproj(a[:, :Wn])).view(B, -1, SEG, N_EMBD_SF).mean(2).reshape(-1, N_EMBD_SF)
    zv, za = F.normalize(zv.float(), dim=-1), F.normalize(za.float(), dim=-1)
    lg = logit_scale.exp().clamp(max=100) * zv @ za.t()
    y = torch.arange(len(lg), device=lg.device)
    return 0.5 * (F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)), (lg.argmax(1) == y).float().mean()


def run_stage1(head, pools, cfg, rng, dev, steps: int, bs: int, name: str):
    """In-sync windows only (k = 0); AdamW at 1e-3 on the projections and their LayerNorms, cosine decay."""
    params = [p for n, p in head.named_parameters() if n.split(".")[0] in ("vproj", "aproj", "vis_in_lnorm", "aud_in_lnorm")]
    logit_scale = torch.nn.Parameter(torch.tensor(float(np.log(1 / 0.07)), device=dev))
    opt = torch.optim.AdamW(params + [logit_scale], lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / 200) * 0.5 * (1 + np.cos(np.pi * min(st, steps) / steps)))
    rng_va = np.random.default_rng(4242)

    def insync(pool, r, n):
        v, a, y = sample_batch(pool, cfg["langs"], r, n, dev)
        keep = y == MAX_LAG
        return v[keep], a[keep]

    val = [insync(pools["val"], rng_va, 256) for _ in range(4)]
    t0 = time.time()
    for st in range(1, steps + 1):
        head.train()
        v, a = insync(pools["train"], rng, bs * 6)  # about 1 in 9 sampled windows is in sync
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            loss, _ = segment_infonce(head, v, a, logit_scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if st % 500 == 0 or st == steps:
            head.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                r = [segment_infonce(head, *vb, logit_scale) for vb in val]
            print(f"  [{name} stage1] step {st} train {loss.item():.3f} val {np.mean([x[0].item() for x in r]):.3f} "
                  f"top1 {np.mean([x[1].item() for x in r]):.3f} ({time.time()-t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--out", default="")
    ap.add_argument("--arm", required=True, choices=sorted(SF_ARMS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--tag", default="", help="suffix for the checkpoint name (learning-rate search on dev)")
    args = ap.parse_args()

    wdir = Path(args.work)
    out_dir = Path(args.out) if args.out else (wdir / "articsync_v3/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(SF_ARMS[args.arm], lr=args.lr, steps=args.steps, bs=args.bs)
    if cfg.get("winenc"):
        pools = load_pools_win(wdir, cfg["winenc"])
    else:
        pools = load_pools(wdir, cfg["lips"], cfg["speech"], cfg.get("feats", "native"), cfg.get("wshift", False))
    name = args.arm + args.tag

    for seed in (int(s) for s in args.seeds.split(",")):
        ckpt_p = out_dir / f"{name}_s{seed}.pt"
        if ckpt_p.exists():
            print(f"[SKIP] {ckpt_p.name} exists", flush=True)
            continue
        torch.manual_seed(seed)
        rng_tr, rng_va = np.random.default_rng(1000 + seed), np.random.default_rng(9999)
        head = build_head(cfg).to(dev)
        global EDGE
        EDGE = int(cfg.get("edge", 0))
        if cfg.get("stage1"):
            run_stage1(head, pools, cfg, np.random.default_rng(500 + seed), dev, int(cfg["stage1"]), args.bs, name)
        sn, ours = cfg["arch"] == "snhead", cfg.get("obj") == "ours"
        if sn:  # SyncNet: SGD with momentum, learning rate decaying log-linearly from lr to lr/100
            opt = torch.optim.SGD(head.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.01 ** (min(st, args.steps) / args.steps))
            sampler = sample_batch_sn
        else:
            opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda st: min(1.0, (st + 1) / args.warmup) * 0.5 * (1 + np.cos(np.pi * min(st, args.steps) / args.steps)))
            if cfg.get("winenc"):
                sampler = sample_batch_ours_win if ours else sample_batch_win
            else:
                sampler = sample_batch_ours if ours else sample_batch

        def step_loss(batch):
            if sn:
                v, a, y = batch
                ev, ea = head.embed_v(v).float(), head.embed_a(a).float()
                acc = ((torch.linalg.norm(ev - ea, dim=-1) < 0.5).float() == y).float().mean()
                return contrastive_loss(ev, ea, y), acc
            if ours:
                return loss_ours(head, *batch)
            v, a, y = batch
            lg = head(v, a).float()
            return F.cross_entropy(lg, y), ((lg.argmax(-1) - y).abs() <= 1).float().mean()

        val_batches = [sampler(pools["val"], cfg["langs"], rng_va, 64, dev) for _ in range(12)]
        best, best_sd, t0 = 1e9, None, time.time()
        for step in range(1, args.steps + 1):
            head.train()
            batch = sampler(pools["train"], cfg["langs"], rng_tr, args.bs, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                loss, _ = step_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)  # Synchformer max_clip_norm
            opt.step()
            sched.step()
            if step % 300 == 0 or step == args.steps:
                head.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
                    vl, acc = [], []
                    for vb in val_batches:
                        l, a_ = step_loss(vb)
                        vl.append(l.item())
                        acc.append(a_.item())
                vl_m = float(np.mean(vl))
                print(f"  [{name} s{seed}] step {step} train {loss.item():.3f} val {vl_m:.3f} "
                      f"acc {np.mean(acc):.3f} ({time.time()-t0:.0f}s)", flush=True)
                if vl_m < best:
                    best, best_sd = vl_m, {k: t.detach().cpu().clone() for k, t in head.state_dict().items()}
        if ckpt_p.exists():  # a duplicate run on another worker (CPU and GPU) finished first: keep its weights
            print(f"[SKIP SAVE] {ckpt_p.name} was written by another run", flush=True)
            continue
        torch.save({"state": best_sd, "cfg": cfg, "best_val": best, "arm": name, "seed": seed}, ckpt_p)
        print(f"  [{name} s{seed}] best_val={best:.4f} saved {ckpt_p.name}", flush=True)
        if cfg.get("score", "native") == "native":  # the same weights, scored with our log-odds (scoring swap)
            torch.save({"state": best_sd, "cfg": dict(cfg, score="lo"), "best_val": best, "arm": name + "+LO", "seed": seed},
                       out_dir / f"{args.arm}+LO{args.tag}_s{seed}.pt")


if __name__ == "__main__":
    main()
