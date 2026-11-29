"""Phase 2: ArticSyncNet-v2 Training, Ablations, Official CSV Export & Unified SOTA Benchmark.

Trains 6 arms x 3 seeds on cached MultiTalk (2,000 EN vs 4,000 EN+JA) MultiVSR+VTP+MMS features:
  1. articsync_en2k       (2,000 EN only, zero Japanese training data)
  2. articsync_enja       (2,000 EN + 2,000 JA, full ArticSyncNetV2 + L_sh_floor + L_far_guard)
  3. articsync_no_shfloor (ablation without L_sh_floor)
  4. articsync_no_dualgate(ablation replacing DualGate with plain concat)
  5. articsync_no_salience(ablation replacing SaliencePool with uniform temporal mean)
  6. articsync_no_evnorm  (ablation removing SoftFloorEvNorm)

Scores every arm x seed on official eval_talkvid.csv (577 x 6 doses) & eval_vb2_dev.csv (574 x 5 doses)
using pre-extracted MultiVSR+VTP+MMS with raw-wave audio shifts, plus modern/dev.csv (1,070 5-lang w/ Hindi).
Runs unified B=1000 speaker-clustered paired bootstrap against all SOTA judges in syncjudge/csv/.
"""
import argparse
import hashlib
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

M = 15
NL = 2 * M + 1
WIN_L = 60
KS_SHIFT = np.array([-8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8], dtype=np.int64)
TALKVID_CONDS = ("v_null", "v_fps8", "v_crf34", "v_crf40", "v_occ75", "v_occfh50")
VB2_CONDS = ("v_null", "v_fps8", "v_crf34", "v_occ75", "v_occfh50")
MOD_DOSES = ("clean", "null18", "occfh75", "fps8", "crf40", "occ75")
LANGS_STD = ("en", "ja", "ko", "zh")
LANGS_MOD = ("en", "hi", "ja", "ko", "zh")


def fast_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    np_, nn_ = len(pos), len(neg)
    if np_ == 0 or nn_ == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]), method="average")
    return float((r[:np_].sum() - np_ * (np_ + 1) * 0.5) / (np_ * nn_))


def delta_rms_fp16(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    x = x - x.mean(axis=0, keepdims=True)
    rms = np.sqrt((x ** 2).sum(axis=1).mean()) + 1e-6
    return (x / rms).astype(np.float16)


def delta_rms_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    x = x - x.mean(axis=0, keepdims=True)
    rms = np.sqrt((x ** 2).sum(axis=1).mean()) + 1e-6
    return x / rms


def assert_zero_split_b(speakers):
    leaks = []
    for s in speakers:
        raw = str(s).replace("voxblink2:", "")
        if raw.startswith("id") and int(hashlib.sha1(raw.encode()).hexdigest(), 16) % 2 == 1:
            leaks.append(raw)
    assert not leaks, f"SPLIT B LEAK DETECTED: {leaks[:5]}"


class SoftFloorEvNorm(nn.Module):
    """Per-clip, per-channel temporal standardization with learnable soft energy floor."""

    def __init__(self, dim: int, init_tau: float = 0.5):
        super().__init__()
        inv_sp = math.log(math.exp(init_tau) - 1.0)
        self.log_tau = nn.Parameter(torch.full((dim,), inv_sp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=1, keepdim=True)
        tau = F.softplus(self.log_tau)[None, None, :]
        return (x - mu) / torch.sqrt(var + tau ** 2 + 1e-6)


class MultiScaleNarrowBlock(nn.Module):
    """Multi-scale narrow temporal block (k=3, d=1 + residual d=2) preserving 40ms lip sharpness."""

    def __init__(self, dim_in: int, dim_h: int):
        super().__init__()
        self.proj_in = nn.Linear(dim_in, dim_h)
        self.dw1 = nn.Conv1d(dim_h, dim_h, kernel_size=3, padding=1, dilation=1, groups=dim_h)
        self.dw2 = nn.Conv1d(dim_h, dim_h, kernel_size=3, padding=2, dilation=2, groups=dim_h)
        self.pw = nn.Linear(dim_h, dim_h)
        self.norm = nn.LayerNorm(dim_h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = F.gelu(self.proj_in(x))
        ht = h0.transpose(1, 2)
        h_ms = self.dw1(ht).transpose(1, 2) + 0.5 * self.dw2(ht).transpose(1, 2)
        h_ms = F.gelu(self.pw(h_ms))
        return self.norm(h0 + h_ms)


class ArticSyncNetV2(nn.Module):
    """ArticSyncNet-v2: Dual-stream MultiVSR + VTP + MMS with DualGate, SoftFloorEvNorm & SaliencePool."""

    def __init__(
        self,
        use_dualgate: bool = True,
        use_evnorm: bool = True,
        use_salience: bool = True,
        k: int = 192,
        h: int = 256,
    ):
        super().__init__()
        self.use_dualgate = use_dualgate
        self.use_evnorm = use_evnorm
        self.use_salience = use_salience
        self.k = k

        self.ev_mvsr = SoftFloorEvNorm(768) if use_evnorm else nn.Identity()
        self.ev_vtp = SoftFloorEvNorm(512) if use_evnorm else nn.Identity()
        self.ev_a = SoftFloorEvNorm(1024) if use_evnorm else nn.Identity()

        self.enc_mvsr = MultiScaleNarrowBlock(768, h)
        self.enc_vtp = MultiScaleNarrowBlock(512, h)
        self.enc_a = MultiScaleNarrowBlock(1024, h)

        if use_dualgate:
            self.gate_mlp = nn.Sequential(nn.Linear(h * 2 + 2, 64), nn.GELU(), nn.Linear(64, 1))
            self.proj_v = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, k))
        else:
            self.proj_v = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, k))

        self.proj_a = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, k))

        if use_salience:
            self.sal_v = nn.Linear(k, 1)
            self.sal_a = nn.Linear(k, 1)

        self.scale_frame = nn.Parameter(torch.tensor(math.log(12.0)))
        self.scale_clip = nn.Parameter(torch.tensor(math.log(20.0)))
        self.null_logit = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _vel(x: torch.Tensor) -> torch.Tensor:
        d = torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
        if x.shape[1] > 1:
            diff = torch.linalg.norm(x[:, 1:] - x[:, :-1], dim=-1, keepdim=True)
            med = diff.median(dim=1, keepdim=True).values.clamp(min=1e-4)
            d[:, 1:] = (diff / med).clamp(max=4.0)
        return d

    def encode_v(self, mvsr: torch.Tensor, vtp: torch.Tensor) -> torch.Tensor:
        hm = self.enc_mvsr(self.ev_mvsr(mvsr))
        hv = self.enc_vtp(self.ev_vtp(vtp))
        if self.use_dualgate:
            g = torch.sigmoid(self.gate_mlp(torch.cat([hm, hv, self._vel(mvsr), self._vel(vtp)], dim=-1)))
            fused = g * hv + (1.0 - g) * hm
        else:
            fused = torch.cat([hm, hv], dim=-1)
        return F.normalize(self.proj_v(fused), dim=-1)

    def encode_a(self, mms: torch.Tensor) -> torch.Tensor:
        ha = self.enc_a(self.ev_a(mms))
        return F.normalize(self.proj_a(ha), dim=-1)

    def salience_weights(self, zv: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
        if not self.use_salience:
            return torch.full((zv.shape[0], zv.shape[1]), 1.0 / zv.shape[1], device=zv.device, dtype=zv.dtype)
        s = self.sal_v(zv).squeeze(-1) + self.sal_a(za).squeeze(-1)
        s = 3.0 * torch.tanh(s / 3.0)
        return torch.softmax(s, dim=-1)


def lag_matrix(zv: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    T = zv.shape[1]
    Tq = T - 2 * M
    q = zv[:, M : T - M]
    out = []
    for d in range(-M, M + 1):
        out.append((q * za[:, M + d : M + d + Tq]).sum(dim=-1))
    return torch.stack(out, dim=-1)


def pool_curve(model: ArticSyncNetV2, zv: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    C = lag_matrix(zv, za)
    Tq = C.shape[1]
    w = model.salience_weights(zv[:, M : M + Tq], za[:, M : M + Tq])
    return (w[:, :, None] * C).sum(dim=1)


def apply_feat_aug(mvsr: torch.Tensor, vtp: torch.Tensor, rng: np.random.Generator, p_apply: float = 0.5):
    B, T, _ = mvsr.shape
    m_out = mvsr.clone()
    v_out = vtp.clone()
    idx8 = torch.tensor([i - (i % 3) for i in range(T)], device=mvsr.device, dtype=torch.long)

    for b in range(B):
        if rng.random() >= p_apply:
            continue
        if rng.random() < 0.40:
            m_out[b] = m_out[b, idx8]
            v_out[b] = v_out[b, idx8]
        if rng.random() < 0.40:
            u = float(rng.uniform(0.35, 0.85))
            sig = float(rng.uniform(0.05, 0.25))
            mu_m = m_out[b].mean(dim=0, keepdim=True)
            mu_v = v_out[b].mean(dim=0, keepdim=True)
            m_out[b] = mu_m + u * (m_out[b] - mu_m) + sig * torch.randn_like(m_out[b])
            v_out[b] = mu_v + u * (v_out[b] - mu_v) + sig * torch.randn_like(v_out[b])
        if rng.random() < 0.30:
            span = int(rng.integers(max(6, T // 5), max(10, T // 2)))
            st = int(rng.integers(0, T - span + 1))
            m_out[b, st : st + span] = 0.2 * m_out[b, st : st + span] + 0.15 * torch.randn_like(m_out[b, st : st + span])
            v_out[b, st : st + span] = 0.2 * v_out[b, st : st + span] + 0.15 * torch.randn_like(v_out[b, st : st + span])
    return m_out, v_out


def sample_mt_batch(clips_by_lang: dict, rng: np.random.Generator, bs: int, dev: str, aug_pix: bool):
    langs = sorted(clips_by_lang.keys())
    per = [bs // len(langs)] * len(langs)
    per[0] += bs - sum(per)

    mv_l, vt_l, mm_l, mm_sh_l, ks_l = [], [], [], [], []
    for lg, n in zip(langs, per):
        pool = clips_by_lang[lg]
        picks = rng.choice(len(pool), size=n, replace=(len(pool) < n))
        for i in picks:
            c = pool[i]
            T = c["T"]
            k = int(rng.choice(KS_SHIFT))
            lo = max(0, k)
            hi = T - WIN_L + min(0, k)
            if hi < lo:
                k = 0
                lo, hi = 0, max(0, T - WIN_L)
            s = int(rng.integers(lo, hi + 1))
            use_aug = aug_pix and (rng.random() < 0.5)
            mv_src = c["mvsr_aug"] if use_aug else c["mvsr_clean"]
            vt_src = c["vtp_aug"] if use_aug else c["vtp_clean"]
            mv_l.append(mv_src[s : s + WIN_L])
            vt_l.append(vt_src[s : s + WIN_L])
            mm_l.append(c["mms"][s : s + WIN_L])
            mm_sh_l.append(c["mms"][s - k : s - k + WIN_L])
            ks_l.append(k)

    # Same-language cyclic roll for swap negatives (exact SyncJudge protocol!)
    perm, off = [], 0
    for n in per:
        perm.extend(list(np.roll(np.arange(off, off + n), 1)))
        off += n

    mvsr = torch.from_numpy(np.stack(mv_l)).to(dev).float()
    vtp = torch.from_numpy(np.stack(vt_l)).to(dev).float()
    mms = torch.from_numpy(np.stack(mm_l)).to(dev).float()
    mms_sh = torch.from_numpy(np.stack(mm_sh_l)).to(dev).float()
    ks = torch.tensor(ks_l, device=dev, dtype=torch.long)
    perm_t = torch.tensor(perm, device=dev, dtype=torch.long)
    return mvsr, vtp, mms, mms_sh, ks, perm_t


def mp_ce(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lp = torch.log_softmax(logits, dim=-1)
    return -torch.logsumexp(lp.masked_fill(~mask, -1e4), dim=-1).mean()


def compute_loss_v2(model: ArticSyncNetV2, mvsr, vtp, mms, mms_sh, ks, perm_t,
                    rng: np.random.Generator, use_shfloor: bool = True, is_val: bool = False):
    zv = model.encode_v(mvsr, vtp)
    za = model.encode_a(mms)
    B, T, _ = zv.shape
    Tq = T - 2 * M
    d_grid = torch.arange(-M, M + 1, device=zv.device)

    # 1. Frame-level InfoNCE with hard-negative near-lag emphasis
    C_own = lag_matrix(zv, za)
    q = zv[:, M : T - M]
    a_mid = za[:, M : T - M]
    C_cross = torch.einsum("btd,ctd->btc", q, a_mid)
    eye = torch.eye(B, dtype=torch.bool, device=zv.device)[:, None, :].expand(B, Tq, B)
    sf = model.scale_frame.exp().clamp(max=80.0)
    near = ((torch.abs(d_grid) >= 2) & (torch.abs(d_grid) <= 5)).float()
    own_logits = C_own * sf + 0.5 * near[None, None, :]
    logits_f = torch.cat([own_logits, (C_cross * sf).masked_fill(eye, -1e4)], dim=-1)
    tgt_f = torch.full((B, Tq), M, dtype=torch.long, device=zv.device)
    l_frame = F.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]), tgt_f.reshape(-1))

    # 2. Clip-level multi-positive CE
    za_sh = model.encode_a(mms_sh)
    za_sw = za[perm_t]
    c_pos = pool_curve(model, zv, za)
    c_sh = pool_curve(model, zv, za_sh)
    c_sw = pool_curve(model, zv, za_sw)

    sc = model.scale_clip.exp().clamp(max=80.0)
    nul = model.null_logit.expand(B, 1)

    m_pos = torch.zeros(B, NL + 1, dtype=torch.bool, device=zv.device)
    m_pos[:, :NL] = (torch.abs(d_grid) <= 1)[None, :]
    m_sh = torch.zeros(B, NL + 1, dtype=torch.bool, device=zv.device)
    m_sh[:, :NL] = torch.abs(d_grid[None, :] - ks[:, None]) <= 1
    m_sw = torch.zeros(B, NL + 1, dtype=torch.bool, device=zv.device)
    m_sw[:, NL] = True

    l_pos_ce = mp_ce(torch.cat([c_pos * sc, nul], dim=-1), m_pos)
    l_sh_ce = mp_ce(torch.cat([c_sh * sc, nul], dim=-1), m_sh)
    l_sw_ce = mp_ce(torch.cat([c_sw * sc, nul], dim=-1), m_sw)
    l_clip = (l_pos_ce + 0.5 * l_sh_ce + l_sw_ce) / 2.5

    # 3. Ranking margin (pos vs swap at loc3, pos vs shift at loc2)
    loc3 = torch.abs(d_grid) <= 3
    loc2 = torch.abs(d_grid) <= 2
    p_loc3 = c_pos[:, loc3].amax(dim=-1)
    sw_loc3 = c_sw[:, loc3].amax(dim=-1)
    p_loc2 = c_pos[:, loc2].amax(dim=-1)
    sh_loc2 = c_sh[:, loc2].amax(dim=-1)
    sw_loc2 = c_sw[:, loc2].amax(dim=-1)

    sh_35 = (torch.abs(ks) >= 3) & (torch.abs(ks) <= 5)
    perm2 = torch.roll(perm_t, shifts=1)
    c_sw2 = pool_curve(model, zv, za[perm2])
    l_sw_m = 0.5 * (F.relu(0.08 - (p_loc3 - sw_loc3)).mean() + F.relu(0.08 - (p_loc3 - c_sw2[:, loc3].amax(dim=-1))).mean())
    l_sh_m = F.relu(0.08 - (p_loc2[sh_35] - sh_loc2[sh_35])).mean() if sh_35.any() else torch.tensor(0.0, device=zv.device)
    l_margin = l_sw_m + l_sh_m

    # 4. Shift-to-swap off-peak calibration (L_sh_floor)
    if use_shfloor:
        sh_hi = torch.abs(ks) >= 5
        l_sh_fl = F.relu(sh_loc2[sh_hi] - sw_loc2[sh_hi].detach() - 0.02).mean() if sh_hi.any() else torch.tensor(0.0, device=zv.device)
        far_mask = torch.abs(d_grid) >= 4
        l_offpeak = F.relu(c_pos[:, far_mask] - 0.05).pow(2).mean()
        l_shfloor = l_sh_fl + l_offpeak
    else:
        l_shfloor = torch.tensor(0.0, device=zv.device)

    # 5. Degraded swap-tail guard (L_far_guard)
    if not is_val:
        mv_aug, vt_aug = apply_feat_aug(mvsr, vtp, rng, p_apply=1.0)
        zv_aug = model.encode_v(mv_aug, vt_aug)
        c_sw_aug = pool_curve(model, zv_aug, za_sw)
        l_farguard = F.relu(c_sw_aug[:, loc3].amax(dim=-1) - sw_loc3.detach()).mean()
    else:
        l_farguard = torch.tensor(0.0, device=zv.device)

    return l_frame + 0.5 * l_clip + 1.5 * l_margin + 1.5 * l_shfloor + 1.0 * l_farguard


@torch.no_grad()
def score_official_clip(model: ArticSyncNetV2, zv: torch.Tensor, aud_pos_map: dict, donor_audios: list):
    """Score pos, shifts (-5, -3, 3, 5) via exact raw-wave shifted audio, and swaps for one clip."""
    # a_list: [aud_0, aud_-5, aud_-3, aud_3, aud_5, *donor_audios]
    a_list = [aud_pos_map[0], aud_pos_map[-5], aud_pos_map[-3], aud_pos_map[3], aud_pos_map[5]] + donor_audios
    T = min([zv.shape[0]] + [a.shape[0] for a in a_list])
    if T <= 2 * M + 4:
        n = len(a_list)
        return np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.int64)

    zv = zv[:T]
    A = torch.stack([a[:T] for a in a_list], dim=0)  # [N, T, k]

    # Exact E=3 margin for conf_local (|d|<=3) & conf_loc2 (|d|<=2)
    E = 3
    Tq3 = T - 2 * E
    q3 = zv[E : T - E]
    c3 = torch.stack([(q3[None, :, :] * A[:, E + d : E + d + Tq3]).sum(dim=-1) for d in range(-3, 4)], dim=-1)  # [N, Tq3, 7]
    w3 = model.salience_weights(q3[None, :, :].expand(len(a_list), -1, -1), A[:, E : E + Tq3]) if model.use_salience else None
    curve3 = (w3[:, :, None] * c3).sum(dim=1) if w3 is not None else c3.mean(dim=1)
    conf_local = curve3.amax(dim=-1).cpu().numpy()
    conf_loc2 = curve3[:, 1:6].amax(dim=-1).cpu().numpy()

    # Full -15..+15 curve on M interior frames for conf and pred_offset
    Tq15 = T - 2 * M
    q15 = zv[M : T - M]
    c15 = torch.stack([(q15[None, :, :] * A[:, M + d : M + d + Tq15]).sum(dim=-1) for d in range(-M, M + 1)], dim=-1)  # [N, Tq15, 31]
    w15 = model.salience_weights(q15[None, :, :].expand(len(a_list), -1, -1), A[:, M : M + Tq15]) if model.use_salience else None
    curve15 = (w15[:, :, None] * c15).sum(dim=1) if w15 is not None else c15.mean(dim=1)
    conf = curve15.amax(dim=-1).cpu().numpy()
    pred_offset = -(curve15.argmax(dim=-1).cpu().numpy() - M)
    return conf, conf_local, conf_loc2, pred_offset


def load_eval_feats(fdir: Path, df: pd.DataFrame, conds: tuple, dev: str):
    """Preload eval dataset video doses and raw-wave shifted audio encodings cleanly."""
    aud_raw = {}
    vid_raw = {c: {} for c in conds}
    for r in df.itertuples():
        za = np.load(fdir / f"{r.uid}__aud.npz")
        aud_raw[r.uid] = {sh: delta_rms_f32(za[f"mms_{sh}"]) for sh in (0, -5, -3, 3, 5)}
        for c in conds:
            zv = np.load(fdir / f"{r.uid}__{c}.npz")
            vid_raw[c][r.uid] = (delta_rms_f32(zv["mvsr"]), delta_rms_f32(zv["vtp"]))
    return aud_raw, vid_raw


def evaluate_and_export(model: ArticSyncNetV2, arm_name: str, seed: int, dataset: str, df: pd.DataFrame,
                        conds: tuple, aud_raw: dict, vid_raw: dict, out_csv: Path, dev: str):
    model.eval()
    za_cache = {}
    with torch.no_grad():
        for u, sh_map in aud_raw.items():
            za_cache[u] = {
                sh: model.encode_a(torch.from_numpy(arr).to(dev).unsqueeze(0))[0]
                for sh, arr in sh_map.items()
            }

    judge_id = f"{arm_name}_s{seed}"
    out_rows = []
    for c in conds:
        for r in df.itertuples():
            mv, vt = vid_raw[c][r.uid]
            with torch.no_grad():
                zv = model.encode_v(
                    torch.from_numpy(mv).to(dev).unsqueeze(0),
                    torch.from_numpy(vt).to(dev).unsqueeze(0),
                )[0]
            dons = [d for d in str(r.donors).split(";") if d in za_cache][:20]
            don_a = [za_cache[d][0] for d in dons]
            conf, loc3, loc2, off = score_official_clip(model, zv, za_cache[r.uid], don_a)

            # Emit exact syncjudge/csv row order: pos, shift_-5, shift_-3, shift_3, shift_5, swaps
            meta_pairs = [
                ("pos", r.uid, 0),
                ("shift_-5", r.uid, -5),
                ("shift_-3", r.uid, -3),
                ("shift_3", r.uid, 3),
                ("shift_5", r.uid, 5),
            ] + [("swap", d, 0) for d in dons]

            for k_idx, (pair_nm, au, sh_f) in enumerate(meta_pairs):
                out_rows.append((
                    r.uid, r.lang, r.speaker_id, str(r.calib), dataset, c, pair_nm, au, sh_f,
                    judge_id, float(conf[k_idx]), float(loc3[k_idx]), float(loc2[k_idx]), int(off[k_idx])
                ))

    cols = ["uid", "lang", "speaker_id", "calib", "dataset", "cond", "pair", "audio_uid",
            "shift_frames", "judge", "conf", "conf_local", "conf_loc2", "pred_offset"]
    out_df = pd.DataFrame(out_rows, columns=cols)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


def build_mod_donors(df: pd.DataFrame, seed: int = 42) -> dict:
    by_ls = {}
    for r in df.itertuples():
        by_ls.setdefault(r.lang, {}).setdefault(r.speaker, []).append(r.uid)
    out = {}
    for r in df.itertuples():
        rng = np.random.default_rng(int(hashlib.md5(f"{r.uid}:{seed}".encode()).hexdigest()[:8], 16))
        spks = [s for s in by_ls[r.lang] if s != r.speaker]
        picks = rng.choice(spks, size=20, replace=len(spks) < 20)
        out[r.uid] = [str(rng.choice(by_ls[r.lang][sp])) for sp in picks]
    return out


def eval_modern_dev(models_list: list, mod_df: pd.DataFrame, mod_core: Path, dev: str):
    """Evaluate 3-seed trained arms on 5-language modern/dev.csv (1,070 clips, including unseen Hindi)."""
    donors = build_mod_donors(mod_df, seed=42)
    aud_raw = {r.uid: delta_rms_f32(np.load(mod_core / f"{r.uid}__audio.npz")["mms"]) for r in mod_df.itertuples()}
    vid_raw = {d: {} for d in MOD_DOSES}
    for d in MOD_DOSES:
        for r in mod_df.itertuples():
            z = np.load(mod_core / f"{r.uid}__{d}.npz")
            vid_raw[d][r.uid] = (delta_rms_f32(z["mvsr"]), delta_rms_f32(z["vtp"]))

    lang_arr = mod_df["lang"].to_numpy()
    cal_arr = mod_df["calib"].to_numpy()
    cal_en = (lang_arr == "en") & (cal_arr == "1")
    held = cal_arr == "0"

    def shift_t(a, sh):
        if sh > 0:
            return torch.cat([a[sh:], torch.zeros_like(a[:sh])], dim=0)
        return torch.cat([torch.zeros_like(a[:-sh]), a[:sh]], dim=0)

    all_rows = []
    perm_rows = []
    rng_p = np.random.default_rng(777)
    mod_spks = mod_df.groupby("speaker")["lang"].first()
    spk2perm = dict(zip(mod_spks.index, rng_p.permutation(mod_spks.to_numpy())))
    perm_arr = mod_df["speaker"].map(spk2perm).to_numpy()

    for arm_name, seed_models in models_list:
        seed_summaries = []
        seed_perm = []
        for s_idx, model in enumerate(seed_models):
            model.eval()
            with torch.no_grad():
                za_map = {u: model.encode_a(torch.from_numpy(a).to(dev).unsqueeze(0))[0] for u, a in aud_raw.items()}
            tau = tau2 = None
            res_d = {}
            for d in MOD_DOSES:
                pos3, pos2, sh5_3, sh5_2, swp3, swp2 = [], [], [], [], [], []
                for r in mod_df.itertuples():
                    mv, vt = vid_raw[d][r.uid]
                    with torch.no_grad():
                        zv = model.encode_v(torch.from_numpy(mv).to(dev).unsqueeze(0), torch.from_numpy(vt).to(dev).unsqueeze(0))[0]
                    ao = za_map[r.uid]
                    ap_map = {0: ao, -5: shift_t(ao, -5), -3: shift_t(ao, -3), 3: shift_t(ao, 3), 5: shift_t(ao, 5)}
                    don_a = [za_map[du] for du in donors[r.uid]]
                    _, loc3, loc2, _ = score_official_clip(model, zv, ap_map, don_a)
                    pos3.append(loc3[0]); pos2.append(loc2[0])
                    sh5_3.append([loc3[1], loc3[4]]); sh5_2.append([loc2[1], loc2[4]])
                    swp3.append(loc3[5:]); swp2.append(loc2[5:])
                res_d[d] = {
                    "pos3": np.array(pos3), "pos2": np.array(pos2),
                    "sh5_3": np.array(sh5_3), "sh5_2": np.array(sh5_2),
                    "swp3": np.array(swp3), "swp2": np.array(swp2),
                }
            tau = float(np.nanquantile(res_d["clean"]["swp3"][cal_en].ravel(), 0.99))
            tau2 = float(np.nanquantile(res_d["clean"]["swp2"][cal_en].ravel(), 0.99))
            for d in MOD_DOSES:
                rd = res_d[d]
                row = {"arm": arm_name, "dose": d, "frr_pooled": float(np.nanmean(rd["pos3"][held] < tau) * 100)}
                for lg in LANGS_MOD:
                    row[f"frr_{lg}"] = float(np.nanmean(rd["pos3"][held & (lang_arr == lg)] < tau) * 100)
                row["gap_nonen"] = float(np.mean([row["frr_ja"], row["frr_ko"], row["frr_zh"]]) - row["frr_en"])
                row["far_en"] = float(np.nanmean(rd["swp3"][held & (lang_arr == "en")].ravel() >= tau) * 100)
                row["auc_swap"] = fast_auc(rd["pos3"][held], rd["swp3"][held].ravel())
                row["auc_sh5"] = fast_auc(rd["pos2"][held], rd["sh5_2"][held].ravel())
                row["shift5_fa"] = float(np.nanmean(rd["sh5_3"][held].ravel() >= tau) * 100)
                row["shift5_fa_loc2"] = float(np.nanmean(rd["sh5_2"][held].ravel() >= tau2) * 100)
                seed_summaries.append(row)
                if d in ("clean", "occ75"):
                    for lg in LANGS_MOD:
                        seed_perm.append({"arm": arm_name, "dose": d, "lang_perm": lg,
                                          "frr_perm": float(np.nanmean(rd["pos3"][held & (perm_arr == lg)] < tau) * 100)})

        all_rows.append(pd.DataFrame(seed_summaries).groupby(["arm", "dose"], as_index=False).mean(numeric_only=True))
        if seed_perm:
            perm_rows.append(pd.DataFrame(seed_perm).groupby(["arm", "dose", "lang_perm"], as_index=False).mean(numeric_only=True))
    return pd.concat(all_rows, ignore_index=True), pd.concat(perm_rows, ignore_index=True)


def extract_arrays_from_csv(df: pd.DataFrame, man_df: pd.DataFrame, conds: tuple):
    """Align a judge CSV onto exact man_df clip order for fast vectorized paired bootstrap."""
    N = len(man_df)
    uid_pos = {u: i for i, u in enumerate(man_df["uid"])}
    has_loc2 = "conf_loc2" in df.columns and df["conf_loc2"].notna().any()
    out = {}
    for c in conds:
        g = df[df["cond"] == c]
        pos3 = np.full(N, np.nan, np.float32)
        pos2 = np.full(N, np.nan, np.float32)
        sh3_2 = np.full((N, 2), np.nan, np.float32)
        sh5_2 = np.full((N, 2), np.nan, np.float32)
        sh5_3 = np.full((N, 2), np.nan, np.float32)
        swp3 = np.full((N, 20), np.nan, np.float32)
        swp2 = np.full((N, 20), np.nan, np.float32)
        for u, ug in g.groupby("uid"):
            i = uid_pos.get(u)
            if i is None:
                continue
            p = ug[ug["pair"] == "pos"]
            if len(p):
                pos3[i] = float(p["conf_local"].iloc[0])
                pos2[i] = float(p["conf_loc2"].iloc[0]) if has_loc2 else pos3[i]
            s3 = ug[ug["pair"].isin(["shift_-3", "shift_3"])].sort_values("shift_frames")
            if len(s3) >= 2:
                vals3 = s3["conf_loc2"].to_numpy()[:2] if has_loc2 else s3["conf_local"].to_numpy()[:2]
                sh3_2[i, :2] = vals3
            s5 = ug[ug["pair"].isin(["shift_-5", "shift_5"])].sort_values("shift_frames")
            if len(s5) >= 2:
                sh5_3[i, :2] = s5["conf_local"].to_numpy()[:2]
                sh5_2[i, :2] = s5["conf_loc2"].to_numpy()[:2] if has_loc2 else sh5_3[i, :2]
            sw = ug[ug["pair"] == "swap"]
            sw_v3 = sw["conf_local"].to_numpy()
            sw_v2 = sw["conf_loc2"].to_numpy() if has_loc2 else sw_v3
            k = min(20, len(sw_v3))
            swp3[i, :k] = sw_v3[:k]
            swp2[i, :k] = sw_v2[:k]
        out[c] = {"pos3": pos3, "pos2": pos2, "sh3_2": sh3_2, "sh5_2": sh5_2, "sh5_3": sh5_3, "swp3": swp3, "swp2": swp2}
    return out


def eval_arm_on_indices(seed_arrays: list, conds: tuple, idx_by_stratum: dict, lip_speed: np.ndarray):
    cal_idx = idx_by_stratum[("en", "1")]
    held_idx = np.concatenate([idx_by_stratum[(l, "0")] for l in LANGS_STD])
    held_lang = np.concatenate([np.full(len(idx_by_stratum[(l, "0")]), l) for l in LANGS_STD])
    ls_held = lip_speed[held_idx]

    # Precompute within-language low vs high articulation masks
    low_masks = {}
    hi_masks = {}
    for lg in LANGS_STD:
        m = (held_lang == lg) & np.isfinite(ls_held)
        if m.sum() >= 9:
            q1, q2 = np.nanquantile(ls_held[m], [1.0 / 3.0, 2.0 / 3.0])
            low_masks[lg] = m & (ls_held <= q1)
            hi_masks[lg] = m & (ls_held >= q2)

    per_cond = {c: [] for c in conds}
    for sr in seed_arrays:
        tau = float(np.nanquantile(sr["v_null"]["swp3"][cal_idx].ravel(), 0.99))
        tau2 = float(np.nanquantile(sr["v_null"]["swp2"][cal_idx].ravel(), 0.99))
        for c in conds:
            r = sr[c]
            p3 = r["pos3"][held_idx]
            p2 = r["pos2"][held_idx]
            row = {
                "frr_pooled": float(np.nanmean(p3 < tau) * 100),
                "far_en": float(np.nanmean(r["swp3"][idx_by_stratum[("en", "0")]].ravel() >= tau) * 100),
                "auc_swap": fast_auc(p3, r["swp3"][held_idx].ravel()),
                "auc_sh3": fast_auc(p2, r["sh3_2"][held_idx].ravel()),
                "auc_sh5": fast_auc(p2, r["sh5_2"][held_idx].ravel()),
                "shift5_fa": float(np.nanmean(r["sh5_3"][held_idx].ravel() >= tau) * 100),
                "shift5_fa_loc2": float(np.nanmean(r["sh5_2"][held_idx].ravel() >= tau2) * 100),
            }
            for lg in LANGS_STD:
                row[f"frr_{lg}"] = float(np.nanmean(p3[held_lang == lg] < tau) * 100)
            row["gap_nonen"] = float(np.mean([row["frr_ja"], row["frr_ko"], row["frr_zh"]]) - row["frr_en"])
            ag_l = [float(np.nanmean(p3[low_masks[lg]] < tau) - np.nanmean(p3[hi_masks[lg]] < tau)) * 100 for lg in low_masks]
            row["artic_gap"] = float(np.mean(ag_l)) if ag_l else np.nan
            per_cond[c].append(row)

    out = {}
    for c in conds:
        keys = per_cond[c][0].keys()
        out[c] = {k: float(np.nanmean([s[k] for s in per_cond[c]])) for k in keys}
    return out


def unified_benchmark(dataset: str, man_df: pd.DataFrame, conds: tuple, meta_csv: Path,
                      our_csv_dir: Path, sota_csv_dir: Path, our_arms: list, n_boot: int):
    meta = pd.read_csv(meta_csv, dtype={"uid": str}).set_index("uid")
    ls_arr = np.array([float(meta.loc[u, "lip_speed"]) if u in meta.index else np.nan for u in man_df["uid"]], np.float32)

    arm_arrays = {}
    for arm in our_arms:
        seeds = []
        for s in (0, 1, 2):
            fp = our_csv_dir / f"{arm}_s{s}_{dataset}.csv"
            if fp.exists():
                seeds.append(extract_arrays_from_csv(pd.read_csv(fp, dtype={"uid": str}), man_df, conds))
        if seeds:
            arm_arrays[arm] = seeds

    sota_specs = {
        "stock_syncnet": [f"stock_syncnet_{dataset}.csv"],
        "delta_cos": [f"delta_cos_{dataset}.csv"],
        "synchformer_lrs3": [f"synchformer_lrs3_{dataset}.csv"],
        "synchformer_as": [f"synchformer_as_{dataset}.csv"],
        "avh_base_en": [f"avh_base_en_{dataset}.csv"],
        "avhz_en_L2": [f"avhz_en_L2_{dataset}.csv"],
        "lagj_data_en2k": [f"lagj_data_en2k_s{s}_{dataset}.csv" for s in (0, 1, 2)],
        "lagj_full": [f"lagj_full_s{s}_{dataset}.csv" for s in (0, 1, 2)],
        "lagj_no_lagnet": [f"lagj_no_lagnet_s{s}_{dataset}.csv" for s in (0, 1, 2)],
    }
    for s_arm, fns in sota_specs.items():
        seeds = []
        for fn in fns:
            fp = sota_csv_dir / fn
            if fp.exists():
                seeds.append(extract_arrays_from_csv(pd.read_csv(fp, dtype={"uid": str}), man_df, conds))
        if seeds:
            arm_arrays[s_arm] = seeds

    # Speaker bootstrap within (lang, calib)
    spk_meta = man_df.groupby("speaker_id")[["lang", "calib"]].first()
    strata, spk_clips = {}, {}
    for (lg, cb), grp in spk_meta.groupby(["lang", "calib"]):
        spks = sorted(grp.index.tolist())
        strata[(lg, str(cb))] = spks
        for sp in spks:
            spk_clips[sp] = np.where(man_df["speaker_id"].to_numpy() == sp)[0]

    pt_idx = {k: np.concatenate([spk_clips[sp] for sp in spks]) for k, spks in strata.items()}
    rng_b = np.random.default_rng(20261130)
    draws = []
    for _ in range(n_boot):
        dr = {}
        for k_st, spks in strata.items():
            pick = rng_b.choice(spks, size=len(spks), replace=True)
            dr[k_st] = np.concatenate([spk_clips[sp] for sp in pick])
        draws.append(dr)

    all_arms = list(arm_arrays.keys())
    pt_res = {a: eval_arm_on_indices(arm_arrays[a], conds, pt_idx, ls_arr) for a in all_arms}
    boot_res = {a: [eval_arm_on_indices(arm_arrays[a], conds, dr, ls_arr) for dr in draws] for a in all_arms}

    # Leaderboard rows with 95% CIs
    lb_rows = []
    for a in all_arms:
        for c in conds:
            row = {"dataset": dataset, "arm": a, "cond": c}
            for m, v in pt_res[a][c].items():
                bv = np.array([boot_res[a][b][c][m] for b in range(n_boot)])
                lo, hi = np.nanquantile(bv, [0.025, 0.975])
                row[m] = v
                row[f"{m}_lo"] = float(lo)
                row[f"{m}_hi"] = float(hi)
            lb_rows.append(row)

    # Paired diffs vs SOTA and ablations
    cands = ["articsync_enja", "articsync_en2k"]
    refs = ["avh_base_en", "avhz_en_L2", "lagj_no_lagnet", "lagj_full", "lagj_data_en2k",
            "synchformer_as", "delta_cos", "stock_syncnet", "articsync_en2k",
            "articsync_no_shfloor", "articsync_no_dualgate", "articsync_no_salience", "articsync_no_evnorm"]
    key_metrics = ["frr_pooled", "frr_en", "frr_ja", "gap_nonen", "artic_gap", "auc_sh3", "auc_sh5", "shift5_fa_loc2", "shift5_fa"]
    ci_rows = []
    for cand in cands:
        if cand not in pt_res:
            continue
        for ref in refs:
            if ref == cand or ref not in pt_res:
                continue
            for c in conds:
                for m in key_metrics:
                    vc, vr = pt_res[cand][c][m], pt_res[ref][c][m]
                    bv = np.array([boot_res[cand][b][c][m] - boot_res[ref][b][c][m] for b in range(n_boot)])
                    lo, hi = np.nanquantile(bv, [0.025, 0.975])
                    ci_rows.append(dict(
                        dataset=dataset, cand=cand, ref=ref, cond=c, metric=m,
                        val_cand=vc, val_ref=vr, diff=vc - vr, ci_lo=float(lo), ci_hi=float(hi)
                    ))
    return pd.DataFrame(lb_rows), pd.DataFrame(ci_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--out", default="/scratch/tanmay.mohan.ug24/indicsync_v2/factorsync/articsync_p2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    W = Path(args.work)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_root = W / "factorsync/articsync_feats"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ArticSync-P2 device={dev} steps={args.steps} n_boot={args.n_boot}", flush=True)

    mt_df = pd.read_csv(W / "factorsync/manifests/train_mt.csv", dtype=str)
    tv_df = pd.read_csv(W / "factorsync/manifests/eval_talkvid.csv", dtype=str)
    vb2_df = pd.read_csv(W / "factorsync/manifests/eval_vb2_dev.csv", dtype=str)
    mod_df = pd.read_csv(W / "modern/dev.csv", dtype=str)
    en_spks = sorted(mod_df[mod_df["lang"] == "en"]["speaker"].unique())
    mod_df["calib"] = np.where((mod_df["lang"] == "en") & (mod_df["speaker"].isin(set(en_spks[::2]))), "1", "0")

    assert_zero_split_b(vb2_df["speaker_id"].unique())
    assert_zero_split_b(mod_df["speaker"].unique())
    mt_spks = set(mt_df["speaker_id"])
    assert mt_spks.isdisjoint(set(tv_df["speaker_id"]))
    assert mt_spks.isdisjoint(set(vb2_df["speaker_id"]))
    print(f"Hygiene OK: mt={len(mt_df)} talkvid={len(tv_df)} vb2={len(vb2_df)} mod_dev={len(mod_df)} Split-B=0", flush=True)

    # 1. Load train_mt features into fp16 RAM (~3 GB)
    t_ld = time.time()
    mt_splits = {"train": {"en": [], "ja": []}, "val": {"en": [], "ja": []}}
    for r in mt_df.itertuples():
        fp = feat_root / "mt" / f"{r.uid}.npz"
        if not fp.exists():
            continue
        z = np.load(fp)
        T = min(len(z["mvsr_clean"]), len(z["vtp_clean"]), len(z["mms"]))
        if T < WIN_L:
            continue
        mt_splits[r.split][r.lang].append({
            "uid": r.uid, "T": T,
            "mvsr_clean": delta_rms_fp16(z["mvsr_clean"][:T]),
            "vtp_clean": delta_rms_fp16(z["vtp_clean"][:T]),
            "mvsr_aug": delta_rms_fp16(z["mvsr_aug"][:T]),
            "vtp_aug": delta_rms_fp16(z["vtp_aug"][:T]),
            "mms": delta_rms_fp16(z["mms"][:T]),
        })
    print(f"Loaded MT train(en={len(mt_splits['train']['en'])}, ja={len(mt_splits['train']['ja'])}) "
          f"val(en={len(mt_splits['val']['en'])}, ja={len(mt_splits['val']['ja'])}) in {time.time()-t_ld:.1f}s", flush=True)

    # 2. Preload TalkVid and VB2 eval caches
    t_ev = time.time()
    tv_aud, tv_vid = load_eval_feats(feat_root / "talkvid", tv_df, TALKVID_CONDS, dev)
    vb2_aud, vb2_vid = load_eval_feats(feat_root / "vb2_dev", vb2_df, VB2_CONDS, dev)
    print(f"Preloaded TalkVid & VB2 Dev eval features in {time.time()-t_ev:.1f}s", flush=True)

    ARMS = [
        ("articsync_en2k",        dict(data="en",   use_dualgate=True,  use_evnorm=True,  use_salience=True,  use_shfloor=True)),
        ("articsync_enja",        dict(data="enja", use_dualgate=True,  use_evnorm=True,  use_salience=True,  use_shfloor=True)),
        ("articsync_no_shfloor",  dict(data="enja", use_dualgate=True,  use_evnorm=True,  use_salience=True,  use_shfloor=False)),
        ("articsync_no_dualgate", dict(data="enja", use_dualgate=False, use_evnorm=True,  use_salience=True,  use_shfloor=True)),
        ("articsync_no_salience", dict(data="enja", use_dualgate=True,  use_evnorm=True,  use_salience=False, use_shfloor=True)),
        ("articsync_no_evnorm",   dict(data="enja", use_dualgate=True,  use_evnorm=False, use_salience=True,  use_shfloor=True)),
    ]

    trained_models = {}
    csv_dir = out_dir / "csv"
    for arm_name, cfg in ARMS:
        t_arm = time.time()
        tr_pool = {"en": mt_splits["train"]["en"]} if cfg["data"] == "en" else mt_splits["train"]
        va_pool = {"en": mt_splits["val"]["en"]} if cfg["data"] == "en" else mt_splits["val"]
        trained_models[arm_name] = []

        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng_tr = np.random.default_rng(1000 + seed)
            rng_va = np.random.default_rng(9999)

            model = ArticSyncNetV2(
                use_dualgate=cfg["use_dualgate"],
                use_evnorm=cfg["use_evnorm"],
                use_salience=cfg["use_salience"],
                k=192, h=256,
            ).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
            val_batches = [sample_mt_batch(va_pool, rng_va, min(32, args.bs), dev, aug_pix=True) for _ in range(12)]

            best_val, best_sd = 1e9, None
            for step in range(1, args.steps + 1):
                model.train()
                mvsr_b, vtp_b, mms_b, mms_sh_b, ks_b, perm_b = sample_mt_batch(tr_pool, rng_tr, args.bs, dev, aug_pix=True)
                loss = compute_loss_v2(model, mvsr_b, vtp_b, mms_b, mms_sh_b, ks_b, perm_b, rng_tr,
                                       use_shfloor=cfg["use_shfloor"], is_val=False)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

                if step % 200 == 0 or step == args.steps:
                    model.eval()
                    with torch.no_grad():
                        vl = float(np.mean([
                            compute_loss_v2(model, *vb, rng_va, use_shfloor=cfg["use_shfloor"], is_val=True).item()
                            for vb in val_batches
                        ]))
                    if vl < best_val:
                        best_val = vl
                        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
            model.eval()
            torch.save({"state": best_sd, "cfg": cfg, "best_val": best_val}, out_dir / f"{arm_name}_s{seed}.pt")
            if arm_name in ("articsync_en2k", "articsync_enja"):
                trained_models[arm_name].append(model)

            evaluate_and_export(model, arm_name, seed, "talkvid", tv_df, TALKVID_CONDS,
                                tv_aud, tv_vid, csv_dir / f"{arm_name}_s{seed}_talkvid.csv", dev)
            evaluate_and_export(model, arm_name, seed, "vb2_dev", vb2_df, VB2_CONDS,
                                vb2_aud, vb2_vid, csv_dir / f"{arm_name}_s{seed}_vb2_dev.csv", dev)
            print(f"  [{arm_name:22s} s{seed}] best_val={best_val:.4f} scored talkvid+vb2", flush=True)
        print(f"=> Completed {arm_name} in {time.time()-t_arm:.1f}s", flush=True)

    # 3. Unified B=1000 paired speaker-clustered benchmark across TalkVid & VB2 Dev
    print(f"\nRunning unified B={args.n_boot} paired SOTA benchmark...", flush=True)
    arm_names = [a[0] for a in ARMS]
    sota_dir = W / "syncjudge/csv"
    lb_tv, ci_tv = unified_benchmark("talkvid", tv_df, TALKVID_CONDS, sota_dir / "clipmeta_talkvid.csv",
                                     csv_dir, sota_dir, arm_names, args.n_boot)
    lb_vb, ci_vb = unified_benchmark("vb2_dev", vb2_df, VB2_CONDS, sota_dir / "clipmeta_vb2_dev.csv",
                                     csv_dir, sota_dir, arm_names, args.n_boot)
    lb_all = pd.concat([lb_tv, lb_vb], ignore_index=True)
    ci_all = pd.concat([ci_tv, ci_vb], ignore_index=True)
    lb_all.to_csv(out_dir / "leaderboard_official.csv", index=False)
    ci_all.to_csv(out_dir / "paired_ci_vs_sota.csv", index=False)

    # Print clean headline v_null tables
    for ds in ("talkvid", "vb2_dev"):
        sub = lb_all[(lb_all["dataset"] == ds) & (lb_all["cond"] == "v_null")].sort_values("frr_pooled")
        cols = ["arm", "frr_pooled", "frr_en", "frr_ja", "frr_ko", "frr_zh", "gap_nonen",
                "artic_gap", "far_en", "auc_swap", "auc_sh3", "auc_sh5", "shift5_fa_loc2"]
        print(f"\n=== OFFICIAL CLEAN SOTA LEADERBOARD ({ds}) ===")
        print(sub[cols].round(3).to_string(index=False))

        # Mean degraded FRR pooled across degraded doses
        deg_c = ["v_fps8", "v_crf34", "v_crf40", "v_occ75"] if ds == "talkvid" else ["v_fps8", "v_crf34", "v_occ75"]
        deg = lb_all[(lb_all["dataset"] == ds) & (lb_all["cond"].isin(deg_c))].groupby("arm", as_index=False)[
            ["frr_pooled", "frr_ja", "gap_nonen", "far_en", "auc_sh3", "auc_sh5", "shift5_fa_loc2"]
        ].mean().sort_values("frr_pooled")
        print(f"\n=== OFFICIAL DEGRADED MEAN LEADERBOARD ({ds}: {deg_c}) ===")
        print(deg.round(3).to_string(index=False))

    # 4. Evaluate 5-language modern/dev.csv (unseen Hindi + MultiTalk) + permuted sanity check
    mod_lb, mod_perm = eval_modern_dev(
        [("articsync_en2k", trained_models["articsync_en2k"]),
         ("articsync_enja", trained_models["articsync_enja"])],
        mod_df, W / "modern/feats_core", dev,
    )
    mod_lb.to_csv(out_dir / "leaderboard_modern_dev.csv", index=False)
    mod_perm.to_csv(out_dir / "permuted_check_p2.csv", index=False)
    print("\n=== 5-LANGUAGE modern/dev.csv (INCLUDING UNSEEN HINDI) ===")
    print(mod_lb[mod_lb["dose"].isin(["clean", "fps8", "crf40", "occ75"])][
        ["arm", "dose", "frr_pooled", "frr_en", "frr_hi", "frr_ja", "frr_ko", "frr_zh", "gap_nonen", "far_en", "auc_sh5", "shift5_fa_loc2"]
    ].round(3).to_string(index=False))

    print(f"\nARTICSYNC_P2_DONE total_sec={time.time()-t0:.1f} out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
