"""Phase 1 GPU Architecture & Ablation Lab: ArticSync-CCA on MultiVSR + VTP + MMS.

Trains 7 GPU architecture/ablation arms (3 seeds each, speaker-disjoint 941 English clips)
alongside 2 analytic closed-form CCA baselines, then evaluates every arm x seed apples-to-apples
on exact eval_vb2_dev.csv (574 clips) and full 5-language modern/dev.csv (1,070 clips)
against cached SOTA baselines (synchformer_as, avh_base_en, avhz_en_L2, lagj_no_lagnet, lagj_full).
Zero VoxBlink2 Split-B access.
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
LAGS = np.arange(-M, M + 1, dtype=np.int64)
WIN_L = 60
DOSES_MOD = ("clean", "null18", "occfh75", "fps8", "crf40", "occ75")
DOSES_VB2 = ("clean", "fps8", "crf40", "occ75")
LANGS_MOD = ("en", "hi", "ja", "ko", "zh")
LANGS_VB2 = ("en", "ja", "ko", "zh")
KS_SHIFT = np.array([-8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8], dtype=np.int64)


def fast_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    np_, nn_ = len(pos), len(neg)
    if np_ == 0 or nn_ == 0:
        return np.nan
    r = rankdata(np.concatenate([pos, neg]), method="average")
    return float((r[:np_].sum() - np_ * (np_ + 1) * 0.5) / (np_ * nn_))


def delta_rms(x: np.ndarray, l2: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if l2:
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


def fit_cca_weights(clips, v_keys, a_keys, k: int = 192, reg: float = 0.1):
    Sv = Sa = Sva = None
    N = 0
    for c in clips:
        V = np.concatenate([c[vk] for vk in v_keys], axis=1)
        A = np.concatenate([c[ak] for ak in a_keys], axis=1)
        T = min(len(V), len(A))
        V, A = V[:T].astype(np.float64), A[:T].astype(np.float64)
        if Sv is None:
            Sv = np.zeros((V.shape[1], V.shape[1]), dtype=np.float64)
            Sa = np.zeros((A.shape[1], A.shape[1]), dtype=np.float64)
            Sva = np.zeros((V.shape[1], A.shape[1]), dtype=np.float64)
        Sv += V.T @ V
        Sa += A.T @ A
        Sva += V.T @ A
        N += T
    Sv /= N
    Sa /= N
    Sva /= N
    ev, Uv = np.linalg.eigh(Sv + reg * np.eye(Sv.shape[0]))
    ea, Ua = np.linalg.eigh(Sa + reg * np.eye(Sa.shape[0]))
    inv_v = Uv @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-8))) @ Uv.T
    inv_a = Ua @ np.diag(1.0 / np.sqrt(np.maximum(ea, 1e-8))) @ Ua.T
    U, _, Vt = np.linalg.svd(inv_v @ Sva @ inv_a, full_matrices=False)
    ke = min(k, U.shape[1], Vt.shape[0])
    return (inv_v @ U[:, :ke]).astype(np.float32), (inv_a @ Vt[:ke].T).astype(np.float32)


class SoftFloorEvNorm(nn.Module):
    """Per-clip, per-channel temporal standardization with learnable soft energy floor."""

    def __init__(self, dim: int, init_tau: float = 0.5):
        super().__init__()
        inv_sp = math.log(math.exp(init_tau) - 1.0)
        self.log_tau = nn.Parameter(torch.full((dim,), inv_sp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        mu = x.mean(dim=1, keepdim=True)
        var = ((x - mu) ** 2).mean(dim=1, keepdim=True)
        tau = F.softplus(self.log_tau)[None, None, :]
        return (x - mu) / torch.sqrt(var + tau ** 2 + 1e-6)


class NarrowConvBlock(nn.Module):
    """120ms (k=3) depthwise-separable temporal block preserving sharp +/-3f shift valleys."""

    def __init__(self, dim_in: int, dim_h: int):
        super().__init__()
        self.proj_in = nn.Linear(dim_in, dim_h)
        self.dw = nn.Conv1d(dim_h, dim_h, kernel_size=3, padding=1, groups=dim_h)
        self.pw = nn.Linear(dim_h, dim_h)
        self.norm = nn.LayerNorm(dim_h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.proj_in(x))
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(self.pw(h))
        return self.norm(h)


class ArticSyncNet(nn.Module):
    """Configurable GPU architecture for MultiVSR + VTP + MMS sync scoring."""

    def __init__(
        self,
        Wv: np.ndarray,
        Wa: np.ndarray,
        use_vtp: bool = True,
        use_cca_res: bool = True,
        use_dualgate: bool = True,
        use_evnorm: bool = True,
        use_salience: bool = True,
        k: int = 192,
        h: int = 256,
        plain_baseline: bool = False,
    ):
        super().__init__()
        self.use_vtp = use_vtp
        self.use_cca_res = use_cca_res
        self.use_dualgate = use_dualgate
        self.use_evnorm = use_evnorm
        self.use_salience = use_salience
        self.plain_baseline = plain_baseline
        self.k = Wv.shape[1] if Wv is not None else k

        if Wv is not None:
            self.register_buffer("Wv_cca", torch.from_numpy(Wv))
            self.register_buffer("Wa_cca", torch.from_numpy(Wa))
        else:
            self.register_buffer("Wv_cca", torch.zeros(1280 if use_vtp else 768, self.k))
            self.register_buffer("Wa_cca", torch.zeros(1024, self.k))

        if plain_baseline:
            # Textbook Conv1d(k=5) baseline reproducing modern/head.py style
            dv = 1280 if use_vtp else 768
            self.fv = nn.Sequential(nn.Conv1d(dv, h, 5, padding=2), nn.GELU(), nn.Dropout(0.1), nn.Conv1d(h, self.k, 1))
            self.fa = nn.Sequential(nn.Conv1d(1024, h, 5, padding=2), nn.GELU(), nn.Dropout(0.1), nn.Conv1d(h, self.k, 1))
        else:
            self.ev_mvsr = SoftFloorEvNorm(768) if use_evnorm else nn.Identity()
            self.ev_a = SoftFloorEvNorm(1024) if use_evnorm else nn.Identity()
            self.enc_mvsr = NarrowConvBlock(768, h)
            if use_vtp:
                self.ev_vtp = SoftFloorEvNorm(512) if use_evnorm else nn.Identity()
                self.enc_vtp = NarrowConvBlock(512, h)
                if use_dualgate:
                    self.gate_mlp = nn.Sequential(
                        nn.Linear(h * 2 + 2, 64),
                        nn.GELU(),
                        nn.Linear(64, 1),
                    )
                    self.res_v = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, self.k))
                else:
                    self.res_v = nn.Sequential(nn.Linear(h * 2, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, self.k))
            else:
                self.res_v = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, self.k))

            self.enc_a = NarrowConvBlock(1024, h)
            self.res_a = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, self.k))

            if use_cca_res:
                self.alpha_v = nn.Parameter(torch.tensor(0.15))
                self.alpha_a = nn.Parameter(torch.tensor(0.15))
            if use_salience:
                self.sal_v = nn.Linear(self.k, 1)
                self.sal_a = nn.Linear(self.k, 1)

        self.scale_frame = nn.Parameter(torch.tensor(math.log(12.0)))
        self.scale_clip = nn.Parameter(torch.tensor(math.log(20.0)))
        self.null_logit = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _vel(x: torch.Tensor) -> torch.Tensor:
        # Normalized frame-to-frame L2 velocity [B, T, 1]
        d = torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
        if x.shape[1] > 1:
            diff = torch.linalg.norm(x[:, 1:] - x[:, :-1], dim=-1, keepdim=True)
            med = diff.median(dim=1, keepdim=True).values.clamp(min=1e-4)
            d[:, 1:] = (diff / med).clamp(max=4.0)
        return d

    def encode_v(self, mvsr: torch.Tensor, vtp: torch.Tensor = None):
        x_cat = torch.cat([mvsr, vtp], dim=-1) if self.use_vtp else mvsr
        if self.plain_baseline:
            return F.normalize(self.fv(x_cat.transpose(1, 2)).transpose(1, 2), dim=-1), None

        hm = self.enc_mvsr(self.ev_mvsr(mvsr))
        g_mean = None
        if self.use_vtp:
            hv = self.enc_vtp(self.ev_vtp(vtp))
            if self.use_dualgate:
                dv_m = self._vel(mvsr)
                dv_v = self._vel(vtp)
                g = torch.sigmoid(self.gate_mlp(torch.cat([hm, hv, dv_m, dv_v], dim=-1)))
                g_mean = g.mean()
                fused = g * hv + (1.0 - g) * hm
            else:
                fused = torch.cat([hm, hv], dim=-1)
        else:
            fused = hm

        res = self.res_v(fused)
        if self.use_cca_res:
            base = x_cat @ self.Wv_cca
            z = base + self.alpha_v * res
        else:
            z = res
        return F.normalize(z, dim=-1), g_mean

    def encode_a(self, mms: torch.Tensor):
        if self.plain_baseline:
            return F.normalize(self.fa(mms.transpose(1, 2)).transpose(1, 2), dim=-1)
        ha = self.enc_a(self.ev_a(mms))
        res = self.res_a(ha)
        if self.use_cca_res:
            base = mms @ self.Wa_cca
            z = base + self.alpha_a * res
        else:
            z = res
        return F.normalize(z, dim=-1)

    def salience_weights(self, zv: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
        # zv, za: [B, T', k]
        if self.plain_baseline or not self.use_salience:
            return torch.full((zv.shape[0], zv.shape[1]), 1.0 / zv.shape[1], device=zv.device, dtype=zv.dtype)
        s = self.sal_v(zv).squeeze(-1) + self.sal_a(za).squeeze(-1)
        s = 3.0 * torch.tanh(s / 3.0)
        return torch.softmax(s, dim=-1)


def lag_matrix(zv: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    # zv, za: [B, T, k] -> C [B, T - 2*M, 31]
    T = zv.shape[1]
    Tq = T - 2 * M
    q = zv[:, M : T - M]  # [B, Tq, k]
    out = []
    for d in range(-M, M + 1):
        a_slice = za[:, M + d : M + d + Tq]
        out.append((q * a_slice).sum(dim=-1))
    return torch.stack(out, dim=-1)  # [B, Tq, 31]


def pool_curve(model: ArticSyncNet, zv: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
    C = lag_matrix(zv, za)  # [B, Tq, 31]
    Tq = C.shape[1]
    w = model.salience_weights(zv[:, M : M + Tq], za[:, M : M + Tq])
    return (w[:, :, None] * C).sum(dim=1)  # [B, 31]


def apply_feat_aug(mvsr: torch.Tensor, vtp: torch.Tensor, rng: np.random.Generator):
    """Timing-preserving stress augmentations in feature space."""
    B, T, _ = mvsr.shape
    m_out = mvsr.clone()
    v_out = vtp.clone() if vtp is not None else None
    idx8 = torch.tensor([i - (i % 3) for i in range(T)], device=mvsr.device, dtype=torch.long)

    for b in range(B):
        if rng.random() >= 0.5:
            continue
        # 1. Temporal hold (8 fps simulation)
        if rng.random() < 0.35:
            m_out[b] = m_out[b, idx8]
            if v_out is not None:
                v_out[b] = v_out[b, idx8]
        # 2. Low articulation attenuation + mild noise
        if rng.random() < 0.35:
            u = float(rng.uniform(0.35, 0.85))
            sig = float(rng.uniform(0.05, 0.25))
            mu_m = m_out[b].mean(dim=0, keepdim=True)
            m_out[b] = mu_m + u * (m_out[b] - mu_m) + sig * torch.randn_like(m_out[b])
            if v_out is not None:
                mu_v = v_out[b].mean(dim=0, keepdim=True)
                v_out[b] = mu_v + u * (v_out[b] - mu_v) + sig * torch.randn_like(v_out[b])
        # 3. Contiguous span occlusion simulation
        if rng.random() < 0.25:
            span = int(rng.integers(max(6, T // 5), max(10, T // 2)))
            st = int(rng.integers(0, T - span + 1))
            m_out[b, st : st + span] = 0.2 * m_out[b, st : st + span] + 0.15 * torch.randn_like(m_out[b, st : st + span])
            if v_out is not None:
                v_out[b, st : st + span] = 0.2 * v_out[b, st : st + span] + 0.15 * torch.randn_like(v_out[b, st : st + span])
    return m_out, v_out


def sample_batch(clips, rng: np.random.Generator, bs: int, dev: str, aug: bool):
    idx = rng.integers(len(clips), size=bs)
    mv_l, vt_l, mm_l, mm_sh_l, ks_l = [], [], [], [], []
    for i in idx:
        c = clips[i]
        T = c["T"]
        k = int(rng.choice(KS_SHIFT))
        lo = max(0, k)
        hi = T - WIN_L + min(0, k)
        if hi < lo:
            k = 0
            lo, hi = 0, max(0, T - WIN_L)
        s = int(rng.integers(lo, hi + 1))
        mv_l.append(c["mvsr"][s : s + WIN_L])
        vt_l.append(c["vtp"][s : s + WIN_L])
        mm_l.append(c["mms"][s : s + WIN_L])
        mm_sh_l.append(c["mms"][s - k : s - k + WIN_L])
        ks_l.append(k)
    mvsr = torch.from_numpy(np.stack(mv_l)).to(dev)
    vtp = torch.from_numpy(np.stack(vt_l)).to(dev)
    mms = torch.from_numpy(np.stack(mm_l)).to(dev)
    mms_sh = torch.from_numpy(np.stack(mm_sh_l)).to(dev)
    ks = torch.tensor(ks_l, device=dev, dtype=torch.long)
    if aug:
        mvsr, vtp = apply_feat_aug(mvsr, vtp, rng)
    return mvsr, vtp, mms, mms_sh, ks


def mp_ce(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lp = torch.log_softmax(logits, dim=-1)
    return -torch.logsumexp(lp.masked_fill(~mask, -1e4), dim=-1).mean()


def compute_loss(model: ArticSyncNet, mvsr, vtp, mms, mms_sh, ks, plain_only: bool = False):
    zv, _ = model.encode_v(mvsr, vtp if model.use_vtp else None)
    za = model.encode_a(mms)
    B, T, _ = zv.shape
    Tq = T - 2 * M

    # 1. Frame-level InfoNCE over 31 own lags + same-time cross-clip negatives
    C_own = lag_matrix(zv, za)  # [B, Tq, 31]
    q = zv[:, M : T - M]
    a_mid = za[:, M : T - M]
    C_cross = torch.einsum("btd,ctd->btc", q, a_mid)
    eye = torch.eye(B, dtype=torch.bool, device=zv.device)[:, None, :].expand(B, Tq, B)
    sf = model.scale_frame.exp().clamp(max=80.0)

    own_logits = C_own * sf
    if not plain_only:
        # Hard-negative logit emphasis on near-lags |d| in {2, 3, 4, 5}
        near = ((torch.abs(torch.arange(-M, M + 1, device=zv.device)) >= 2) & (torch.abs(torch.arange(-M, M + 1, device=zv.device)) <= 5)).float()
        own_logits = own_logits + 0.5 * near[None, None, :]

    logits_f = torch.cat([own_logits, (C_cross * sf).masked_fill(eye, -1e4)], dim=-1)
    tgt_f = torch.full((B, Tq), M, dtype=torch.long, device=zv.device)
    l_frame = F.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]), tgt_f.reshape(-1))
    if plain_only:
        return l_frame

    # 2. Clip-level multi-positive CE (pos, shifted, cyclic swap -> null)
    za_sh = model.encode_a(mms_sh)
    perm = torch.roll(torch.arange(B, device=zv.device), shifts=1)
    za_sw = za[perm]

    c_pos = pool_curve(model, zv, za)
    c_sh = pool_curve(model, zv, za_sh)
    c_sw = pool_curve(model, zv, za_sw)

    sc = model.scale_clip.exp().clamp(max=80.0)
    nul = model.null_logit.expand(B, 1)
    d_grid = torch.arange(-M, M + 1, device=zv.device)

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

    # 3. Direct ranking margin on conf_local (|d|<=3 vs swaps) and conf_loc2 (|d|<=2 vs +-3..+-5 shifts)
    loc3 = torch.abs(d_grid) <= 3
    loc2 = torch.abs(d_grid) <= 2
    p_loc3 = c_pos[:, loc3].amax(dim=-1)
    sw_loc3 = c_sw[:, loc3].amax(dim=-1)
    # Also take hardest in-batch same-clip shift in +-3..+-5
    sh_mask = (torch.abs(ks) >= 3) & (torch.abs(ks) <= 5)
    p_loc2 = c_pos[:, loc2].amax(dim=-1)
    sh_loc2 = c_sh[:, loc2].amax(dim=-1)

    l_sw_m = F.relu(0.08 - (p_loc3 - sw_loc3)).mean()
    if sh_mask.any():
        l_sh_m = F.relu(0.08 - (p_loc2[sh_mask] - sh_loc2[sh_mask])).mean()
    else:
        l_sh_m = torch.tensor(0.0, device=zv.device)

    # Extra hard negative from cross-clip curve at |d|<=3 (pick another random roll)
    perm2 = torch.roll(torch.arange(B, device=zv.device), shifts=2)
    c_sw2 = pool_curve(model, zv, za[perm2])
    l_sw_m2 = F.relu(0.08 - (p_loc3 - c_sw2[:, loc3].amax(dim=-1))).mean()

    l_margin = 0.5 * (l_sw_m + l_sw_m2) + l_sh_m
    return l_frame + 0.5 * l_clip + 2.0 * l_margin


@torch.no_grad()
def score_clip_tensors(model, zv_pos, za_list, use_salience=True, plain_baseline=False):
    # zv_pos: [T, k], za_list: list of [T, k] (pos, sh-3, sh+3, sh-5, sh+5, swaps...)
    E = 3
    T = min([zv_pos.shape[0]] + [a.shape[0] for a in za_list])
    if T <= 2 * E + 1:
        n = len(za_list)
        return np.zeros(n, np.float32), np.zeros(n, np.float32)
    zv = zv_pos[:T]
    A = torch.stack([a[:T] for a in za_list], dim=0)  # [N, T, k]
    Tq = T - 2 * E
    q = zv[E : T - E]  # [Tq, k]

    # Only lags -3..+3 needed for conf_local & conf_loc2; retain 95% of frames (E=3 boundary)
    c_list = []
    for d in range(-3, 4):
        a_sl = A[:, E + d : E + d + Tq]  # [N, Tq, k]
        c_list.append((q[None, :, :] * a_sl).sum(dim=-1))  # [N, Tq]
    C = torch.stack(c_list, dim=-1)  # [N, Tq, 7]

    if model is not None and not plain_baseline and use_salience:
        sv = model.sal_v(q).squeeze(-1)  # [Tq]
        sa = model.sal_a(A[:, E : E + Tq]).squeeze(-1)  # [N, Tq]
        s = 3.0 * torch.tanh((sv[None, :] + sa) / 3.0)
        w = torch.softmax(s, dim=-1)  # [N, Tq]
        curve = (w[:, :, None] * C).sum(dim=1)  # [N, 7]
    else:
        curve = C.mean(dim=1)  # [N, 7]

    loc3 = curve.amax(dim=-1).cpu().numpy()
    loc2 = curve[:, 1:6].amax(dim=-1).cpu().numpy()
    return loc3, loc2


def shift_tensor(a: torch.Tensor, sh: int) -> torch.Tensor:
    if sh > 0:
        return torch.cat([a[sh:], torch.zeros_like(a[:sh])], dim=0)
    return torch.cat([torch.zeros_like(a[:-sh]), a[:sh]], dim=0)


def build_donors_map(df: pd.DataFrame, uids_set: set, seed: int = 0) -> dict:
    # For modern/dev.csv: 20 deterministic same-lang cross-speaker donors matching frontier_lab.py
    by_lang_spk = {}
    for r in df.itertuples():
        if r.uid in uids_set:
            by_lang_spk.setdefault(r.lang, {}).setdefault(r.speaker, []).append(r.uid)
    out = {}
    for r in df.itertuples():
        if r.uid not in uids_set:
            continue
        rng = np.random.default_rng(int(hashlib.md5(f"{r.uid}:{seed}".encode()).hexdigest()[:8], 16))
        cand_spks = [s for s in by_lang_spk[r.lang] if s != r.speaker]
        picks = rng.choice(cand_spks, size=20, replace=len(cand_spks) < 20)
        out[r.uid] = [str(rng.choice(by_lang_spk[r.lang][sp])) for sp in picks]
    return out


def eval_dataset(name: str, df: pd.DataFrame, donors_map: dict, doses: tuple, langs: tuple,
                 encode_v_fn, za_map: dict, model, use_sal: bool, plain: bool, dev_cache: dict):
    res = {}
    tau = None
    tau2 = None
    for dose in doses:
        pos3, pos2, sh3_2, sh5_3, sh5_2, swp3, swp2 = [], [], [], [], [], [], []
        for r in df.itertuples():
            vraw = dev_cache[dose][r.uid]
            zv = encode_v_fn(vraw)
            ao = za_map[r.uid]
            d_uids = donors_map[r.uid]
            a_list = [ao, shift_tensor(ao, -3), shift_tensor(ao, 3), shift_tensor(ao, -5), shift_tensor(ao, 5)] + [za_map[d] for d in d_uids]
            l3, l2 = score_clip_tensors(model, zv, a_list, use_salience=use_sal, plain_baseline=plain)
            pos3.append(l3[0])
            pos2.append(l2[0])
            sh3_2.append(l2[1:3])
            sh5_3.append(l3[3:5])
            sh5_2.append(l2[3:5])
            darr = l3[5:]
            darr2 = l2[5:]
            if len(darr) < 20:
                darr = np.pad(darr, (0, 20 - len(darr)), constant_values=np.nan)
                darr2 = np.pad(darr2, (0, 20 - len(darr2)), constant_values=np.nan)
            swp3.append(darr[:20])
            swp2.append(darr2[:20])
        res[dose] = {
            "pos3": np.array(pos3, np.float32),
            "pos2": np.array(pos2, np.float32),
            "sh3_2": np.array(sh3_2, np.float32),
            "sh5_3": np.array(sh5_3, np.float32),
            "sh5_2": np.array(sh5_2, np.float32),
            "swp3": np.array(swp3, np.float32),
            "swp2": np.array(swp2, np.float32),
        }
    return res


def summarize_eval(res_by_dose: dict, df: pd.DataFrame, doses: tuple, langs: tuple):
    lang_arr = df["lang"].to_numpy()
    cal_arr = df["calib"].to_numpy()
    cal_en = (lang_arr == "en") & (cal_arr == "1")
    held = cal_arr == "0"

    c_res = res_by_dose["clean"]
    tau = float(np.nanquantile(c_res["swp3"][cal_en].ravel(), 0.99))
    tau2 = float(np.nanquantile(c_res["swp2"][cal_en].ravel(), 0.99))
    rows = []
    for d in doses:
        r = res_by_dose[d]
        pos_h = r["pos3"][held]
        pos2_h = r["pos2"][held]
        l_h = lang_arr[held]
        row = {"dose": d, "tau": tau, "tau2": tau2}
        row["frr_pooled"] = float(np.nanmean(pos_h < tau) * 100)
        for lg in langs:
            row[f"frr_{lg}"] = float(np.nanmean(pos_h[l_h == lg] < tau) * 100)
        nonen = [row[f"frr_{lg}"] for lg in ("ja", "ko", "zh") if f"frr_{lg}" in row]
        row["gap_nonen"] = float(np.mean(nonen) - row["frr_en"])
        row["far_en"] = float(np.nanmean(r["swp3"][(lang_arr == "en") & held].ravel() >= tau) * 100)
        row["auc_swap"] = fast_auc(pos_h, r["swp3"][held].ravel())
        row["auc_sh3"] = fast_auc(pos2_h, r["sh3_2"][held].ravel())
        row["auc_sh5"] = fast_auc(pos2_h, r["sh5_2"][held].ravel())
        row["shift5_fa"] = float(np.nanmean(r["sh5_3"][held].ravel() >= tau) * 100)
        row["shift5_fa_loc2"] = float(np.nanmean(r["sh5_2"][held].ravel() >= tau2) * 100)
        rows.append(row)
    return rows


def load_sota_vb2_scores(sota_dir: Path, vb2_df: pd.DataFrame):
    """Load cached SOTA vb2_dev CSVs aligned row-for-row with vb2_df for exact paired bootstrap."""
    uid_order = {u: i for i, u in enumerate(vb2_df["uid"])}
    arm_files = {
        "avh_base_en": ["avh_base_en_vb2_dev.csv"],
        "avhz_en_L2": ["avhz_en_L2_vb2_dev.csv"],
        "synchformer_as": ["synchformer_as_vb2_dev.csv"],
        "delta_cos": ["delta_cos_vb2_dev.csv"],
        "lagj_no_lagnet": ["lagj_no_lagnet_s0_vb2_dev.csv", "lagj_no_lagnet_s1_vb2_dev.csv", "lagj_no_lagnet_s2_vb2_dev.csv"],
    }
    cond_map = {"clean": "v_null", "fps8": "v_fps8", "occ75": "v_occ75"}
    out = {}
    N = len(vb2_df)
    for arm, fns in arm_files.items():
        seed_res = []
        for fn in fns:
            fp = sota_dir / fn
            if not fp.exists():
                continue
            df = pd.read_csv(fp, dtype={"uid": str, "calib": str})
            has_loc2 = "conf_loc2" in df.columns and df["conf_loc2"].notna().any()
            r_arm = {}
            for d_our, d_csv in cond_map.items():
                g = df[df["cond"] == d_csv]
                pos3 = np.full(N, np.nan, np.float32)
                pos2 = np.full(N, np.nan, np.float32)
                sh5_2 = np.full((N, 2), np.nan, np.float32)
                sh5_3 = np.full((N, 2), np.nan, np.float32)
                swp3 = np.full((N, 20), np.nan, np.float32)
                swp2 = np.full((N, 20), np.nan, np.float32)
                for u, ug in g.groupby("uid"):
                    if u not in uid_order:
                        continue
                    i = uid_order[u]
                    p = ug[ug["pair"] == "pos"]
                    if len(p):
                        pos3[i] = float(p["conf_local"].iloc[0])
                        pos2[i] = float(p["conf_loc2"].iloc[0]) if has_loc2 else pos3[i]
                    s5 = ug[ug["pair"].isin(["shift_-5", "shift_5"])].sort_values("shift_frames")
                    if len(s5) >= 2:
                        sh5_3[i, :2] = s5["conf_local"].to_numpy()[:2]
                        sh5_2[i, :2] = s5["conf_loc2"].to_numpy()[:2] if has_loc2 else sh5_3[i, :2]
                    sw_rows = ug[ug["pair"] == "swap"]
                    sw = sw_rows["conf_local"].to_numpy()
                    sw2 = sw_rows["conf_loc2"].to_numpy() if has_loc2 else sw
                    k = min(20, len(sw))
                    swp3[i, :k] = sw[:k]
                    swp2[i, :k] = sw2[:k]
                r_arm[d_our] = {"pos3": pos3, "pos2": pos2, "sh5_2": sh5_2, "sh5_3": sh5_3, "swp3": swp3, "swp2": swp2}
            seed_res.append(r_arm)
        if seed_res:
            out[arm] = seed_res
    return out


def eval_vb2_on_indices(raw_seeds: list, df: pd.DataFrame, idx_by_stratum: dict, spk_arr: np.ndarray):
    """Evaluate seed-averaged metrics on a speaker-resampled index set for VB2."""
    cal_idx = idx_by_stratum[("en", "1")]
    held_idx = np.concatenate([idx_by_stratum[(l, "0")] for l in LANGS_VB2])
    held_lang = np.concatenate([np.full(len(idx_by_stratum[(l, "0")]), l) for l in LANGS_VB2])

    seed_vals = []
    for sr in raw_seeds:
        c = sr["clean"]
        tau = float(np.nanquantile(c["swp3"][cal_idx].ravel(), 0.99))
        tau2 = float(np.nanquantile(c["swp2"][cal_idx].ravel(), 0.99))
        m = {}
        for d in ("clean", "fps8", "occ75"):
            r = sr[d]
            p3 = r["pos3"][held_idx]
            p2 = r["pos2"][held_idx]
            m[f"{d}_pool"] = float(np.nanmean(p3 < tau) * 100)
            for lg in LANGS_VB2:
                m[f"{d}_{lg}"] = float(np.nanmean(p3[held_lang == lg] < tau) * 100)
            m[f"{d}_gap"] = float(np.mean([m[f"{d}_ja"], m[f"{d}_ko"], m[f"{d}_zh"]]) - m[f"{d}_en"])
            m[f"{d}_sh5"] = fast_auc(p2, r["sh5_2"][held_idx].ravel())
            m[f"{d}_sh5_fa"] = float(np.nanmean(r["sh5_3"][held_idx].ravel() >= tau) * 100)
            m[f"{d}_sh5_fa2"] = float(np.nanmean(r["sh5_2"][held_idx].ravel() >= tau2) * 100)
        seed_vals.append(m)
    keys = seed_vals[0].keys()
    return {k: float(np.mean([sv[k] for sv in seed_vals])) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--out", default="/scratch/tanmay.mohan.ug24/indicsync_v2/factorsync/articsync_p1")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    t_start = time.time()
    W = Path(args.work)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ArticSync-P1 device={dev} steps={args.steps} n_boot={args.n_boot}", flush=True)

    core = W / "modern/feats_core"
    tr_df = pd.read_csv(W / "modern/train.csv", dtype=str)
    mod_df = pd.read_csv(W / "modern/dev.csv", dtype=str)
    en_spks = sorted(mod_df[mod_df["lang"] == "en"]["speaker"].unique())
    cal_spks = set(en_spks[::2])
    mod_df["calib"] = np.where((mod_df["lang"] == "en") & (mod_df["speaker"].isin(cal_spks)), "1", "0")
    vb2_df = pd.read_csv(W / "factorsync/manifests/eval_vb2_dev.csv", dtype=str)

    # 1. Hygiene checks
    assert_zero_split_b(mod_df["speaker"].unique())
    assert_zero_split_b(vb2_df["speaker_id"].unique())
    tr_spks = set(tr_df["speaker"])
    mod_raw_spks = {s.replace("voxblink2:", "") for s in mod_df["speaker"]}
    vb2_raw_spks = set(vb2_df["speaker_id"])
    assert tr_spks.isdisjoint(set(mod_df["speaker"])) and tr_spks.isdisjoint(mod_raw_spks)
    assert tr_spks.isdisjoint(vb2_raw_spks)
    print(f"Hygiene OK: train={len(tr_df)} mod_dev={len(mod_df)} vb2_dev={len(vb2_df)} Split-B=0", flush=True)

    # 2. Load cached training clips once into RAM
    tr_clips = []
    for r in tr_df.itertuples():
        fc, fa = core / f"{r.uid}__clean.npz", core / f"{r.uid}__audio.npz"
        if not (fc.exists() and fa.exists()):
            continue
        zc, za = np.load(fc), np.load(fa)
        if not all(k in zc for k in ("mvsr", "vtp")) or "mms" not in za:
            continue
        T = min(len(zc["mvsr"]), len(zc["vtp"]), len(za["mms"]))
        if T >= WIN_L:
            tr_clips.append({
                "uid": r.uid,
                "spk": r.speaker,
                "T": T,
                "mvsr": delta_rms(zc["mvsr"][:T]),
                "vtp": delta_rms(zc["vtp"][:T]),
                "mms": delta_rms(za["mms"][:T]),
            })
    print(f"Loaded train_clips={len(tr_clips)} in {time.time()-t_start:.1f}s", flush=True)

    # 3. Preload mod_dev audio and dose video once into RAM (fast!)
    t_load = time.time()
    mod_aud = {}
    for r in mod_df.itertuples():
        za = np.load(core / f"{r.uid}__audio.npz")
        mod_aud[r.uid] = delta_rms(za["mms"])

    mod_vid = {d: {} for d in DOSES_MOD}
    for d in DOSES_MOD:
        for r in mod_df.itertuples():
            zc = np.load(core / f"{r.uid}__{d}.npz")
            mod_vid[d][r.uid] = (delta_rms(zc["mvsr"]), delta_rms(zc["vtp"]))

    # Donors for vb2_dev and mod_dev
    vb2_donors = {
        r.uid: [d for d in str(r.donors).split(";") if d in mod_aud][:20]
        for r in vb2_df.itertuples()
    }
    mod_donors = build_donors_map(mod_df, set(mod_df["uid"]), seed=42)
    print(f"Preloaded all dev audio/video features ({len(DOSES_MOD)} doses) in {time.time()-t_load:.1f}s", flush=True)

    # Arm definitions
    ARMS = [
        ("cca_mvsr_mms",      dict(kind="cca", use_vtp=False)),
        ("cca_mvsr_vtp_mms",  dict(kind="cca", use_vtp=True)),
        ("gpu_plain_mvsr",    dict(kind="gpu", use_vtp=False, use_cca_res=False, use_dualgate=False, use_evnorm=False, use_salience=False, feat_aug=False, plain_baseline=True)),
        ("gpu_cca_res_mvsr",  dict(kind="gpu", use_vtp=False, use_cca_res=True,  use_dualgate=False, use_evnorm=True,  use_salience=True,  feat_aug=True,  plain_baseline=False)),
        ("gpu_full",          dict(kind="gpu", use_vtp=True,  use_cca_res=True,  use_dualgate=True,  use_evnorm=True,  use_salience=True,  feat_aug=True,  plain_baseline=False)),
        ("abl_no_cca_res",    dict(kind="gpu", use_vtp=True,  use_cca_res=False, use_dualgate=True,  use_evnorm=True,  use_salience=True,  feat_aug=True,  plain_baseline=False)),
        ("abl_no_dualgate",   dict(kind="gpu", use_vtp=True,  use_cca_res=True,  use_dualgate=False, use_evnorm=True,  use_salience=True,  feat_aug=True,  plain_baseline=False)),
        ("abl_no_salience",   dict(kind="gpu", use_vtp=True,  use_cca_res=True,  use_dualgate=True,  use_evnorm=True,  use_salience=False, feat_aug=True,  plain_baseline=False)),
        ("abl_no_feataug",    dict(kind="gpu", use_vtp=True,  use_cca_res=True,  use_dualgate=True,  use_evnorm=True,  use_salience=True,  feat_aug=False, plain_baseline=False)),
    ]

    all_spks = sorted({c["spk"] for c in tr_clips})
    vb2_raw_store = {}
    mod_raw_store = {}
    vb2_summary_rows = []
    mod_summary_rows = []

    for arm_name, cfg in ARMS:
        t_arm = time.time()
        seeds = [0] if cfg["kind"] == "cca" else [0, 1, 2]
        vb2_raw_store[arm_name] = []
        mod_raw_store[arm_name] = []
        seed_vb2_rows = []
        seed_mod_rows = []

        for seed in seeds:
            if cfg["kind"] == "cca":
                vkeys = ["mvsr", "vtp"] if cfg["use_vtp"] else ["mvsr"]
                k_cca = 160 if cfg["use_vtp"] else 128
                Wv, Wa = fit_cca_weights(tr_clips, vkeys, ["mms"], k=k_cca, reg=0.1)
                Wv_t = torch.from_numpy(Wv).to(dev)
                Wa_t = torch.from_numpy(Wa).to(dev)
                model = None
                use_sal, plain = False, True

                def enc_a_fn(u):
                    at = torch.from_numpy(mod_aud[u]).to(dev)
                    return F.normalize(at @ Wa_t, dim=-1)

                def enc_v_fn(pair):
                    mv, vt = pair
                    X = np.concatenate([mv, vt], axis=1) if cfg["use_vtp"] else mv
                    xt = torch.from_numpy(X).to(dev)
                    return F.normalize(xt @ Wv_t, dim=-1)
            else:
                rng_sp = np.random.default_rng(100 + seed)
                perm_sp = rng_sp.permutation(all_spks)
                n_val = max(4, int(0.10 * len(all_spks)))
                val_spks = set(perm_sp[:n_val])
                fit_sub = [c for c in tr_clips if c["spk"] not in val_spks]
                val_sub = [c for c in tr_clips if c["spk"] in val_spks]

                vkeys = ["mvsr", "vtp"] if cfg["use_vtp"] else ["mvsr"]
                Wv, Wa = fit_cca_weights(fit_sub, vkeys, ["mms"], k=192, reg=0.1) if cfg["use_cca_res"] else (None, None)

                torch.manual_seed(seed)
                np.random.seed(seed)
                rng_tr = np.random.default_rng(1000 + seed)
                rng_va = np.random.default_rng(9999)

                model = ArticSyncNet(
                    Wv=Wv, Wa=Wa,
                    use_vtp=cfg["use_vtp"],
                    use_cca_res=cfg["use_cca_res"],
                    use_dualgate=cfg["use_dualgate"],
                    use_evnorm=cfg["use_evnorm"],
                    use_salience=cfg["use_salience"],
                    k=192, h=256,
                    plain_baseline=cfg["plain_baseline"],
                ).to(dev)

                # Separate weight decay: heavier WD on residual MLPs if CCA-Res
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2 if cfg["use_cca_res"] else 1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
                val_batches = [sample_batch(val_sub, rng_va, min(32, len(val_sub)), dev, aug=False) for _ in range(8)]

                best_val = 1e9
                best_sd = None
                for step in range(1, args.steps + 1):
                    model.train()
                    mvsr_b, vtp_b, mms_b, mms_sh_b, ks_b = sample_batch(fit_sub, rng_tr, args.bs, dev, aug=cfg["feat_aug"])
                    loss = compute_loss(model, mvsr_b, vtp_b, mms_b, mms_sh_b, ks_b, plain_only=cfg["plain_baseline"])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()

                    if step % 150 == 0 or step == args.steps:
                        model.eval()
                        with torch.no_grad():
                            vl = np.mean([
                                compute_loss(model, *vb, plain_only=cfg["plain_baseline"]).item()
                                for vb in val_batches
                            ])
                        if vl < best_val:
                            best_val = vl
                            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
                model.eval()
                use_sal, plain = cfg["use_salience"], cfg["plain_baseline"]

                if cfg["use_cca_res"]:
                    av, aa = float(model.alpha_v.item()), float(model.alpha_a.item())
                    print(f"    [{arm_name:18s} s{seed}] best_val={best_val:.4f} alpha=({av:.3f},{aa:.3f})", flush=True)
                else:
                    print(f"    [{arm_name:18s} s{seed}] best_val={best_val:.4f}", flush=True)

                def enc_a_fn(u):
                    at = torch.from_numpy(mod_aud[u]).to(dev).unsqueeze(0)
                    with torch.no_grad():
                        return model.encode_a(at)[0]

                def enc_v_fn(pair):
                    mv, vt = pair
                    mt = torch.from_numpy(mv).to(dev).unsqueeze(0)
                    vt_t = torch.from_numpy(vt).to(dev).unsqueeze(0)
                    with torch.no_grad():
                        z, _ = model.encode_v(mt, vt_t if cfg["use_vtp"] else None)
                        return z[0]

            # Encode audio once for this arm+seed across all union uids
            za_cache = {u: enc_a_fn(u) for u in mod_aud}

            # Evaluate VB2 Dev (574 clips)
            r_vb2 = eval_dataset("vb2_dev", vb2_df, vb2_donors, DOSES_VB2, LANGS_VB2,
                                 enc_v_fn, za_cache, model, use_sal, plain, mod_vid)
            vb2_raw_store[arm_name].append(r_vb2)
            seed_vb2_rows.extend(summarize_eval(r_vb2, vb2_df, DOSES_VB2, LANGS_VB2))

            # Evaluate full 5-language modern/dev (1070 clips)
            r_mod = eval_dataset("modern_dev", mod_df, mod_donors, DOSES_MOD, LANGS_MOD,
                                 enc_v_fn, za_cache, model, use_sal, plain, mod_vid)
            mod_raw_store[arm_name].append(r_mod)
            seed_mod_rows.extend(summarize_eval(r_mod, mod_df, DOSES_MOD, LANGS_MOD))

        vdf = pd.DataFrame(seed_vb2_rows).groupby("dose", as_index=False).mean(numeric_only=True)
        vdf.insert(0, "arm", arm_name)
        vb2_summary_rows.append(vdf)

        mdf = pd.DataFrame(seed_mod_rows).groupby("dose", as_index=False).mean(numeric_only=True)
        mdf.insert(0, "arm", arm_name)
        mod_summary_rows.append(mdf)

        c_v = vdf[vdf["dose"] == "clean"].iloc[0]
        deg_v = vdf[vdf["dose"].isin(["fps8", "crf40", "occ75"])].mean(numeric_only=True)
        print(f"  => [{arm_name:18s}] VB2 clean: pool={c_v['frr_pooled']:4.2f}% en={c_v['frr_en']:4.2f}% ja={c_v['frr_ja']:4.2f}% gap={c_v['gap_nonen']:+5.2f}pp sh5={c_v['auc_sh5']:.3f} sh5_fa2={c_v['shift5_fa_loc2']:4.1f}% | deg_pool={deg_v['frr_pooled']:4.2f}% max_far={vdf['far_en'].max():4.2f}% ({time.time()-t_arm:.1f}s)", flush=True)

    vb2_lb = pd.concat(vb2_summary_rows, ignore_index=True)
    mod_lb = pd.concat(mod_summary_rows, ignore_index=True)
    vb2_lb.to_csv(out_dir / "vb2_leaderboard.csv", index=False)
    mod_lb.to_csv(out_dir / "modern_dev_leaderboard.csv", index=False)

    # 4. Exact Paired Speaker-Clustered Bootstrap on eval_vb2_dev (B=1000)
    print(f"\nRunning paired B={args.n_boot} speaker bootstrap on eval_vb2_dev vs SOTA baselines...", flush=True)
    sota_raw = load_sota_vb2_scores(W / "syncjudge/csv", vb2_df)
    combined_raw = {**vb2_raw_store, **sota_raw}

    spk_meta = vb2_df.groupby("speaker_id")[["lang", "calib"]].first()
    strata = {}
    spk_clips = {}
    for (lg, cb), grp in spk_meta.groupby(["lang", "calib"]):
        spks = sorted(grp.index.tolist())
        strata[(lg, cb)] = spks
        for sp in spks:
            spk_clips[sp] = np.where(vb2_df["speaker_id"].to_numpy() == sp)[0]

    # Point strata indices (no resample)
    pt_idx = {k: np.concatenate([spk_clips[sp] for sp in spks]) for k, spks in strata.items()}
    rng_b = np.random.default_rng(20261129)
    draws = []
    for _ in range(args.n_boot):
        d_idx = {}
        for k_st, spks in strata.items():
            pick = rng_b.choice(spks, size=len(spks), replace=True)
            d_idx[k_st] = np.concatenate([spk_clips[sp] for sp in pick])
        draws.append(d_idx)

    # Select candidates & refs
    cand_arms = ["gpu_full", "gpu_cca_res_mvsr", "cca_mvsr_vtp_mms", "cca_mvsr_mms"]
    ref_arms = ["avh_base_en", "avhz_en_L2", "lagj_no_lagnet", "synchformer_as", "delta_cos", "cca_mvsr_vtp_mms"]
    eval_arms = sorted(set(cand_arms + [r for r in ref_arms if r in combined_raw]))

    pt_metrics = {a: eval_vb2_on_indices(combined_raw[a], vb2_df, pt_idx, vb2_df["speaker_id"].to_numpy()) for a in eval_arms}
    boot_metrics = {a: [eval_vb2_on_indices(combined_raw[a], vb2_df, dr, vb2_df["speaker_id"].to_numpy()) for dr in draws] for a in eval_arms}

    ci_metrics = [
        "clean_pool", "clean_ja", "clean_gap", "clean_sh5", "clean_sh5_fa", "clean_sh5_fa2",
        "fps8_pool", "fps8_ja", "fps8_sh5",
        "occ75_pool", "occ75_ja", "occ75_sh5",
    ]
    ci_rows = []
    for cand in cand_arms:
        for ref in ref_arms:
            if cand == ref or ref not in combined_raw:
                continue
            for m in ci_metrics:
                d_pt = pt_metrics[cand][m] - pt_metrics[ref][m]
                diffs = np.array([boot_metrics[cand][b][m] - boot_metrics[ref][b][m] for b in range(args.n_boot)])
                lo, hi = np.nanquantile(diffs, [0.025, 0.975])
                ci_rows.append(dict(
                    cand=cand, ref=ref, metric=m,
                    val_cand=pt_metrics[cand][m], val_ref=pt_metrics[ref][m],
                    diff=d_pt, ci_lo=float(lo), ci_hi=float(hi),
                ))
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(out_dir / "vb2_paired_ci.csv", index=False)

    print("\n=== KEY PAIRED CONTRASTS ON eval_vb2_dev (gpu_full vs SOTA & CCA) ===")
    show_ci = ci_df[ci_df["cand"] == "gpu_full"]
    for r in show_ci.itertuples():
        print(f"  vs {r.ref:15s} | {r.metric:12s} | cand={r.val_cand:6.3f} ref={r.val_ref:6.3f} diff={r.diff:+7.3f} [{r.ci_lo:+7.3f}, {r.ci_hi:+7.3f}]")

    # 5. Speaker-permuted language check on gpu_full (mod_dev clean & occ75)
    rng_p = np.random.default_rng(777)
    mod_spks = mod_df.groupby("speaker")["lang"].first()
    perm_langs = rng_p.permutation(mod_spks.to_numpy())
    spk2perm = dict(zip(mod_spks.index, perm_langs))
    perm_arr = mod_df["speaker"].map(spk2perm).to_numpy()
    cal_m = (mod_df["lang"] == "en") & (mod_df["calib"] == "1")
    held_m = (mod_df["calib"] == "0").to_numpy()
    perm_rows = []
    for d in ("clean", "occ75"):
        frr_by_l = {lg: [] for lg in LANGS_MOD}
        for sr in mod_raw_store["gpu_full"]:
            tau_c = float(np.nanquantile(mod_raw_store["gpu_full"][0]["clean"]["swp3"][cal_m].ravel(), 0.99))
            tau_s = float(np.nanquantile(sr["clean"]["swp3"][cal_m].ravel(), 0.99))
            for lg in LANGS_MOD:
                frr_by_l[lg].append(float(np.nanmean(sr[d]["pos3"][held_m & (perm_arr == lg)] < tau_s) * 100))
        for lg in LANGS_MOD:
            perm_rows.append(dict(arm="gpu_full", dose=d, lang_perm=lg, frr_perm=float(np.mean(frr_by_l[lg]))))
    pd.DataFrame(perm_rows).to_csv(out_dir / "permuted_check.csv", index=False)
    print(f"ARTICSYNC_P1_DONE total_sec={time.time()-t_start:.1f} out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
