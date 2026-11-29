"""CPU-only Frontier Bet Screening Lab on cached modern + SyncNet feature representations.

Evaluates 22 zero-train signal/subspace/surrogate bets, closed-form analytic CCAs, and a
1-frame-sharp hard-shift contrastive MLP on identical 1,070 5-language dev clips x 6 doses
(clean, null18, fps8, crf40, occ75, occfh75) with strict zero Split-B access and speaker-disjoint
English training (941 clips). Runs paired B=1000 bootstrap CIs + permuted check on top winners.
"""
import argparse
import hashlib
import json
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

LAGS = np.arange(-15, 16, dtype=np.int64)
SEARCH_LOC = 3
SEARCH_SH = 2
SHIFTS = (-5, -3, 3, 5)
DOSES = ("clean", "null18", "fps8", "crf40", "occ75", "occfh75")
LANGS = ("en", "hi", "ja", "ko", "zh")
NONEN = ("ja", "ko", "zh")
FAR_MASK = np.abs(LAGS) >= 6  # 20 out-of-sync far lags for clip-internal null Z-score


def fast_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]), method="average")
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) * 0.5) / (n_p * n_n))


def delta_rms(x: np.ndarray, l2: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if l2:
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)
    x = x - x.mean(axis=0, keepdims=True)
    rms = np.sqrt((x ** 2).sum(axis=1).mean()) + 1e-6
    return x / rms


def diff_stream(x: np.ndarray) -> np.ndarray:
    x = delta_rms(x, l2=True)
    dx = np.zeros_like(x)
    dx[1:] = x[1:] - x[:-1]
    dx[0] = dx[1]
    rms = np.sqrt((dx ** 2).sum(axis=1).mean()) + 1e-6
    return dx / rms


def state_innov_stream(x: np.ndarray) -> np.ndarray:
    return np.concatenate([delta_rms(x, l2=True), diff_stream(x)], axis=1)


def bandpass_stream(x: np.ndarray, fps: float = 25.0, flo: float = 1.2, fhi: float = 8.0) -> np.ndarray:
    z = delta_rms(x, l2=True)
    T = z.shape[0]
    freqs = np.fft.rfftfreq(T, d=1.0 / fps)
    mask = ((freqs >= flo) & (freqs <= fhi)).astype(np.float32)[:, None]
    zf = np.fft.rfft(z, axis=0) * mask
    out = np.fft.irfft(zf, n=T, axis=0).astype(np.float32)
    rms = np.sqrt((out ** 2).sum(axis=1).mean()) + 1e-6
    return out / rms


def assert_zero_split_b(df: pd.DataFrame):
    vb = df[df["dataset"] == "voxblink2"]
    raw_spk = vb["speaker"].str.replace(r"^voxblink2:", "", regex=True)
    leaks = [s for s in raw_spk.unique() if int(hashlib.sha1(s.encode()).hexdigest(), 16) % 2 == 1]
    assert not leaks, f"SPLIT B LEAK DETECTED: {leaks[:5]}"


def load_cache(work: Path):
    core = work / "modern" / "feats_core"
    pe = work / "modern" / "feats_pe"
    tr_df = pd.read_csv(work / "modern" / "train.csv", dtype=str)
    dev_df = pd.read_csv(work / "modern" / "dev.csv", dtype=str)
    assert_zero_split_b(dev_df)
    assert set(tr_df["speaker"]).isdisjoint(set(dev_df["speaker"])), "Train/dev speaker leak!"

    def load_npz_pair(uid: str, suf: str):
        fc, fp = core / f"{uid}__{suf}.npz", pe / f"{uid}__{suf}.npz"
        if not (fc.exists() and fp.exists()):
            return None
        d = {}
        with np.load(fc) as z1:
            for k in z1.files:
                if k != "mvsr_lang":
                    d[k] = z1[k].astype(np.float32)
        with np.load(fp) as z2:
            for k in z2.files:
                d[k] = z2[k].astype(np.float32)
        return d

    tr_clips = []
    for r in tr_df.itertuples():
        aud = load_npz_pair(r.uid, "audio")
        vid = load_npz_pair(r.uid, "clean")
        if aud and vid and all(k in aud for k in ("sn_a", "mms", "pe_a")) and all(k in vid for k in ("sn_v", "vtp", "mvsr", "pe_v")):
            T = min(len(aud["mms"]), len(vid["mvsr"]))
            if T >= 60:
                tr_clips.append((r.uid, {k: v[:T] for k, v in vid.items()}, {k: v[:T] for k, v in aud.items()}))

    dev_aud = {}
    valid_rows = []
    for r in dev_df.itertuples():
        aud = load_npz_pair(r.uid, "audio")
        if aud and all(k in aud for k in ("sn_a", "mms", "pe_a")):
            dev_aud[r.uid] = aud
            valid_rows.append(r)
    dev_clean_df = pd.DataFrame([r._asdict() for r in valid_rows]).drop(columns=["Index"], errors="ignore")

    # Deterministic 50/50 English calibration split by speaker
    en_spks = sorted(dev_clean_df[dev_clean_df.lang == "en"]["speaker"].unique())
    cal_spks = set(en_spks[::2])
    dev_clean_df["calib"] = np.where((dev_clean_df.lang == "en") & (dev_clean_df.speaker.isin(cal_spks)), "1", "0")

    # Seeded 20 same-language other-speaker swap donors per clip
    donors_map = {}
    for r in dev_clean_df.itertuples():
        pool = dev_clean_df[(dev_clean_df.lang == r.lang) & (dev_clean_df.speaker != r.speaker)].uid.to_numpy()
        rs = np.random.default_rng(int(hashlib.md5(r.uid.encode()).hexdigest()[:8], 16))
        donors_map[r.uid] = list(rs.choice(pool, size=min(20, len(pool)), replace=False))

    print(f"Loaded train={len(tr_clips)}/941 dev={len(dev_clean_df)}/1070 calib_en_spks={len(cal_spks)}/{len(en_spks)}", flush=True)
    return tr_clips, dev_clean_df, dev_aud, donors_map, load_npz_pair


# -------------------- Analytic Regularized CCA & Sharp MLP --------------------

def fit_analytic_cca(V_list, A_list, out_dim=128, reg=1e-2, scale_by_s=False):
    """Exact whitened SVD CCA over concatenated normalized frame pairs."""
    V = np.concatenate(V_list, axis=0).astype(np.float64)
    A = np.concatenate(A_list, axis=0).astype(np.float64)
    N = V.shape[0]
    V -= V.mean(axis=0, keepdims=True)
    A -= A.mean(axis=0, keepdims=True)
    Cvv = (V.T @ V) / N + reg * np.eye(V.shape[1])
    Caa = (A.T @ A) / N + reg * np.eye(A.shape[1])
    Cva = (V.T @ A) / N

    ev_v, U_v = np.linalg.eigh(Cvv)
    ev_a, U_a = np.linalg.eigh(Caa)
    inv_half_v = U_v @ np.diag(1.0 / np.sqrt(np.maximum(ev_v, 1e-8))) @ U_v.T
    inv_half_a = U_a @ np.diag(1.0 / np.sqrt(np.maximum(ev_a, 1e-8))) @ U_a.T

    M = inv_half_v @ Cva @ inv_half_a
    U, S, Wt = np.linalg.svd(M, full_matrices=False)
    k = min(out_dim, len(S))
    Pv = (inv_half_v @ U[:, :k]).astype(np.float32)
    Pa = (inv_half_a @ Wt[:k, :].T).astype(np.float32)
    w = np.sqrt(np.maximum(S[:k], 1e-6)).astype(np.float32) if scale_by_s else np.ones(k, dtype=np.float32)
    return Pv, Pa, w, float(S[:16].mean())


class SharpMLP(nn.Module):
    """1-frame-sharp linear+GELU+linear encoder (kernel_size=1, zero temporal blur)."""

    def __init__(self, dv, da, hid=256, out=128):
        super().__init__()
        self.fv = nn.Sequential(nn.Linear(dv, hid), nn.GELU(), nn.Dropout(0.1), nn.Linear(hid, out))
        self.fa = nn.Sequential(nn.Linear(da, hid), nn.GELU(), nn.Dropout(0.1), nn.Linear(hid, out))
        self.raw_tau = nn.Parameter(torch.tensor(0.0))

    def tau(self):
        return 0.05 + 0.35 * torch.sigmoid(self.raw_tau)

    def forward_v(self, v):
        return F.normalize(self.fv(v), dim=-1)

    def forward_a(self, a):
        return F.normalize(self.fa(a), dim=-1)


def train_sharp_mlp(tr_clips, steps=450, bs=24, L=50, seed=0):
    """Train 1-frame-sharp contrastive MLP on [mvsr, pe_v] + d vs [mms, pe_a] + d with +-3,+-5 hard shifts."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Precompute concatenated state+innovation streams on train clips
    v_tr, a_tr = [], []
    for _, vid, aud in tr_clips:
        v_cat = np.concatenate([state_innov_stream(vid["mvsr"]), state_innov_stream(vid["pe_v"])], axis=1)
        a_cat = np.concatenate([state_innov_stream(aud["mms"]), state_innov_stream(aud["pe_a"])], axis=1)
        v_tr.append(torch.from_numpy(v_cat))
        a_tr.append(torch.from_numpy(a_cat))

    dv, da = v_tr[0].shape[1], a_tr[0].shape[1]
    model = SharpMLP(dv, da, hid=256, out=128)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sh_list = np.array([-5, -3, 0, 3, 5], dtype=np.int64)
    n_lag = len(LAGS)

    t0 = time.time()
    for step in range(1, steps + 1):
        picks = rng.integers(0, len(v_tr), size=bs)
        Vb, Ab = [], []
        for idx in picks:
            vv, aa = v_tr[idx], a_tr[idx]
            s = int(rng.integers(15, len(vv) - L - 15))
            Vb.append(vv[s : s + L])
            Ab.append(aa[s - 15 : s + L + 15])  # [L+30, da]
        V = torch.stack(Vb, dim=0)  # [B, L, dv]
        A = torch.stack(Ab, dim=0)  # [B, L+30, da]

        zv = model.forward_v(V)  # [B, L, 128]
        za = model.forward_a(A)  # [B, L+30, 128]
        tau = model.tau()

        # 31-lag offset CE on aligned pairs
        a_win = za.unfold(1, n_lag, 1).permute(0, 1, 3, 2)  # [B, L, 31, 128]
        cos_lag = (zv.unsqueeze(2) * a_win).sum(dim=-1).mean(dim=1) / tau  # [B, 31]
        tgt_off = torch.full((bs,), 15, dtype=torch.long)
        loss_off = F.cross_entropy(cos_lag, tgt_off)

        # In-batch cross-clip swap at offset 0
        za_0 = za[:, 15 : 15 + L]  # [B, L, 128]
        swap_sim = torch.einsum("btd,mtd->bm", zv, za_0) / (L * tau)
        tgt_sw = torch.arange(bs)
        loss_sw = 0.5 * (F.cross_entropy(swap_sim, tgt_sw) + F.cross_entropy(swap_sim.T, tgt_sw))

        # Explicit 5-way hard-shift contrastive loss (-5, -3, 0, +3, +5)
        a_sh = torch.stack([za[:, 15 + sh : 15 + L + sh] for sh in sh_list], dim=1)  # [B, 5, L, 128]
        sh_sim = (zv.unsqueeze(1) * a_sh).sum(dim=-1).mean(dim=-1) / tau  # [B, 5]
        loss_sh = F.cross_entropy(sh_sim, torch.full((bs,), 2, dtype=torch.long))

        loss = 0.4 * loss_off + 0.4 * loss_sw + 0.4 * loss_sh
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    print(f"Trained SharpMLP ({dv}->{da}->128) in {time.time() - t0:.1f}s final_loss={float(loss):.4f}", flush=True)
    model.eval()
    return model


# -------------------- Vectorized Lag Curve Computations --------------------

def curve_dot_or_l2(v: torch.Tensor, A: torch.Tensor, shifts: np.ndarray, metric: str = "cos") -> np.ndarray:
    """v [T, d], A [K, T, d], shifts [K] -> [K, 31] curves."""
    T = v.shape[0]
    K = A.shape[0]
    out = np.full((K, len(LAGS)), np.nan, dtype=np.float32)
    for k in range(K):
        sh = int(shifts[k])
        lo, hi = 15 + max(0, -sh), T - 15 - max(0, sh)
        if hi - lo < 10:
            continue
        vv = v[lo:hi]  # [n, d]
        # Stack all 31 shifted windows: [31, n, d]
        aa = torch.stack([A[k, lo + sh + int(lag) : hi + sh + int(lag)] for lag in LAGS], dim=0)
        if metric == "cos":
            out[k] = (vv.unsqueeze(0) * aa).sum(dim=-1).mean(dim=1).numpy()
        else:
            out[k] = -torch.linalg.norm(vv.unsqueeze(0) - aa, dim=-1).mean(dim=1).numpy()
    return out


def curve_gcc_phat(v_np: np.ndarray, a_np: np.ndarray, shifts: np.ndarray, eps_rel: float = 1e-3) -> np.ndarray:
    """Vector-valued Neural GCC-PHAT cross-correlation over lags -15..15."""
    T, _ = v_np.shape
    nfft = 256
    Vf = np.fft.rfft(v_np, n=nfft, axis=0)  # [F, d]
    K = a_np.shape[0]
    out = np.full((K, len(LAGS)), np.nan, dtype=np.float32)
    lag_idx = (LAGS - shifts[:, None])  # Wait: positive lag aligns v[t] with a[t+lag] -> lag_r = acorr[t] vs v[t]
    for k in range(K):
        sh = int(shifts[k])
        # Shift a_np[k] cleanly in time by zero-padding window [-15..15] equivalent
        lo, hi = 15 + max(0, -sh), T - 15 - max(0, sh)
        if hi - lo < 10:
            continue
        vv = v_np[lo:hi]
        aa = a_np[k, lo + sh - 15 : hi + sh + 15]
        # Pad vv with zeros inside nfft so correlation at lag l matches inner product / len
        Vf_k = np.fft.rfft(vv, n=nfft, axis=0)
        # We want sum_t vv[t] * a_k[lo+sh+t+lag], equivalent to irfft(conj(Vf_k) * Af_k) at index (15+lag)
        Af_k = np.fft.rfft(aa, n=nfft, axis=0)
        R = (np.conj(Vf_k) * Af_k).sum(axis=1)
        med = float(np.median(np.abs(R))) + 1e-8
        P = R / (np.abs(R) + eps_rel * med)
        xc = np.fft.irfft(P, n=nfft).real.astype(np.float32)
        out[k] = xc[15 + LAGS] * nfft
    return out


def curve_surrogate_z(v_np: np.ndarray, a_np: np.ndarray, shifts: np.ndarray, rng: np.random.Generator, n_surr: int = 16) -> np.ndarray:
    """Fourier Phase-Randomized Surrogate Z-score across lags via batched frequency-domain bmm."""
    T, d = v_np.shape
    nfft = 256
    Vf_full = np.fft.rfft(v_np, axis=0)  # [T//2+1, d]
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, size=(n_surr, Vf_full.shape[0], 1))).astype(np.complex64)
    phases[:, 0, :] = 1.0
    if T % 2 == 0:
        phases[:, -1, :] = 1.0
    v_surr = np.fft.irfft(Vf_full[None] * phases, n=T, axis=1).astype(np.float32)  # [M, T, d]
    v_surr /= (np.linalg.norm(v_surr, axis=-1, keepdims=True) + 1e-6)
    v_norm = v_np / (np.linalg.norm(v_np, axis=-1, keepdims=True) + 1e-6)
    a_norm = a_np / (np.linalg.norm(a_np, axis=-1, keepdims=True) + 1e-6)

    K = a_np.shape[0]
    out = np.full((K, len(LAGS)), np.nan, dtype=np.float32)
    # Group by shift (usually sh=0 has 21 items, shifts -5/-3/+3/+5 have 1 item each)
    for sh in np.unique(shifts):
        idx_k = np.where(shifts == sh)[0]
        sh = int(sh)
        lo, hi = 15 + max(0, -sh), T - 15 - max(0, sh)
        if hi - lo < 10:
            continue
        inv_n = 1.0 / float(hi - lo)
        V_stack = np.concatenate([v_norm[None, lo:hi], v_surr[:, lo:hi]], axis=0)  # [1+M, n, d]
        A_sub = a_norm[idx_k, lo + sh - 15 : hi + sh + 15]  # [k, n+30, d]
        Vf = torch.from_numpy(np.fft.rfft(V_stack, n=nfft, axis=1).astype(np.complex64)).permute(1, 0, 2)  # [F, 1+M, d]
        Af = torch.from_numpy(np.fft.rfft(A_sub, n=nfft, axis=1).astype(np.complex64)).permute(1, 2, 0)    # [F, d, k]
        R = torch.bmm(torch.conj(Vf), Af).permute(1, 2, 0).numpy()  # [1+M, k, F]
        xc = np.fft.irfft(R, n=nfft, axis=-1)[..., 15 + LAGS] * inv_n  # [1+M, k, 31]
        real_c = xc[0]       # [k, 31]
        surr_c = xc[1:]      # [M, k, 31]
        mu_s = surr_c.mean(axis=0)
        sd_s = surr_c.std(axis=0) + 1e-4
        out[idx_k] = (real_c - mu_s) / sd_s
    return out


def curve_ssm(v_np: np.ndarray, a_np: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """Zero-train Cross-Modal Self-Similarity Matrix alignment over lags -15..15."""
    T = v_np.shape[0]
    vn = v_np / (np.linalg.norm(v_np, axis=1, keepdims=True) + 1e-6)
    Sv = vn @ vn.T  # [T, T]
    Sv = Sv - Sv.mean(axis=1, keepdims=True)
    Sv /= (np.linalg.norm(Sv, axis=1, keepdims=True) + 1e-6)
    K = a_np.shape[0]
    out = np.full((K, len(LAGS)), np.nan, dtype=np.float32)
    for k in range(K):
        sh = int(shifts[k])
        lo, hi = 15 + max(0, -sh), T - 15 - max(0, sh)
        if hi - lo < 10:
            continue
        an = a_np[k] / (np.linalg.norm(a_np[k], axis=1, keepdims=True) + 1e-6)
        Sa = an @ an.T
        Sa = Sa - Sa.mean(axis=1, keepdims=True)
        Sa /= (np.linalg.norm(Sa, axis=1, keepdims=True) + 1e-6)
        sv_sub = Sv[lo:hi, lo:hi]  # [n, n]
        for li, lag in enumerate(LAGS):
            p0, p1 = lo + sh + int(lag), hi + sh + int(lag)
            out[k, li] = float((sv_sub * Sa[p0:p1, p0:p1]).sum()) / float(hi - lo)
    return out


def score_curves(C: np.ndarray, z_norm: bool = False):
    """Return (sc_loc, sc_loc2) where sc_loc searches +-3f and sc_loc2 searches +-2f."""
    near3 = np.abs(LAGS) <= SEARCH_LOC
    near2 = np.abs(LAGS) <= SEARCH_SH
    p3 = np.nanmax(np.where(near3[None], C, -np.inf), axis=1)
    p2 = np.nanmax(np.where(near2[None], C, -np.inf), axis=1)
    if not z_norm:
        med = np.nanmedian(C, axis=1)
        return p3 - med, p2 - med
    far = C[:, FAR_MASK]
    mu = np.nanmedian(far, axis=1)
    mad = 1.4826 * np.nanmedian(np.abs(far - mu[:, None]), axis=1) + 1e-4
    return (p3 - mu) / mad, (p2 - mu) / mad


# -------------------- Main Bet Builder & Evaluation --------------------

def evaluate_all_bets(work: Path, out_dir: Path, n_boot: int = 1000):
    os.makedirs(out_dir, exist_ok=True)
    tr_clips, dev_df, dev_aud, donors_map, load_npz_pair = load_cache(work)
    uids = dev_df["uid"].tolist()
    n_clips = len(uids)

    # 1. Fit Analytic CCAs + SharpMLP strictly on train.csv (941 English clean clips)
    print("Fitting Analytic CCAs & SharpMLP strictly on 941 English train clips...", flush=True)
    ccas = {}
    configs_cca = [
        ("cca_sn_sn", lambda v: delta_rms(v["sn_v"]), lambda a: delta_rms(a["sn_a"]), 128, False),
        ("cca_pe_pe", lambda v: delta_rms(v["pe_v"]), lambda a: delta_rms(a["pe_a"]), 128, False),
        ("cca_mvsr_mms", lambda v: delta_rms(v["mvsr"]), lambda a: delta_rms(a["mms"], l2=False), 128, False),
        ("cca_vtp_mms", lambda v: delta_rms(v["vtp"]), lambda a: delta_rms(a["mms"], l2=False), 128, False),
        ("cca_pe_mms", lambda v: delta_rms(v["pe_v"]), lambda a: delta_rms(a["mms"], l2=False), 128, False),
        ("cca_modern_only", lambda v: np.concatenate([delta_rms(v["mvsr"]), delta_rms(v["pe_v"]), delta_rms(v["vtp"])], 1),
         lambda a: np.concatenate([delta_rms(a["mms"], l2=False), delta_rms(a["pe_a"])], 1), 160, False),
        ("cca_super_fusion", lambda v: np.concatenate([delta_rms(v["mvsr"]), delta_rms(v["pe_v"]), delta_rms(v["vtp"]), delta_rms(v["sn_v"])], 1),
         lambda a: np.concatenate([delta_rms(a["mms"], l2=False), delta_rms(a["pe_a"]), delta_rms(a["sn_a"])], 1), 192, True),
        ("cca_modern_innov", lambda v: np.concatenate([state_innov_stream(v["mvsr"]), state_innov_stream(v["pe_v"])], 1),
         lambda a: np.concatenate([state_innov_stream(a["mms"]), state_innov_stream(a["pe_a"])], 1), 160, True),
    ]
    for cname, fv, fa, kdim, sc_s in configs_cca:
        t0 = time.time()
        Pv, Pa, w, r16 = fit_analytic_cca([fv(v) for _, v, _ in tr_clips], [fa(a) for _, _, a in tr_clips], out_dim=kdim, reg=2e-2, scale_by_s=sc_s)
        ccas[cname] = (fv, fa, Pv, Pa, w)
        print(f"  CCA {cname:18s}: k={kdim} top16_r={r16:.3f} ({time.time()-t0:.1f}s)", flush=True)

    sharp_mlp = train_sharp_mlp(tr_clips, steps=450, bs=24, L=50, seed=0)

    # Precompute transformed audio streams per bet on dev clips
    def build_streams(bet_name: str, vid_map: dict, aud_map: dict):
        """Return V_dict {uid: array [T, d]}, A_dict {uid: array [T, d]}, mode."""
        V, A = {}, {}
        if bet_name == "stock_syncnet":
            for u, v in vid_map.items():
                V[u], A[u] = v["sn_v"], aud_map[u]["sn_a"]
            return V, A, "l2", False
        if bet_name in ("delta_cos_sn", "sn_zcurve"):
            for u, v in vid_map.items():
                V[u], A[u] = delta_rms(v["sn_v"]), delta_rms(aud_map[u]["sn_a"])
            return V, A, "cos", (bet_name == "sn_zcurve")
        if bet_name == "sn_gcc_phat":
            for u, v in vid_map.items():
                V[u], A[u] = delta_rms(v["sn_v"]), delta_rms(aud_map[u]["sn_a"])
            return V, A, "gcc", False
        if bet_name == "sn_diff_cos":
            for u, v in vid_map.items():
                V[u], A[u] = diff_stream(v["sn_v"]), diff_stream(aud_map[u]["sn_a"])
            return V, A, "cos", False
        if bet_name == "sn_bandpass_z":
            for u, v in vid_map.items():
                V[u], A[u] = bandpass_stream(v["sn_v"]), bandpass_stream(aud_map[u]["sn_a"])
            return V, A, "cos", True
        if bet_name == "sn_surrogate_z":
            for u, v in vid_map.items():
                V[u], A[u] = delta_rms(v["sn_v"]), delta_rms(aud_map[u]["sn_a"])
            return V, A, "surr", False
        if bet_name == "pe0_raw":
            for u, v in vid_map.items():
                vn = v["pe_v"] / (np.linalg.norm(v["pe_v"], axis=1, keepdims=True) + 1e-6)
                an = aud_map[u]["pe_a"] / (np.linalg.norm(aud_map[u]["pe_a"], axis=1, keepdims=True) + 1e-6)
                V[u], A[u] = vn, an
            return V, A, "cos", False
        if bet_name in ("pe0_delta_cos", "pe0_zcurve", "pe0_gcc_phat"):
            for u, v in vid_map.items():
                V[u], A[u] = delta_rms(v["pe_v"]), delta_rms(aud_map[u]["pe_a"])
            return V, A, ("gcc" if "gcc" in bet_name else "cos"), ("zcurve" in bet_name)
        if bet_name == "kinematic_vel_mvsr_mms":
            for u, v in vid_map.items():
                dv = np.linalg.norm(np.diff(delta_rms(v["mvsr"]), axis=0, prepend=delta_rms(v["mvsr"])[:1]), axis=1, keepdims=True)
                da = np.linalg.norm(np.diff(delta_rms(aud_map[u]["mms"], l2=False), axis=0, prepend=delta_rms(aud_map[u]["mms"], l2=False)[:1]), axis=1, keepdims=True)
                dv = (dv - dv.mean()) / (dv.std() + 1e-6)
                da = (da - da.mean()) / (da.std() + 1e-6)
                V[u], A[u] = dv.astype(np.float32), da.astype(np.float32)
            return V, A, "cos", True
        if bet_name == "kinematic_ssm_pe":
            for u, v in vid_map.items():
                V[u], A[u] = delta_rms(v["pe_v"]), delta_rms(aud_map[u]["pe_a"])
            return V, A, "ssm", True
        if bet_name == "sharp_mlp_modern":
            with torch.no_grad():
                for u, v in vid_map.items():
                    vc = np.concatenate([state_innov_stream(v["mvsr"]), state_innov_stream(v["pe_v"])], 1)
                    ac = np.concatenate([state_innov_stream(aud_map[u]["mms"]), state_innov_stream(aud_map[u]["pe_a"])], 1)
                    V[u] = sharp_mlp.forward_v(torch.from_numpy(vc)).numpy()
                    A[u] = sharp_mlp.forward_a(torch.from_numpy(ac)).numpy()
            return V, A, "cos", True
        # CCA bets
        base_name = bet_name[:-2] if bet_name.endswith("_z") else bet_name
        z_flag = bet_name.endswith("_z")
        fv, fa, Pv, Pa, w = ccas[base_name]
        for u, v in vid_map.items():
            vp = (fv(v) @ Pv) * w[None]
            ap = (fa(aud_map[u]) @ Pa) * w[None]
            vp /= (np.linalg.norm(vp, axis=1, keepdims=True) + 1e-6)
            ap /= (np.linalg.norm(ap, axis=1, keepdims=True) + 1e-6)
            V[u], A[u] = vp.astype(np.float32), ap.astype(np.float32)
        return V, A, "cos", z_flag

    BETS = [
        "stock_syncnet",
        "delta_cos_sn",
        "sn_zcurve",
        "sn_gcc_phat",
        "sn_diff_cos",
        "sn_bandpass_z",
        "sn_surrogate_z",
        "pe0_raw",
        "pe0_delta_cos",
        "pe0_zcurve",
        "pe0_gcc_phat",
        "kinematic_vel_mvsr_mms",
        "kinematic_ssm_pe",
        "cca_sn_sn",
        "cca_pe_pe",
        "cca_mvsr_mms",
        "cca_vtp_mms",
        "cca_pe_mms",
        "cca_modern_only",
        "cca_modern_only_z",
        "cca_super_fusion",
        "cca_super_fusion_z",
        "cca_modern_innov",
        "sharp_mlp_modern",
    ]

    # Store compact per-(bet, dose) arrays aligned with dev_df rows
    # For each bet & dose: pos_loc[N], pos_loc2[N], sh5_loc2[N, 4], swp_loc[N, 20]
    bet_scores = {b: {} for b in BETS}
    rng_surr = np.random.default_rng(2026)

    for dose in DOSES:
        t_d = time.time()
        vid_dose = {}
        for u in uids:
            z = load_npz_pair(u, dose)
            if z is not None:
                vid_dose[u] = z
        print(f"\n--- Dose={dose}: loaded {len(vid_dose)}/{n_clips} clips ({time.time()-t_d:.1f}s) ---", flush=True)

        # Build partner/shift index table once per clip
        for bet in BETS:
            t_b = time.time()
            V, A, mode, z_flag = build_streams(bet, vid_dose, dev_aud)
            pos_l = np.full(n_clips, np.nan, dtype=np.float32)
            pos_l2 = np.full(n_clips, np.nan, dtype=np.float32)
            sh5_l2 = np.full((n_clips, 2), np.nan, dtype=np.float32)  # -5, +5
            sh3_l2 = np.full((n_clips, 2), np.nan, dtype=np.float32)  # -3, +3
            swp_l = np.full((n_clips, 20), np.nan, dtype=np.float32)

            shifts = np.array([0, -5, -3, 3, 5] + [0] * 20, dtype=np.int64)
            for idx, r in enumerate(dev_df.itertuples()):
                u = r.uid
                if u not in V or u not in A:
                    continue
                T = min(len(V[u]), len(A[u]))
                if T < 45:
                    continue
                vn = V[u][:T]
                d_uids = donors_map[u]
                a_list = [A[u][:T]] * 5 + [A[d][:T] if len(A[d]) >= T else np.tile(A[d], (int(np.ceil(T / len(A[d]))), 1))[:T] for d in d_uids]
                A_mat = np.stack(a_list, axis=0)  # [25, T, d]

                if mode in ("cos", "l2"):
                    # Exact L2 norm or dot cosine
                    vt = torch.from_numpy(vn)
                    at = torch.from_numpy(A_mat)
                    if mode == "cos":
                        vt = vt / (torch.linalg.norm(vt, dim=1, keepdim=True) + 1e-6)
                        at = at / (torch.linalg.norm(at, dim=2, keepdim=True) + 1e-6)
                    C = curve_dot_or_l2(vt, at, shifts[: len(a_list)], metric=mode)
                elif mode == "gcc":
                    C = curve_gcc_phat(vn, A_mat, shifts[: len(a_list)])
                elif mode == "surr":
                    C = curve_surrogate_z(vn, A_mat, shifts[: len(a_list)], rng_surr, n_surr=16)
                elif mode == "ssm":
                    C = curve_ssm(vn, A_mat, shifts[: len(a_list)])

                sc3, sc2 = score_curves(C, z_norm=z_flag)
                pos_l[idx] = sc3[0]
                pos_l2[idx] = sc2[0]
                sh5_l2[idx, 0] = sc2[1]
                sh5_l2[idx, 1] = sc2[4]
                sh3_l2[idx, 0] = sc2[2]
                sh3_l2[idx, 1] = sc2[3]
                swp_l[idx, : len(d_uids)] = sc3[5:]

            bet_scores[bet][dose] = (pos_l, pos_l2, sh5_l2, sh3_l2, swp_l)
            # Quick inline telemetry on first dose
            if dose in ("clean", "occ75"):
                en0 = (dev_df["lang"] == "en") & (dev_df["calib"] == "1")
                tau = float(np.nanquantile(swp_l[en0].ravel(), 0.99))
                ja_m = dev_df["lang"] == "ja"
                ja_frr = float(np.nanmean(pos_l[ja_m] < tau) * 100)
                auc5 = fast_auc(pos_l2, sh5_l2.ravel())
                print(f"  [{bet:22s}] ({dose:7s}) ja_FRR={ja_frr:5.2f}% sh5_AUC={auc5:.3f} ({time.time()-t_b:.1f}s)", flush=True)

    # 2. Compute full leaderboard across all 24 bets
    meta_rows = []
    # Speaker-stratified arrays for fast evaluation
    cal_en = ((dev_df["lang"] == "en") & (dev_df["calib"] == "1")).to_numpy()
    held_en = ((dev_df["lang"] == "en") & (dev_df["calib"] == "0")).to_numpy()
    lang_masks = {l: ((dev_df["lang"] == l) & (dev_df["calib"] == "0")).to_numpy() for l in LANGS}

    def eval_bet_point(bet: str):
        pos_c, pos2_c, sh5_c, _, swp_c = bet_scores[bet]["clean"]
        tau = float(np.nanquantile(swp_c[cal_en].ravel(), 0.99))
        row = {"bet": bet, "tau": tau}
        # Clean metrics
        for l, m in lang_masks.items():
            row[f"clean_frr_{l}"] = float(np.nanmean(pos_c[m] < tau) * 100)
        row["clean_frr_nonen"] = float(np.mean([row[f"clean_frr_{l}"] for l in NONEN]))
        row["clean_sh5_auc"] = fast_auc(pos2_c, sh5_c.ravel())
        row["clean_swp_auc"] = fast_auc(pos_c, swp_c.ravel())

        max_fa = 0.0
        for d in ("null18", "fps8", "crf40", "occ75", "occfh75"):
            p_d, p2_d, s5_d, _, sw_d = bet_scores[bet][d]
            tau_own = float(np.nanquantile(sw_d[held_en].ravel(), 0.99))
            for l in ("en", "ja"):
                frr = float(np.nanmean(p_d[lang_masks[l]] < tau) * 100)
                row[f"{d}_frr_{l}"] = frr
            frr_ja_own = float(np.nanmean(p_d[lang_masks["ja"]] < tau_own) * 100)
            row[f"{d}_ce_ja"] = row[f"{d}_frr_ja"] - frr_ja_own
            row[f"{d}_frr_nonen"] = float(np.mean([np.nanmean(p_d[lang_masks[l]] < tau) * 100 for l in NONEN]))
            row[f"{d}_sh5_auc"] = fast_auc(p2_d, s5_d.ravel())
            for l, m in lang_masks.items():
                max_fa = max(max_fa, float(np.nanmean(sw_d[m].ravel() >= tau) * 100))
        row["max_deg_swap_fa"] = max_fa
        row["mean_deg_ja_frr"] = float(np.mean([row["fps8_frr_ja"], row["crf40_frr_ja"], row["occ75_frr_ja"]]))
        row["mean_deg_nonen_frr"] = float(np.mean([row["fps8_frr_nonen"], row["crf40_frr_nonen"], row["occ75_frr_nonen"]]))
        return row

    lb = pd.DataFrame([eval_bet_point(b) for b in BETS]).sort_values("mean_deg_ja_frr")
    lb.to_csv(out_dir / "leaderboard.csv", index=False)
    print("\n=== LEADERBOARD TOP 12 BY MEAN DEGRADED JA FRR (fps8, crf40, occ75) ===")
    cols_show = ["bet", "clean_frr_en", "clean_frr_ja", "clean_frr_nonen", "occfh75_frr_ja", "fps8_frr_ja", "crf40_frr_ja", "occ75_frr_ja", "mean_deg_ja_frr", "occ75_ce_ja", "clean_sh5_auc", "occ75_sh5_auc", "max_deg_swap_fa"]
    print(lb[cols_show].head(14).round(2).to_string(index=False))

    # 3. Paired speaker-clustered bootstrap (B = n_boot) for top 6 bets + stock_syncnet + delta_cos_sn + pe0_raw
    safe_lb = lb[lb["max_deg_swap_fa"] <= 3.0]
    top_bets = list(dict.fromkeys(["stock_syncnet", "delta_cos_sn", "pe0_raw"] + safe_lb["bet"].head(6).tolist() + lb["bet"].head(3).tolist()))

    # Group clip indices by speaker within (lang, calib) stratum
    spk_meta = dev_df.groupby("speaker")[["lang", "calib"]].first()
    strata = {}
    spk_clips = {}
    for (lg, cb), grp in spk_meta.groupby(["lang", "calib"]):
        spks = sorted(grp.index.tolist())
        strata[(lg, cb)] = spks
        for sp in spks:
            spk_clips[sp] = np.where(dev_df["speaker"].to_numpy() == sp)[0]

    def eval_on_indices(bet: str, idx_by_stratum: dict):
        cal_idx = idx_by_stratum[("en", "1")]
        held_en_idx = idx_by_stratum[("en", "0")]
        p_c, p2_c, s5_c, _, sw_c = bet_scores[bet]["clean"]
        tau = float(np.nanquantile(sw_c[cal_idx].ravel(), 0.99))

        res = {"clean_frr_en": float(np.nanmean(p_c[held_en_idx] < tau) * 100)}
        res["clean_frr_ja"] = float(np.nanmean(p_c[idx_by_stratum[("ja", "0")]] < tau) * 100)
        res["clean_frr_nonen"] = float(np.mean([np.nanmean(p_c[idx_by_stratum[(l, "0")]] < tau) * 100 for l in NONEN]))
        all_held = np.concatenate([idx_by_stratum[(l, "0")] for l in LANGS])
        res["clean_sh5_auc"] = fast_auc(p2_c[all_held], s5_c[all_held].ravel())

        deg_ja, deg_ne = [], []
        for d in ("fps8", "crf40", "occ75"):
            pd_, p2d, s5d, _, swd = bet_scores[bet][d]
            tau_own = float(np.nanquantile(swd[held_en_idx].ravel(), 0.99))
            jfr = float(np.nanmean(pd_[idx_by_stratum[("ja", "0")]] < tau) * 100)
            jown = float(np.nanmean(pd_[idx_by_stratum[("ja", "0")]] < tau_own) * 100)
            res[f"{d}_frr_ja"] = jfr
            res[f"{d}_ce_ja"] = jfr - jown
            res[f"{d}_sh5_auc"] = fast_auc(p2d[all_held], s5d[all_held].ravel())
            deg_ja.append(jfr)
            deg_ne.append(float(np.mean([np.nanmean(pd_[idx_by_stratum[(l, "0")]] < tau) * 100 for l in NONEN])))
        res["mean_deg_ja_frr"] = float(np.mean(deg_ja))
        res["mean_deg_nonen_frr"] = float(np.mean(deg_ne))
        return res

    pt_idx = {st: np.concatenate([spk_clips[sp] for sp in spks]) for st, spks in strata.items()}
    pt_vals = {b: eval_on_indices(b, pt_idx) for b in top_bets}

    rng_b = np.random.default_rng(7)
    boot_vals = {b: {k: [] for k in pt_vals[b]} for b in top_bets}
    for _ in range(n_boot):
        draw_idx = {}
        for st, spks in strata.items():
            picks = rng_b.choice(spks, size=len(spks), replace=True)
            draw_idx[st] = np.concatenate([spk_clips[sp] for sp in picks])
        for b in top_bets:
            ev = eval_on_indices(b, draw_idx)
            for k, v in ev.items():
                boot_vals[b][k].append(v)

    pair_rows = []
    for b in top_bets:
        for ref in ("delta_cos_sn", "stock_syncnet"):
            if b == ref:
                continue
            for m in ("clean_frr_en", "clean_frr_ja", "clean_frr_nonen", "mean_deg_ja_frr", "mean_deg_nonen_frr", "occ75_frr_ja", "occ75_ce_ja", "clean_sh5_auc", "occ75_sh5_auc"):
                diff_pt = pt_vals[b][m] - pt_vals[ref][m]
                arr = np.asarray(boot_vals[b][m]) - np.asarray(boot_vals[ref][m])
                arr = arr[np.isfinite(arr)]
                pair_rows.append({
                    "bet": b, "ref": ref, "metric": m,
                    "val_bet": pt_vals[b][m], "val_ref": pt_vals[ref][m],
                    "diff": diff_pt,
                    "ci_lo": float(np.quantile(arr, 0.025)),
                    "ci_hi": float(np.quantile(arr, 0.975)),
                })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "top_paired_ci.csv", index=False)

    print(f"\n=== PAIRED CONTRASTS vs delta_cos_sn (B={n_boot}) ===")
    sub = pair_df[(pair_df.ref == "delta_cos_sn") & (pair_df.metric.isin(["clean_frr_ja", "mean_deg_ja_frr", "mean_deg_nonen_frr", "clean_sh5_auc", "occ75_sh5_auc"]))]
    for r in sub.itertuples():
        print(f"{r.bet:22s} {r.metric:18s} bet={r.val_bet:6.3f} dc={r.val_ref:6.3f} diff={r.diff:+7.3f} [{r.ci_lo:+7.3f}, {r.ci_hi:+7.3f}]")

    # 4. Permuted-label sanity check on top winner + delta_cos_sn
    win_bet = safe_lb.iloc[0]["bet"] if len(safe_lb) else lb.iloc[0]["bet"]
    rng_p = np.random.default_rng(123)
    spks_all = sorted(spk_meta.index.tolist())
    langs_perm = spk_meta.loc[spks_all, "lang"].to_numpy().copy()
    rng_p.shuffle(langs_perm)
    perm_map = dict(zip(spks_all, langs_perm))
    p_langs = dev_df["speaker"].map(perm_map)
    en_p_spks = sorted(dev_df[p_langs == "en"]["speaker"].unique())
    cal_p = set(en_p_spks[::2])
    p_cal = (p_langs == "en") & (dev_df["speaker"].isin(cal_p))
    perm_rows = []
    for b in (win_bet, "delta_cos_sn"):
        for d in ("clean", "occ75"):
            pd_, _, _, _, swd = bet_scores[b][d]
            if d == "clean":
                tau_p = float(np.nanquantile(swd[p_cal].ravel(), 0.99))
            for l in LANGS:
                m_l = (p_langs == l) & (~p_cal)
                perm_rows.append({"bet": b, "dose": d, "lang_perm": l, "frr_perm": float(np.nanmean(pd_[m_l] < tau_p) * 100)})
    pd.DataFrame(perm_rows).to_csv(out_dir / "top_permuted_check.csv", index=False)
    print(f"FRONTIER_LAB_DONE winner={win_bet} out={out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--out", default="/scratch/tanmay.mohan.ug24/indicsync_v2/factorsync/frontier_lab")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    evaluate_all_bets(Path(a.work), Path(a.out), n_boot=a.n_boot)


if __name__ == "__main__":
    main()
