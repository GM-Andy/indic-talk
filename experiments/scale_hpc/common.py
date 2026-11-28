"""Shared pieces for the 28 Nov scale-up runs (HPC rtx slice + CPU).

Models (PhaseSync-Lite, PhaseSync-XAttn), offset curves (LSE-C, Delta-Cosine), adapter
training on cached per-frame embeddings, and evaluation with a speaker-clustered bootstrap.
Ported from experiments/vividhead_phasesync/train_eval_vividhead.py (same maths), with
three changes: (1) bootstrap resamples speakers, not clips; (2) swap partners are always a
different speaker of the same language and dataset; (3) adapters train from a fixed seed
stream per epoch so a preempted job resumes deterministically.
"""
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

VSHIFT = 15
WIN = 2 * VSHIFT + 1


def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- curves
def _lag_windows(a):
    at = F.pad(a, (0, 0, VSHIFT, VSHIFT))
    return at.unfold(0, WIN, 1).permute(0, 2, 1)  # (T, 31, D)


def curve_l2(v, a):
    """Stock SyncNet LSE-C: median - min of mean L2 distance over lags."""
    T = min(len(v), len(a))
    vt = torch.from_numpy(np.asarray(v[:T], np.float32))
    at = torch.from_numpy(np.asarray(a[:T], np.float32))
    d = torch.norm(vt.unsqueeze(1) - _lag_windows(at), dim=-1).mean(0).numpy()
    i = int(np.argmin(d))
    return float(np.median(d) - d[i]), int(VSHIFT - i)


def curve_cos(v, a):
    """Plain cosine LSE-C construction (used for AV-HuBERT stock, as in PR #13)."""
    T = min(len(v), len(a))
    vt = F.normalize(torch.from_numpy(np.asarray(v[:T], np.float32)), dim=-1)
    at = F.normalize(torch.from_numpy(np.asarray(a[:T], np.float32)), dim=-1)
    d = (1.0 - (vt.unsqueeze(1) * _lag_windows(at)).sum(-1)).mean(0).numpy()
    i = int(np.argmin(d))
    return float(np.median(d) - d[i]), int(VSHIFT - i)


def curve_delta_cos(v, a):
    """Delta-Cosine: remove each clip's static mean, unit-normalise, cosine LSE-C."""
    T = min(len(v), len(a))
    v = np.asarray(v[:T], np.float32)
    a = np.asarray(a[:T], np.float32)
    dv = v - v.mean(0, keepdims=True)
    da = a - a.mean(0, keepdims=True)
    return curve_cos(dv, da)


def dsr(feat):
    feat = np.asarray(feat, np.float32)
    mu = feat.mean(0, keepdims=True)
    s = float(np.linalg.norm(mu))
    d = float(np.sqrt(np.mean(np.sum((feat - mu) ** 2, 1))))
    return d / (s + 1e-8)


# ----------------------------------------------------------------------------- models
class DilatedTempBlock(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, 5, padding=2 * dilation, dilation=dilation, groups=dim)
        self.pw = nn.Conv1d(dim, dim, 1)
        self.norm = nn.GroupNorm(8, dim)

    def forward(self, x):
        return x + self.pw(F.gelu(self.norm(self.dw(x))))


def prep_temporal_stream(x, amp_aug=False):
    mu = x.mean(dim=1, keepdim=True)
    dyn = x - mu
    if amp_aug:
        scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.3, 2.0)
        dyn = dyn * scale + 0.03 * torch.randn_like(dyn) * dyn.std(dim=1, keepdim=True)
    z = dyn / torch.sqrt((dyn ** 2).mean(dim=1, keepdim=True) + 1e-5)
    dz = torch.zeros_like(z)
    dz[:, 1:] = z[:, 1:] - z[:, :-1]
    dz[:, 0] = dz[:, 1]
    dz = dz / torch.sqrt((dz ** 2).mean(dim=1, keepdim=True) + 1e-5)
    return torch.cat([z, dz], dim=-1).transpose(1, 2)


class PhaseSyncLite(nn.Module):
    def __init__(self, in_dim=1024, hid_dim=192):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_blocks = nn.Sequential(*[DilatedTempBlock(hid_dim, d) for d in (1, 2, 4)])
        self.a_blocks = nn.Sequential(*[DilatedTempBlock(hid_dim, d) for d in (1, 2, 4)])
        self.v_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.a_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

    def encode(self, v, a, amp_aug=False):
        zv = F.normalize(self.v_head(self.v_blocks(self.v_proj(prep_temporal_stream(v, amp_aug)))).transpose(1, 2), dim=-1)
        za = F.normalize(self.a_head(self.a_blocks(self.a_proj(prep_temporal_stream(a, False)))).transpose(1, 2), dim=-1)
        return zv, za, None


class PhaseSyncXAttn(nn.Module):
    def __init__(self, in_dim=1024, hid_dim=192, n_heads=4):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_conv = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2))
        self.a_conv = nn.Sequential(DilatedTempBlock(hid_dim, 1), DilatedTempBlock(hid_dim, 2))

        def enc():
            layer = nn.TransformerEncoderLayer(hid_dim, n_heads, hid_dim * 2, 0.1, "gelu",
                                               batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, num_layers=2)
        self.v_tf, self.a_tf = enc(), enc()
        self.v_head = nn.Linear(hid_dim, hid_dim)
        self.a_head = nn.Linear(hid_dim, hid_dim)
        self.gate = nn.Sequential(nn.Linear(hid_dim, 64), nn.GELU(), nn.Linear(64, 1))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.07)))

    def encode(self, v, a, amp_aug=False):
        hv = self.v_tf(self.v_conv(self.v_proj(prep_temporal_stream(v, amp_aug))).transpose(1, 2))
        ha = self.a_tf(self.a_conv(self.a_proj(prep_temporal_stream(a, False))).transpose(1, 2))
        return F.normalize(self.v_head(hv), dim=-1), F.normalize(self.a_head(ha), dim=-1), self.gate(hv).squeeze(-1)


ADAPTERS = {"pslite": PhaseSyncLite, "xattn": PhaseSyncXAttn}


@torch.no_grad()
def adapter_score(model, v_np, a_np, device):
    T = min(len(v_np), len(a_np))
    vt = torch.from_numpy(np.asarray(v_np[:T], np.float32)).unsqueeze(0).to(device)
    at = torch.from_numpy(np.asarray(a_np[:T], np.float32)).unsqueeze(0).to(device)
    zv, za, g = model.encode(vt, at, amp_aug=False)
    sim_t = (zv[0].unsqueeze(1) * _lag_windows(za[0])).sum(-1)  # (T, 31)
    if g is not None:
        sim = (sim_t * torch.softmax(g[0], 0).unsqueeze(1)).sum(0)
    else:
        sim = sim_t.mean(0)
    sim = sim.cpu().numpy()
    i = int(np.argmax(sim))
    return float(sim[i] - np.median(sim)), int(VSHIFT - i)


def train_adapter(kind, train_uids, val_uids, emb, seed, device, epochs=45, batch=16, seg_len=50, log=print):
    """Offset InfoNCE + 0.5 * in-batch swapped-audio InfoNCE, English clips only."""
    seed_everything(seed)
    in_dim = next(iter(emb.values()))[0].shape[1]
    model = ADAPTERS[kind](in_dim=in_dim, hid_dim=192).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    need = seg_len + 2 * VSHIFT
    tr = [u for u in train_uids if min(len(emb[u][0]), len(emb[u][1])) >= need]
    va = [u for u in val_uids if min(len(emb[u][0]), len(emb[u][1])) >= 2 * VSHIFT + 10]
    best, best_state = -1e9, None
    for ep in range(epochs):
        rng = np.random.default_rng([seed, ep])
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), batch):
            ids = [tr[i] for i in order[s:s + batch]]
            if len(ids) < 4:
                continue
            vb, ab = [], []
            for u in ids:
                vf, af = emb[u]
                T = min(len(vf), len(af))
                t0 = int(rng.integers(0, T - need + 1))
                vb.append(np.asarray(vf[t0:t0 + need], np.float32))
                ab.append(np.asarray(af[t0:t0 + need], np.float32))
            vt = torch.from_numpy(np.stack(vb)).to(device)
            at = torch.from_numpy(np.stack(ab)).to(device)
            zv, za, g = model.encode(vt, at, amp_aug=True)
            zv_c = zv[:, VSHIFT:VSHIFT + seg_len]
            a_win = za.unfold(1, WIN, 1).permute(0, 1, 3, 2)
            tau = torch.clamp(model.log_tau.exp(), 0.02, 0.5)
            sim_all = (zv_c.unsqueeze(2) * a_win).sum(-1)
            tgt = torch.full((sim_all.size(0) * seg_len,), VSHIFT, dtype=torch.long, device=device)
            loss_off = F.cross_entropy((sim_all / tau).reshape(-1, WIN), tgt)
            za_c = za[:, VSHIFT:VSHIFT + seg_len]
            if g is not None:
                w = torch.softmax(g[:, VSHIFT:VSHIFT + seg_len], 1)
                sim_clip = (sim_all * w.unsqueeze(-1)).sum(1)
                loss_off = 0.6 * loss_off + 0.4 * F.cross_entropy(
                    sim_clip / tau, torch.full((sim_clip.size(0),), VSHIFT, dtype=torch.long, device=device))
                sim_mat = torch.einsum("blh,mlh,bl->bm", zv_c, za_c, w) / tau
            else:
                sim_mat = torch.einsum("blh,mlh->bm", zv_c, za_c) / (seg_len * tau)
            tsw = torch.arange(sim_mat.size(0), device=device)
            loss = loss_off + 0.25 * (F.cross_entropy(sim_mat, tsw) + F.cross_entropy(sim_mat.T, tsw))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            model.eval()
            pos, neg, hit = [], [], []
            for i, u in enumerate(va):
                c, o = adapter_score(model, *emb[u], device)
                pos.append(c)
                hit.append(abs(o) <= 1)
                neg.append(adapter_score(model, emb[u][0], emb[va[(i + 1) % len(va)]][1], device)[0])
            auc = roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg)
            m = auc + 0.5 * float(np.mean(hit))
            if m > best:
                best, best_state = m, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    log(f"  adapter {kind} seed={seed} best val metric {best:.3f} (n_train={len(tr)})")
    return model


# ----------------------------------------------------------------------------- swap pairs
def swap_partners(df):
    """uid -> uid of a different speaker, same dataset and language (deterministic)."""
    out = {}
    for _, sub in df.groupby(["dataset", "lang"]):
        sub = sub.sort_values("uid").reset_index(drop=True)
        n = len(sub)
        for i, r in sub.iterrows():
            for k in range(1, n):
                c = sub.iloc[(i + k) % n]
                if c["speaker_id"] != r["speaker_id"]:
                    out[r["uid"]] = c["uid"]
                    break
    return out


def score_table(test_df, partners, fn, emb, emb05=None):
    """fn(v, a) -> (score, offset). Returns per-clip positives, swaps and 0.5x scores."""
    rec = []
    for _, r in test_df.iterrows():
        u = r["uid"]
        if u not in emb or u not in partners or partners[u] not in emb:
            continue
        v, a = emb[u]
        c, o = fn(v, a)
        cs, _ = fn(v, emb[partners[u]][1])
        c05 = fn(emb05[u], a)[0] if (emb05 is not None and u in emb05) else np.nan
        rec.append({"uid": u, "score_pos": c, "offset_pos": o, "score_swap": cs, "score_amp05": c05})
    return pd.DataFrame(rec)


# ----------------------------------------------------------------------------- evaluation
class SpeakerBoot:
    """Speaker-clustered bootstrap: resample speakers with replacement, keep all their clips."""

    def __init__(self, df, n_boot=1000, seed=123):
        self.df = df.reset_index(drop=True)
        g = self.df.groupby("speaker_id").indices
        self.groups = list(g.values())
        rng = np.random.default_rng(seed)
        self.draws = [rng.integers(0, len(self.groups), len(self.groups)) for _ in range(n_boot)]

    def ci(self, fn):
        pt = fn(self.df)
        vals = []
        for d in self.draws:
            idx = np.concatenate([self.groups[i] for i in d])
            v = fn(self.df.iloc[idx])
            if v is not None and np.isfinite(v):
                vals.append(v)
        if not vals:
            return pt, np.nan, np.nan
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(pt), float(lo), float(hi)


def evaluate(df, langs, ref_lang="en", n_boot=1000):
    """df columns: uid, lang, speaker_id, ethnicity, score_pos, offset_pos, score_swap, score_amp05."""
    out = {"n_test": int(len(df)), "n_speakers": int(df["speaker_id"].nunique())}
    b = SpeakerBoot(df, n_boot=n_boot)

    def gap(d):
        en = d.loc[d["lang"] == ref_lang, "score_pos"].values
        ja = d.loc[d["lang"] == "ja", "score_pos"].values
        if len(en) < 5 or len(ja) < 5:
            return np.nan
        return (en.mean() - ja.mean()) / (en.std(ddof=1) + 1e-8)

    out["en_ja_gap_sd"], *out_ci = b.ci(gap)
    out["en_ja_gap_sd_ci"] = out_ci
    out["en_ja_gap_ci"] = out_ci

    def frr_en10(lang):
        def f(d):
            en = d.loc[d["lang"] == ref_lang, "score_pos"].values
            x = d.loc[d["lang"] == lang, "score_pos"].values
            if len(en) < 5 or len(x) < 3:
                return np.nan
            return 100.0 * float(np.mean(x < np.percentile(en, 10.0)))
        return f

    def frr_far1(lang):
        def f(d):
            sw = d["score_swap"].values
            x = d.loc[d["lang"] == lang, "score_pos"].values
            if len(sw) < 10 or len(x) < 3:
                return np.nan
            return 100.0 * float(np.mean(x < np.percentile(sw, 99.0)))
        return f

    for lg in langs:
        sub = df[df["lang"] == lg]
        if len(sub) < 5:
            continue
        pt, lo, hi = b.ci(frr_en10(lg))
        out[f"frr_en10_{lg}"], out[f"frr_en10_{lg}_ci"] = pt, [lo, hi]
        y = [1] * len(sub) + [0] * len(sub)
        out[f"swap_auc_{lg}"] = float(roc_auc_score(y, list(sub["score_pos"]) + list(sub["score_swap"])))
        out[f"off_acc_{lg}"] = 100.0 * float(np.mean(np.abs(sub["offset_pos"].values) <= 1))
        out[f"n_{lg}"] = int(len(sub))
    for lg in (ref_lang, "ja"):
        pt, lo, hi = b.ci(frr_far1(lg))
        out[f"frr_far1_{lg}"], out[f"frr_far1_{lg}_ci"] = pt, [lo, hi]

    en = df[df["lang"] == ref_lang]
    sd = en["score_pos"].std(ddof=1) + 1e-8
    if en["score_amp05"].notna().sum() > 5:
        out["amp05_drop_sd"] = float(((en["score_pos"] - en["score_amp05"]) / sd).mean())
    if "ethnicity" in df:
        eth = en["ethnicity"].astype(str).str.lower()
        w, a = en[eth.str.contains("white")], en[eth.str.contains("asian")]
        if len(w) >= 10 and len(a) >= 10:
            thr = np.percentile(w["score_pos"].values, 10.0)
            out["frr_en_asian_at_white10"] = 100.0 * float(np.mean(a["score_pos"].values < thr))
            out["n_en_asian"], out["n_en_white"] = int(len(a)), int(len(w))
    return out


def fmt_ci(r, k, nd=1):
    if k not in r or r[k] is None or (isinstance(r[k], float) and not np.isfinite(r[k])):
        return "-"
    lo, hi = r.get(k + "_ci", [np.nan, np.nan])
    return f"{r[k]:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"
