"""Scoring utilities, dual-1%-FAR metrics (swap & 5f-shift), and offset tracking."""

import numpy as np
import torch
from scipy.stats import rankdata

from .model import ArticSyncACVModel, bayesian_posterior_log_odds, multihead_cost_volume


def fast_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    np_, nn_ = len(pos), len(neg)
    if np_ == 0 or nn_ == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]), method="average")
    return float((r[:np_].sum() - np_ * (np_ + 1) * 0.5) / (np_ * nn_))


@torch.no_grad()
def score_pair_curves(
    model: ArticSyncACVModel,
    zv: torch.Tensor,
    audio_embs: list[torch.Tensor],
) -> dict[str, np.ndarray]:
    """Score one video embedding [T, H, d_h] against N audio embeddings [Ti, H, d_h] in one batched ACV pass."""
    M = model.max_lag
    T = min(zv.shape[0], min(a.shape[0] for a in audio_embs))
    N = len(audio_embs)
    zv_b = zv[:T].unsqueeze(0).expand(N, -1, -1, -1)
    za_b = torch.stack([a[:T] for a in audio_embs], dim=0)
    vol = multihead_cost_volume(zv_b, za_b, max_lag=M)
    res = model.head(vol)

    logits_lag = res["logits_lag"].float()
    logit_null = res["logit_null"].float()
    # Uniform ITU-R BT.1359 (+-2f / +-80ms) prior-balanced LogMeanExp log-odds across all models
    logodds = bayesian_posterior_log_odds(logits_lag, logit_null, max_lag=M, delta_in=2, delta_out=4)
    logodds_tight = bayesian_posterior_log_odds(logits_lag, logit_null, max_lag=M, delta_in=1, delta_out=3)
    prob = torch.sigmoid(logodds)
    post = torch.softmax(torch.cat([logits_lag, logit_null], dim=-1), dim=-1)
    null_prob = post[:, -1]
    pred_off = (logits_lag.argmax(dim=-1) - M).float()
    raw_curve = res["raw_curve"].float()

    return {
        "sync_logodds": logodds.cpu().numpy().astype(np.float32),
        "sync_logodds_tight": logodds_tight.cpu().numpy().astype(np.float32),
        "sync_prob": prob.cpu().numpy().astype(np.float32),
        "null_prob": null_prob.cpu().numpy().astype(np.float32),
        "raw_loc2": raw_curve[:, M - 2 : M + 3].amax(dim=-1).cpu().numpy().astype(np.float32),
        "pred_offset": pred_off.cpu().numpy().astype(np.float32),
        "logits_lag": logits_lag.cpu().numpy().astype(np.float32),
    }


def clip_metrics(
    pos: np.ndarray,
    swp: np.ndarray,
    sh3: np.ndarray,
    sh5: np.ndarray,
    langs: np.ndarray,
    en_cal_idx: np.ndarray,
    held_idx: np.ndarray,
    pos_off: np.ndarray | None = None,
    sh3_off: np.ndarray | None = None,
    sh5_off: np.ndarray | None = None,
    tau_swap_override: float | None = None,
    tau_sh5_override: float | None = None,
) -> tuple[dict[str, float], float, float]:
    """Compute dual operating-point metrics (FRR @ 1% Swap FAR and FRR @ 1% 5f-Shift FAR) + offset accuracy."""
    tau_swap = float(tau_swap_override) if tau_swap_override is not None else float(np.nanquantile(swp[en_cal_idx].ravel(), 0.99))
    tau_sh5 = float(tau_sh5_override) if tau_sh5_override is not None else float(np.nanquantile(sh5[en_cal_idx].ravel(), 0.99))
    en_h = held_idx & (langs == "en")

    # Per-condition matched-FAR thresholds evaluated on THIS condition's held-out EN swaps and held-out +-5f shifts
    swp_en_vals = swp[en_h].ravel() if en_h.any() else swp[held_idx].ravel()
    sh5_held_vals = sh5[held_idx].ravel()
    mtau_sw1 = float(np.nanquantile(swp_en_vals, 0.99)) if np.isfinite(swp_en_vals).any() else float("nan")
    mtau_sw3 = float(np.nanquantile(swp_en_vals, 0.97)) if np.isfinite(swp_en_vals).any() else float("nan")
    mtau_s5_1 = float(np.nanquantile(sh5_held_vals, 0.99)) if np.isfinite(sh5_held_vals).any() else float("nan")
    mtau_s5_5 = float(np.nanquantile(sh5_held_vals, 0.95)) if np.isfinite(sh5_held_vals).any() else float("nan")

    out = {
        "frr_swap_pooled": float(np.nanmean(pos[held_idx] < tau_swap) * 100.0),
        "frr_sh5_pooled": float(np.nanmean(pos[held_idx] < tau_sh5) * 100.0),
        "far_en_swap": float(np.nanmean(swp[en_h].ravel() >= tau_swap) * 100.0) if en_h.any() else float("nan"),
        "far_en_sh5": float(np.nanmean(sh5[en_h].ravel() >= tau_sh5) * 100.0) if en_h.any() else float("nan"),
        "sh5_fa_at_swap": float(np.nanmean(sh5[held_idx].ravel() >= tau_swap) * 100.0),
        "sh3_fa_at_swap": float(np.nanmean(sh3[held_idx].ravel() >= tau_swap) * 100.0),
        "swp_fa_at_sh5": float(np.nanmean(swp[held_idx].ravel() >= tau_sh5) * 100.0),
        "mfrr_swap_1pct": float(np.nanmean(pos[held_idx] < mtau_sw1) * 100.0),
        "mfrr_swap_3pct": float(np.nanmean(pos[held_idx] < mtau_sw3) * 100.0),
        "mfrr_sh5_1pct": float(np.nanmean(pos[held_idx] < mtau_s5_1) * 100.0),
        "mfrr_sh5_5pct": float(np.nanmean(pos[held_idx] < mtau_s5_5) * 100.0),
        "msh5_fa_at_1pct_swap": float(np.nanmean(sh5[held_idx].ravel() >= mtau_sw1) * 100.0),
        "auc_swap": fast_auc(pos[held_idx], swp[held_idx].ravel()),
        "auc_sh3": fast_auc(pos[held_idx], sh3[held_idx].ravel()),
        "auc_sh5": fast_auc(pos[held_idx], sh5[held_idx].ravel()),
    }
    for lg in sorted(set(langs.tolist())):
        m = held_idx & (langs == lg)
        out[f"frr_swap_{lg}"] = float(np.nanmean(pos[m] < tau_swap) * 100.0) if m.any() else float("nan")
        out[f"frr_sh5_{lg}"] = float(np.nanmean(pos[m] < tau_sh5) * 100.0) if m.any() else float("nan")
        out[f"mfrr_swap_1pct_{lg}"] = float(np.nanmean(pos[m] < mtau_sw1) * 100.0) if m.any() else float("nan")
        out[f"mfrr_sh5_1pct_{lg}"] = float(np.nanmean(pos[m] < mtau_s5_1) * 100.0) if m.any() else float("nan")

    if pos_off is not None and sh3_off is not None and sh5_off is not None:
        err_abs = np.concatenate([
            np.abs(pos_off[held_idx] - 0.0),
            np.abs(sh3_off[held_idx, 0] - (-3.0)),
            np.abs(sh3_off[held_idx, 1] - 3.0),
            np.abs(sh5_off[held_idx, 0] - (-5.0)),
            np.abs(sh5_off[held_idx, 1] - 5.0),
        ])
        out["off_abs_acc1"] = float(np.nanmean(err_abs <= 1.0) * 100.0)
        out["off_abs_acc2"] = float(np.nanmean(err_abs <= 2.0) * 100.0)
        out["off_abs_mae_ms"] = float(np.nanmean(err_abs) * 40.0)

        err_rel = np.concatenate([
            np.abs((sh3_off[held_idx, 0] - pos_off[held_idx]) - (-3.0)),
            np.abs((sh3_off[held_idx, 1] - pos_off[held_idx]) - 3.0),
            np.abs((sh5_off[held_idx, 0] - pos_off[held_idx]) - (-5.0)),
            np.abs((sh5_off[held_idx, 1] - pos_off[held_idx]) - 5.0),
        ])
        out["off_rel_acc1"] = float(np.nanmean(err_rel <= 1.0) * 100.0)
        out["off_rel_mae_ms"] = float(np.nanmean(err_rel) * 40.0)

    return out, tau_swap, tau_sh5
