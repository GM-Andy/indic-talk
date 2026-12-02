"""Multi-objective training losses for ArticSync-ACV and ArticSync-ACV-FT."""

import numpy as np
import torch
import torch.nn.functional as F

from .model import ArticSyncACVModel, multihead_cost_volume


def apply_feature_degradations(
    tensors: tuple[torch.Tensor | None, ...],
    rng: np.random.Generator,
    p_apply: float = 0.75,
) -> tuple[torch.Tensor | None, ...]:
    """Apply timing-preserving low-evidence perturbations (8 fps hold + variance/SNR fade)."""
    ref = next(t for t in tensors if t is not None)
    B, T, _ = ref.shape
    outs = [t.clone() if t is not None else None for t in tensors]
    idx8 = torch.tensor([i - (i % 3) for i in range(T)], device=ref.device, dtype=torch.long)

    for b in range(B):
        if rng.random() >= p_apply:
            continue
        do_fps8 = rng.random() < 0.45
        do_fade = rng.random() < 0.45
        u = float(rng.uniform(0.35, 0.85))
        sig_rel = float(rng.uniform(0.05, 0.25))
        for t in outs:
            if t is None:
                continue
            if do_fps8:
                t[b] = t[b, idx8]
            if do_fade:
                mu = t[b].mean(dim=0, keepdim=True)
                sd = float(t[b].std().clamp(min=1e-4))
                t[b] = u * t[b] + (1.0 - u) * mu + (sig_rel * sd) * torch.randn_like(t[b])
    return tuple(outs)


def multi_positive_ce(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lp = torch.log_softmax(logits.float(), dim=-1)
    return -torch.logsumexp(lp.masked_fill(~mask, -1e4), dim=-1).mean()


def compute_losses(
    model: ArticSyncACVModel,
    mvsr: torch.Tensor | None,
    vtp: torch.Tensor | None,
    raw_vtp: torch.Tensor | None,
    mms: torch.Tensor,
    mms_sh: torch.Tensor,
    ks: torch.Tensor,
    perm_t: torch.Tensor,
    rng: np.random.Generator,
    use_aug: bool = True,
    is_val: bool = False,
    w_frame: float = 1.0,
    w_post: float = 1.0,
    w_score: float = 0.90,
    w_deg: float = 0.65,
    lang_t: torch.Tensor | None = None,
    adv_lam: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint frame InfoNCE, 32-state Lag-or-Null posterior CE, Bayesian log-odds, and degraded-view loss."""
    zv = model.encode_v(mvsr=mvsr, vtp=vtp, raw_vtp=raw_vtp)
    za = model.encode_a(mms)
    B, T, H, _ = zv.shape
    M = model.max_lag
    Tq = T - 2 * M
    NL = 2 * M + 1
    d_grid = torch.arange(-M, M + 1, device=zv.device)

    # 1. Auxiliary Frame-Level Articulatory InfoNCE on raw cost-volume mean across heads
    v_own = multihead_cost_volume(zv, za, max_lag=M).mean(dim=1)  # [B, Tq, NL]
    q = zv[:, M : T - M]
    a_mid = za[:, M : T - M]
    c_cross = torch.einsum("bthd,cthd->btc", q, a_mid) / float(H)
    eye = torch.eye(B, dtype=torch.bool, device=zv.device)[:, None, :].expand(B, Tq, B)
    sf = model.scale_frame
    near = ((torch.abs(d_grid) >= 2) & (torch.abs(d_grid) <= 5)).float()
    own_logits = v_own * sf + 0.4 * near[None, None, :]
    logits_f = torch.cat([own_logits, (c_cross * sf).masked_fill(eye, -1e4)], dim=-1)
    tgt_f = torch.full((B, Tq), M, dtype=torch.long, device=zv.device)
    l_frame = F.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]), tgt_f.reshape(-1))

    # 2. Clip-Level 32-State Lag-or-Null Posterior Supervision (pos, shift, 2x swap)
    za_sh = model.encode_a(mms_sh)
    za_sw = za[perm_t]
    perm2 = torch.roll(perm_t, shifts=1)
    za_sw2 = za[perm2]

    out_pos = model.score_cost_volume(zv, za)
    out_sh = model.score_cost_volume(zv, za_sh)
    out_sw = model.score_cost_volume(zv, za_sw)
    out_sw2 = model.score_cost_volume(zv, za_sw2)

    post_pos = torch.cat([out_pos["logits_lag"], out_pos["logit_null"]], dim=-1).float()
    post_sh = torch.cat([out_sh["logits_lag"], out_sh["logit_null"]], dim=-1).float()
    post_sw = torch.cat([out_sw["logits_lag"], out_sw["logit_null"]], dim=-1).float()
    post_sw2 = torch.cat([out_sw2["logits_lag"], out_sw2["logit_null"]], dim=-1).float()

    m_pos = torch.zeros(B, NL + 1, dtype=torch.bool, device=zv.device)
    m_pos[:, :NL] = (torch.abs(d_grid) <= 1)[None, :]
    m_sh = torch.zeros(B, NL + 1, dtype=torch.bool, device=zv.device)
    m_sh[:, :NL] = torch.abs(d_grid[None, :] - ks[:, None]) <= 1
    tgt_null = torch.full((B,), NL, dtype=torch.long, device=zv.device)

    l_pos_ce = multi_positive_ce(post_pos, m_pos)
    l_sh_ce = multi_positive_ce(post_sh, m_sh)
    l_sw_ce = 0.5 * (F.cross_entropy(post_sw, tgt_null) + F.cross_entropy(post_sw2, tgt_null))
    l_post = (l_pos_ce + 0.85 * l_sh_ce + l_sw_ce) / 2.85

    # 3. Unified Bayesian Log-Odds Supervision + 99th-Percentile Tail Guard
    lo_pos = out_pos["sync_logodds"].float()
    lo_sh = out_sh["sync_logodds"].float()
    lo_sw = out_sw["sync_logodds"].float()
    lo_sw2 = out_sw2["sync_logodds"].float()

    l_bce_pos = F.binary_cross_entropy_with_logits(lo_pos, torch.ones_like(lo_pos))
    l_bce_sw = 0.5 * (
        F.binary_cross_entropy_with_logits(lo_sw, torch.zeros_like(lo_sw))
        + F.binary_cross_entropy_with_logits(lo_sw2, torch.zeros_like(lo_sw2))
    )
    sh_w = torch.where(torch.abs(ks) >= 4, torch.ones_like(lo_sh), torch.full_like(lo_sh, 0.5))
    l_bce_sh = (sh_w * F.binary_cross_entropy_with_logits(lo_sh, torch.zeros_like(lo_sh), reduction="none")).mean()
    sh_ge3 = torch.abs(ks) >= 3
    l_tail = 0.40 * F.relu(lo_sw + 2.0).pow(2).mean()
    if sh_ge3.any():
        l_tail = l_tail + 0.40 * F.relu(lo_sh[sh_ge3] + 2.0).pow(2).mean()
    l_logodds = l_bce_pos + 1.15 * l_bce_sw + 1.15 * l_bce_sh + l_tail

    # 4. Degraded-View Consistency Loss (training only when use_aug=True)
    if use_aug and not is_val:
        if model.finetune_mvsr:
            (rv_deg,) = apply_feature_degradations((raw_vtp,), rng, p_apply=1.0)
            zv_deg = model.encode_v(raw_vtp=rv_deg)
        else:
            mv_deg, vt_deg = apply_feature_degradations((mvsr, vtp), rng, p_apply=1.0)
            zv_deg = model.encode_v(mvsr=mv_deg, vtp=vt_deg)

        od_pos = model.score_cost_volume(zv_deg, za)
        od_sh = model.score_cost_volume(zv_deg, za_sh)
        od_sw = model.score_cost_volume(zv_deg, za_sw)

        pd_pos = torch.cat([od_pos["logits_lag"], od_pos["logit_null"]], dim=-1).float()
        pd_sh = torch.cat([od_sh["logits_lag"], od_sh["logit_null"]], dim=-1).float()
        pd_sw = torch.cat([od_sw["logits_lag"], od_sw["logit_null"]], dim=-1).float()
        l_deg_post = (multi_positive_ce(pd_pos, m_pos) + 0.85 * multi_positive_ce(pd_sh, m_sh) + F.cross_entropy(pd_sw, tgt_null)) / 2.85

        lod_pos = od_pos["sync_logodds"].float()
        lod_sh = od_sh["sync_logodds"].float()
        lod_sw = od_sw["sync_logodds"].float()
        l_deg_lo = (
            F.binary_cross_entropy_with_logits(lod_pos, torch.ones_like(lod_pos))
            + 1.15 * F.binary_cross_entropy_with_logits(lod_sw, torch.zeros_like(lod_sw))
            + 1.15 * (sh_w * F.binary_cross_entropy_with_logits(lod_sh, torch.zeros_like(lod_sh), reduction="none")).mean()
            + 0.40 * F.relu(lod_sw + 2.0).pow(2).mean()
        )
        l_deg = 0.70 * (l_deg_post + l_deg_lo)
    else:
        l_deg = torch.tensor(0.0, device=zv.device)

    # 5. Language adversary through gradient reversal (PhaseSync arms with phase.adv > 0)
    l_adv = torch.tensor(0.0, device=zv.device)
    if lang_t is not None and getattr(model, "adv_v", None) is not None:
        from .phase import grad_reverse

        w_adv = float(model.phase_cfg.get("adv", 0.0))
        l_adv = 0.5 * (
            F.cross_entropy(model.adv_v(grad_reverse(zv, adv_lam)), lang_t)
            + F.cross_entropy(model.adv_a(grad_reverse(za, adv_lam)), lang_t)
        ) * w_adv

    total = l_adv + w_frame * l_frame + w_post * l_post + w_score * l_logodds + w_deg * l_deg
    stats = {
        "total": float(total.detach()),
        "l_frame": float(l_frame.detach()),
        "l_post": float(l_post.detach()),
        "l_logodds": float(l_logodds.detach()),
        "l_deg": float(l_deg.detach()),
        "l_adv": float(l_adv.detach()),
    }
    return total, stats
