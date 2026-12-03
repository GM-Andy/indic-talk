"""ArticSync-ACV architecture: Articulatory Cost-Volume network, MultiVSR-LoRA adapter, and BiEncoder-1D baseline."""

import copy
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def delta_rms_torch(x: torch.Tensor) -> torch.Tensor:
    """Differentiable per-clip unit-L2, mean-centered, RMS-normalized feature standardization."""
    xf = x.float()
    xf = xf / (torch.linalg.norm(xf, dim=-1, keepdim=True) + 1e-6)
    xf = xf - xf.mean(dim=1, keepdim=True)
    rms = torch.sqrt((xf ** 2).sum(dim=-1).mean(dim=1, keepdim=True)) + 1e-6
    return xf / rms[:, :, None]


def bayesian_posterior_log_odds(
    logits_lag: torch.Tensor,
    logit_null: torch.Tensor,
    max_lag: int = 15,
    delta_in: int = 2,
    delta_out: int = 4,
) -> torch.Tensor:
    """Prior-balanced LogMeanExp log-odds comparing |d|<=delta_in against (|d|>=delta_out U NULL)."""
    lags = torch.arange(-max_lag, max_lag + 1, device=logits_lag.device)
    in_mask = torch.abs(lags) <= delta_in
    out_mask = torch.abs(lags) >= delta_out
    k_in = float(in_mask.sum().item())
    k_out = float(out_mask.sum().item())
    log_in = torch.logsumexp(logits_lag[..., in_mask], dim=-1) - math.log(k_in)
    log_sh = torch.logsumexp(logits_lag[..., out_mask], dim=-1) - math.log(k_out)
    ln = logit_null.squeeze(-1) if logit_null.ndim == logits_lag.ndim else logit_null
    log_out = torch.logaddexp(log_sh, ln)
    return log_in - log_out


class LoRALinear(nn.Module):
    """Low-rank residual adapter around a frozen nn.Linear layer (exact zero init at step 0)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.base.weight, self.base.bias)
        delta = F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + self.scaling * delta


class MultiVSRLoRAEncoder(nn.Module):
    """Pretrained 12-layer MultiVSR Transformer encoder operating on raw 512-d VTP with LoRA adaptation."""

    def __init__(self, sw_root: str | Path, r: int = 16, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        sw = Path(sw_root)
        mvsr_dir = sw / "multivsr"
        if not mvsr_dir.exists():
            mvsr_dir = sw / "modern/multivsr"
        pylib = sw / "pylib"
        if not pylib.exists():
            pylib = sw / "modern/pylib"
        if str(mvsr_dir) not in sys.path:
            sys.path.insert(0, str(mvsr_dir))
        if str(pylib) not in sys.path:
            sys.path.append(str(pylib))

        from models import build_model

        full = build_model()
        ckpt = torch.load(str(mvsr_dir / "checkpoints/model.pth"), map_location="cpu")["state_dict"]
        full.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in ckpt.items()})

        self.src_embed = full.src_embed
        self.encoder = full.encoder
        del full

        for p in self.parameters():
            p.requires_grad_(False)

        for layer in self.encoder.layers:
            for i in range(4):
                layer.self_attn.linears[i] = LoRALinear(layer.self_attn.linears[i], r=r, alpha=alpha, dropout=dropout)
            layer.feed_forward.w_1 = LoRALinear(layer.feed_forward.w_1, r=r, alpha=alpha, dropout=dropout)
            layer.feed_forward.w_2 = LoRALinear(layer.feed_forward.w_2, r=r, alpha=alpha, dropout=dropout)

    def forward(self, raw_vtp: torch.Tensor) -> torch.Tensor:
        """Encode raw (non-delta-rms) VTP features [B, T, 512] -> contextual visual features [B, T, 768]."""
        B, T, _ = raw_vtp.shape
        mask = torch.ones(B, 1, T, dtype=torch.long, device=raw_vtp.device)
        return self.encoder(self.src_embed(raw_vtp), mask)


class ArticulatoryStem(nn.Module):
    """Temporal stem projecting backbone features into H normalized articulatory subspaces."""

    def __init__(self, dim_in: int, dim_hid: int = 256, n_heads: int = 16, head_dim: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.proj_in = nn.Linear(dim_in, dim_hid)
        self.dw = nn.Conv1d(dim_hid, dim_hid, kernel_size=3, padding=1, groups=dim_hid)
        self.pw = nn.Linear(dim_hid, dim_hid)
        self.norm = nn.LayerNorm(dim_hid)
        self.out = nn.Linear(dim_hid, n_heads * head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = F.gelu(self.proj_in(x))
        hd = self.dw(h0.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h0 + F.gelu(self.pw(hd)))
        B, T, _ = h.shape
        z = self.out(h).view(B, T, self.n_heads, self.head_dim)
        return F.normalize(z, dim=-1)


def multihead_cost_volume(zv: torch.Tensor, za: torch.Tensor, max_lag: int = 15) -> torch.Tensor:
    """Compute Multi-Head Articulatory Cost Volume V in R^[B, H, T_q, 2*max_lag+1].

    Positive lag d compares visual frame zv[:, t] against audio frame za[:, t + d].
    When audio is delayed by +k frames, correlation peaks at d = +k.
    """
    T = zv.shape[1]
    Tq = T - 2 * max_lag
    if Tq <= 0:
        raise ValueError(f"Sequence length T={T} must exceed 2 * max_lag={2 * max_lag}")
    q = zv[:, max_lag : T - max_lag]
    # stack along lag axis -> [B, Tq, H, NL] -> [B, H, Tq, NL]
    vol = torch.stack([(q * za[:, max_lag + d : max_lag + d + Tq]).sum(dim=-1) for d in range(-max_lag, max_lag + 1)], dim=-1)
    return vol.permute(0, 2, 1, 3).contiguous()


class ACVDeconvBlock2D(nn.Module):
    """Lag-equivariant residual 2D block across (time, lag) with center-surround lag contrast."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv_tl = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv_lag = nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 2), dilation=(1, 2))
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.gelu(self.norm(self.conv_tl(x) + self.conv_lag(x)))


class ACVHead(nn.Module):
    """2D Articulatory Cost-Volume Deconvolution + Peak-Confidence Pooling + 32-State Lag-or-Null Head."""

    def __init__(
        self,
        n_heads: int = 16,
        dim_cv: int = 64,
        max_lag: int = 15,
        delta_in: int = 1,
        delta_out: int = 3,
        use_deconv: bool = True,
        use_peak_pool: bool = True,
        use_null_head: bool = True,
    ):
        super().__init__()
        self.max_lag = max_lag
        self.delta_in = delta_in
        self.delta_out = delta_out
        self.use_deconv = use_deconv
        self.use_peak_pool = use_peak_pool
        self.use_null_head = use_null_head

        if use_deconv:
            self.stem = nn.Sequential(
                nn.Conv2d(n_heads, dim_cv, kernel_size=3, padding=1),
                nn.GroupNorm(8, dim_cv),
                nn.GELU(),
            )
            self.blocks = nn.Sequential(*[ACVDeconvBlock2D(dim_cv) for _ in range(3)])
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(n_heads, dim_cv, kernel_size=1),
                nn.GroupNorm(8, dim_cv),
                nn.GELU(),
            )
            self.blocks = nn.Identity()

        if use_peak_pool:
            self.frame_head = nn.Conv2d(dim_cv, 1, kernel_size=1)
            self.pool_mlp = nn.Sequential(
                nn.Linear(dim_cv + 3, dim_cv // 2),
                nn.GELU(),
                nn.Linear(dim_cv // 2, 1),
            )

        self.lag_attn = nn.TransformerEncoderLayer(
            d_model=dim_cv,
            nhead=4,
            dim_feedforward=dim_cv * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.lag_out = nn.Linear(dim_cv, 1)

        if use_null_head:
            self.null_mlp = nn.Sequential(
                nn.Linear(3 * dim_cv + 3, dim_cv),
                nn.GELU(),
                nn.Linear(dim_cv, 1),
            )
        else:
            self.null_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, vol: torch.Tensor) -> dict[str, torch.Tensor]:
        F_vol = self.blocks(self.stem(vol))  # [B, C, Tq, NL]

        if self.use_peak_pool:
            u = self.frame_head(F_vol).squeeze(1)  # [B, Tq, NL]
            p_u = torch.softmax(u, dim=-1)
            m = u.amax(dim=-1, keepdim=True)
            r = m - u.mean(dim=-1, keepdim=True)
            neg_h = (p_u * torch.log(p_u.clamp(min=1e-6))).sum(dim=-1, keepdim=True)
            f_max = F_vol.amax(dim=-1).transpose(1, 2)  # [B, Tq, C]
            gate_in = torch.cat([m, r, neg_h, f_max], dim=-1)
            a = 3.0 * torch.tanh(self.pool_mlp(gate_in).squeeze(-1) / 3.0)
            w = torch.softmax(a, dim=-1)  # [B, Tq]
            pooled = (F_vol * w[:, None, :, None]).sum(dim=2)  # [B, C, NL]
        else:
            pooled = F_vol.mean(dim=2)  # [B, C, NL]

        p_tilde = self.lag_attn(pooled.transpose(1, 2))  # [B, NL, C]
        logits_lag = self.lag_out(p_tilde).squeeze(-1)  # [B, NL]

        if self.use_null_head:
            f_amax = F_vol.amax(dim=(2, 3))
            f_mean = F_vol.mean(dim=(2, 3))
            f_std = F_vol.std(dim=(2, 3), unbiased=False)
            p_lag = torch.softmax(logits_lag, dim=-1)
            l_max = logits_lag.amax(dim=-1, keepdim=True)
            l_mean = logits_lag.mean(dim=-1, keepdim=True)
            l_negh = (p_lag * torch.log(p_lag.clamp(min=1e-6))).sum(dim=-1, keepdim=True)
            null_in = torch.cat([f_amax, f_mean, f_std, l_max, l_mean, l_negh], dim=-1)
            logit_null = self.null_mlp(null_in)
        else:
            logit_null = self.null_bias.view(1, 1).expand(vol.shape[0], 1)

        sync_logodds = bayesian_posterior_log_odds(
            logits_lag, logit_null, max_lag=self.max_lag, delta_in=self.delta_in, delta_out=self.delta_out
        )
        return {
            "logits_lag": logits_lag,
            "logit_null": logit_null,
            "sync_logodds": sync_logodds,
            "raw_curve": vol.mean(dim=(1, 2)),
        }


class BiEncoderHead(nn.Module):
    """Standard 1D dot-product bi-encoder pooling baseline with scalar null bias."""

    def __init__(self, max_lag: int = 15, delta_in: int = 1, delta_out: int = 3):
        super().__init__()
        self.max_lag = max_lag
        self.delta_in = delta_in
        self.delta_out = delta_out
        self.log_scale_clip = nn.Parameter(torch.tensor(math.log(20.0)))
        self.raw_tau_null = nn.Parameter(torch.tensor(math.log(math.exp(0.20) - 1.0)))

    @property
    def scale_clip(self) -> torch.Tensor:
        return self.log_scale_clip.exp().clamp(max=60.0)

    @property
    def tau_null(self) -> torch.Tensor:
        return 0.05 + F.softplus(self.raw_tau_null)

    def forward(self, vol: torch.Tensor) -> dict[str, torch.Tensor]:
        raw_curve = vol.squeeze(1).mean(dim=1)  # [B, NL]
        sc = self.scale_clip
        logits_lag = raw_curve * sc
        logit_null = (self.tau_null * sc).view(1, 1).expand(vol.shape[0], 1)
        sync_logodds = bayesian_posterior_log_odds(
            logits_lag, logit_null, max_lag=self.max_lag, delta_in=self.delta_in, delta_out=self.delta_out
        )
        return {
            "logits_lag": logits_lag,
            "logit_null": logit_null,
            "sync_logodds": sync_logodds,
            "raw_curve": raw_curve,
        }


class ArticSyncACVModel(nn.Module):
    """Unified ArticSync-ACV model supporting frozen dual-stream, LoRA MultiVSR fine-tuning, and BiEncoder-1D."""

    def __init__(
        self,
        arch: str = "acv",
        use_vtp: bool = True,
        use_mvsr: bool = True,
        use_deconv: bool = True,
        use_peak_pool: bool = True,
        use_null_head: bool = True,
        finetune_mvsr: bool = False,
        lora_r: int = 16,
        sw_root: str = "/scratch/tanmay.mohan.ug24/indicsync_v2/software",
        dim_hid: int = 256,
        n_heads: int = 16,
        head_dim: int = 16,
        dim_cv: int = 64,
        max_lag: int = 15,
        delta_in: int = 1,
        delta_out: int = 3,
        mvsr_encoder: MultiVSRLoRAEncoder | None = None,
        dim_vtp: int = 512,
        dim_a: int = 1024,
        phase: dict | None = None,
    ):
        super().__init__()
        self.arch = arch
        self.phase_cfg = dict(phase or {})
        self.use_vtp = use_vtp
        self.use_mvsr = use_mvsr
        if not (use_vtp or use_mvsr):
            raise ValueError("need at least one lip encoder")
        self.finetune_mvsr = finetune_mvsr
        self.max_lag = max_lag
        self.delta_in = delta_in
        self.delta_out = delta_out

        if finetune_mvsr:
            if mvsr_encoder is not None:
                self.mvsr_ft = mvsr_encoder
            else:
                self.mvsr_ft = MultiVSRLoRAEncoder(sw_root=sw_root, r=lora_r, alpha=float(lora_r), dropout=0.05)
        else:
            self.mvsr_ft = None

        if arch == "biencoder":
            eff_heads, eff_hdim = 1, n_heads * head_dim
        else:
            eff_heads, eff_hdim = n_heads, head_dim

        dim_v = (768 if use_mvsr else 0) + (dim_vtp if use_vtp else 0)
        if arch == "phase":
            from .phase import ChannelStem, LanguageAdversary, PhaseHead

            pc = self.phase_cfg
            k = int(pc.get("k", 32))
            self.stem_v = ChannelStem(dim_v, k=k, dim_hid=dim_hid)
            self.stem_a = ChannelStem(dim_a, k=k, dim_hid=dim_hid)
            self.head = PhaseHead(
                max_lag=max_lag, delta_in=delta_in, delta_out=delta_out,
                beta=pc.get("beta", 1.0), studentise=bool(pc.get("studentise", True)),
                weighting=pc.get("weighting", "phat"),
            )
            if float(pc.get("adv", 0.0)) > 0:
                self.adv_v = LanguageAdversary(k=k, n_lang=int(pc.get("n_lang", 3)))
                self.adv_a = LanguageAdversary(k=k, n_lang=int(pc.get("n_lang", 3)))
            self.log_scale_frame = nn.Parameter(torch.tensor(math.log(14.0)))
            return
        self.stem_v = ArticulatoryStem(dim_v, dim_hid=dim_hid, n_heads=eff_heads, head_dim=eff_hdim)
        self.stem_a = ArticulatoryStem(dim_a, dim_hid=dim_hid, n_heads=eff_heads, head_dim=eff_hdim)

        if arch == "biencoder":
            self.head = BiEncoderHead(max_lag=max_lag, delta_in=delta_in, delta_out=delta_out)
        elif arch == "acv":
            self.head = ACVHead(
                n_heads=eff_heads,
                dim_cv=dim_cv,
                max_lag=max_lag,
                delta_in=delta_in,
                delta_out=delta_out,
                use_deconv=use_deconv,
                use_peak_pool=use_peak_pool,
                use_null_head=use_null_head,
            )
        else:
            raise ValueError(f"Unknown arch: {arch}")

        self.log_scale_frame = nn.Parameter(torch.tensor(math.log(14.0)))

    @property
    def scale_frame(self) -> torch.Tensor:
        return self.log_scale_frame.exp().clamp(max=80.0)

    def encode_v(
        self,
        mvsr: torch.Tensor | None = None,
        vtp: torch.Tensor | None = None,
        raw_vtp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode visual streams into normalized articulatory heads [B, T, H, d_h].

        When finetune_mvsr=True, pass raw (un-normalized) VTP [B, T, 512] via raw_vtp.
        """
        if self.finetune_mvsr:
            if raw_vtp is None:
                raise ValueError("raw_vtp required when finetune_mvsr=True")
            mvsr_norm = delta_rms_torch(self.mvsr_ft(raw_vtp))
            vtp_norm = delta_rms_torch(raw_vtp) if vtp is None else vtp.float()
            x_v = torch.cat([mvsr_norm, vtp_norm], dim=-1) if self.use_vtp else mvsr_norm
        else:
            if not self.use_mvsr:
                if vtp is None:
                    raise ValueError("vtp features required when use_mvsr=False")
                x_v = vtp.float()
                return self.stem_v(x_v)
            if mvsr is None:
                raise ValueError("mvsr features required when finetune_mvsr=False")
            if self.use_vtp:
                if vtp is None:
                    raise ValueError("vtp features required when use_vtp=True")
                x_v = torch.cat([mvsr.float(), vtp.float()], dim=-1)
            else:
                x_v = mvsr.float()
        return self.stem_v(x_v)

    def encode_a(self, mms: torch.Tensor) -> torch.Tensor:
        return self.stem_a(mms.float())

    def score_cost_volume(self, zv: torch.Tensor, za: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.arch == "phase":
            return self.head.forward_streams(zv, za)
        W = int(os.environ.get("SCORE_EVAL_WIN", "0"))  # dev check 3 Dec: score training-length windows, average
        T = min(zv.shape[1], za.shape[1])
        if W > 0 and not self.training and T > W + W // 2:
            starts = list(range(0, T - W + 1, W // 2))
            if starts[-1] != T - W:
                starts.append(T - W)
            outs = [self.head(multihead_cost_volume(zv[:, s : s + W], za[:, s : s + W], max_lag=self.max_lag)) for s in starts]
            return {k: torch.stack([o[k] for o in outs]).mean(0) for k in outs[0] if torch.is_tensor(outs[0][k])}
        vol = multihead_cost_volume(zv, za, max_lag=self.max_lag)
        return self.head(vol)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only non-frozen weights (LoRA adapters + stems + ACV head), keeping checkpoints compact (~12 MB)."""
        train_keys = {name for name, p in self.named_parameters() if p.requires_grad}
        sd = self.state_dict()
        return {k: v.detach().cpu().clone() for k, v in sd.items() if k in train_keys}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]):
        """Load compact trainable-only weights into model (strict=False verifies only expected frozen base keys differ)."""
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected[:5]}")
        bad_missing = [k for k in missing if not k.startswith("mvsr_ft.") or ".lora_" in k]
        if bad_missing:
            raise RuntimeError(f"Missing required keys in checkpoint: {bad_missing[:5]}")
