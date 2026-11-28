"""FactorSync: Phase-Evidence Factorized Lip-Sync Judge (SyncNet-speed).

Components:
1. Pretrained SyncNet v2 visual & audio CNN towers (frozen BN running stats, all weights trainable).
2. Differentiable Clip-Dynamic Temporal Normalization (Delta-RMS) + Visual/Audio DSR features.
3. Multi-scale dilated 1D temporal phase encoder (dilations 1, 2, 4 -> ~1.4s context) on [z, dz].
4. Bounded-temperature lag cross-correlation (prevents softmax saturation cliffs).
5. Factorized Joint Audio-Visual Evidence Head predicting per-window precision kappa_t and calibrated
   evidence probability, enabling precision-weighted pooling and cross-window phase coherence abstention.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VSHIFT = 15
WIN_SIZE = 2 * VSHIFT + 1  # 31


class DilatedPhaseBlock(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=5, padding=2 * dilation, dilation=dilation, groups=dim)
        self.pw = nn.Conv1d(dim, dim, kernel_size=1)
        self.norm = nn.GroupNorm(8, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(F.gelu(self.norm(self.dw(x))))


class FactorSyncHead(nn.Module):
    """Lightweight (~0.65M params) phase-evidence decoupling module on top of SyncNet 1024-d streams."""

    def __init__(self, in_dim: int = 1024, hid_dim: int = 128):
        super().__init__()
        self.v_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.Conv1d(in_dim * 2, hid_dim, 1), nn.GroupNorm(8, hid_dim), nn.GELU())
        self.v_blocks = nn.Sequential(
            DilatedPhaseBlock(hid_dim, 1),
            DilatedPhaseBlock(hid_dim, 2),
            DilatedPhaseBlock(hid_dim, 4),
        )
        self.a_blocks = nn.Sequential(
            DilatedPhaseBlock(hid_dim, 1),
            DilatedPhaseBlock(hid_dim, 2),
            DilatedPhaseBlock(hid_dim, 4),
        )
        self.v_head = nn.Conv1d(hid_dim, hid_dim, 1)
        self.a_head = nn.Conv1d(hid_dim, hid_dim, 1)
        # Temperature bounded in [0.07, 0.50] so logits cannot saturate into a cliff
        self.raw_tau = nn.Parameter(torch.tensor(0.0))
        # Joint audio-visual evidence MLP: [peak_margin, neg_entropy, log_v_rel, log_a_rel, log_dsr_v, log_dsr_a]
        self.ev_mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Binary swap head calibration scale & bias on clip local confidence
        self.swap_scale = nn.Parameter(torch.tensor(4.0))
        self.swap_bias = nn.Parameter(torch.tensor(-1.5))

    def tau(self) -> torch.Tensor:
        return 0.07 + (0.50 - 0.07) * torch.sigmoid(self.raw_tau)

    @staticmethod
    def decompose_stream(x: torch.Tensor):
        """x: [B, T, D] -> z_cat [B, 2D, T], rel_energy [B, T], dsr [B, 1]."""
        mu = x.mean(dim=1, keepdim=True)
        dyn = x - mu
        # Per-window dynamic norm and clip-level RMS
        win_norm = torch.linalg.norm(dyn, dim=-1)  # [B, T]
        rms = torch.sqrt((win_norm ** 2).mean(dim=1, keepdim=True) + 1e-6)  # [B, 1]
        static_norm = torch.linalg.norm(mu.squeeze(1), dim=-1, keepdim=True)  # [B, 1]
        dsr = rms / (static_norm + 1e-6)  # [B, 1]
        rel_energy = win_norm / (rms + 1e-6)  # [B, T]

        z = dyn / (rms.unsqueeze(-1) + 1e-6)  # [B, T, D]
        dz = torch.zeros_like(z)
        if z.shape[1] > 1:
            dz[:, 1:] = z[:, 1:] - z[:, :-1]
            dz[:, 0] = dz[:, 1]
        dz_rms = torch.sqrt((dz ** 2).sum(dim=-1).mean(dim=1, keepdim=True) + 1e-6)
        dz = dz / (dz_rms.unsqueeze(-1) + 1e-6)
        return torch.cat([z, dz], dim=-1).transpose(1, 2), rel_energy, dsr

    def forward_from_embeddings(self, v_raw: torch.Tensor, a_raw: torch.Tensor, L: int = None, vshift: int = VSHIFT):
        """v_raw: [B, Tv, 1024], a_raw: [B, Ta, 1024].
        If L is provided (training): Tv == L, Ta == L + 2*vshift.
        If L is None (eval): Tv == Ta == T; pads a_raw by vshift on both sides.
        Returns dict with per-window logits [B, Lv, 31], clip logits [B, 31], kappa [B, Lv], ev_logits [B, Lv], coherence [B].
        """
        B, Tv, _ = v_raw.shape
        v_cat, v_rel, dsr_v = self.decompose_stream(v_raw)
        a_cat, a_rel, dsr_a = self.decompose_stream(a_raw)

        zv = F.normalize(self.v_head(self.v_blocks(self.v_proj(v_cat))).transpose(1, 2), dim=-1)
        za = F.normalize(self.a_head(self.a_blocks(self.a_proj(a_cat))).transpose(1, 2), dim=-1)

        win = 2 * vshift + 1
        if L is None:
            L_use = min(Tv, a_raw.shape[1])
            zv_c = zv[:, :L_use]
            za_use = za[:, :L_use]
            za_c = za_use
            a_pad = F.pad(za_use, (0, 0, vshift, vshift))
            a_win = a_pad.unfold(1, win, 1).permute(0, 1, 3, 2)  # [B, L, 31, H]
            v_rel_c = v_rel[:, :L_use]
            a_rel_c = a_rel[:, :L_use]
        else:
            L_use = L
            zv_c = zv
            za_c = za[:, vshift : vshift + L_use]
            a_win = za.unfold(1, win, 1).permute(0, 1, 3, 2)  # [B, L, 31, H]
            v_rel_c = v_rel
            a_rel_c = a_rel[:, vshift : vshift + L_use]

        tau = self.tau()
        # Cosine similarity in [-1, 1] scaled by 1/tau; k=0..30 where k=vshift is lag 0
        cos_mat = (zv_c.unsqueeze(2) * a_win).sum(dim=-1)  # [B, L, 31]
        win_logits = cos_mat / tau  # [B, L, 31]

        # Joint audio-visual per-window evidence descriptors (computed on detached lag distribution sharpness + energies)
        p_win = F.softmax(win_logits.detach(), dim=-1)
        entropy = -(p_win * torch.log(p_win.clamp_min(1e-8))).sum(dim=-1)
        neg_ent = math.log(win) - entropy  # [B, L]
        peak_margin = cos_mat.detach().max(dim=-1).values - cos_mat.detach().median(dim=-1).values
        u = torch.stack(
            [
                peak_margin,
                neg_ent,
                torch.log(v_rel_c.detach() + 1e-3),
                torch.log(a_rel_c.detach() + 1e-3),
                torch.log1p(dsr_v.detach()).expand(-1, L_use),
                torch.log1p(dsr_a.detach()).expand(-1, L_use),
            ],
            dim=-1,
        )  # [B, L, 6]
        ev_logits = self.ev_mlp(u).squeeze(-1)  # [B, L]
        kappa = F.softplus(ev_logits) + 0.05  # [B, L]
        w = kappa / kappa.sum(dim=1, keepdim=True)  # [B, L]

        # Precision-weighted clip lag profile (in cosine space for score stability, and logit space for CE)
        clip_cos = (w.unsqueeze(-1) * cos_mat).sum(dim=1)  # [B, 31]
        clip_logits = clip_cos / tau  # [B, 31]

        # Cross-window phase coherence (circular resultant length weighted by kappa)
        win_best = cos_mat.argmax(dim=-1).float()  # [B, L]
        angles = math.pi * (float(vshift) - win_best) / float(vshift)
        cx = (w * torch.cos(angles)).sum(dim=1)
        sx = (w * torch.sin(angles)).sum(dim=1)
        coherence = torch.sqrt(cx ** 2 + sx ** 2 + 1e-8)  # [B] in [0, 1]

        return {
            "win_logits": win_logits,
            "clip_logits": clip_logits,
            "clip_cos": clip_cos,
            "kappa": kappa,
            "ev_logits": ev_logits,
            "ev_prob": torch.sigmoid(ev_logits).mean(dim=1),
            "coherence": coherence,
            "dsr_v": dsr_v.squeeze(1),
            "dsr_a": dsr_a.squeeze(1),
            "zv_c": zv_c,
            "za_c": za_c,
        }


class FactorSyncJudge(nn.Module):
    """Full end-to-end SyncNet backbone + FactorSyncHead."""

    def __init__(self, syncnet_backbone: nn.Module, hid_dim: int = 128):
        super().__init__()
        self.backbone = syncnet_backbone
        self.head = FactorSyncHead(in_dim=1024, hid_dim=hid_dim)

    def freeze_bn(self):
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

    def forward_train(self, v_frames: torch.Tensor, m_mfcc: torch.Tensor, L: int, vshift: int = VSHIFT):
        """v_frames: [B, L+4, 224, 224, 3] uint8/float; m_mfcc: [B, 13, F]."""
        B = v_frames.shape[0]
        x = v_frames.float().permute(0, 4, 1, 2, 3)  # [B, 3, L+4, 224, 224]
        # Sliding lip pass: netcnnlip outputs [B, 512, L, 1, 1] directly
        mid = self.backbone.netcnnlip(x)[:, :, :, 0, 0].transpose(1, 2)  # [B, L, 512]
        v_emb = self.backbone.netfclip(mid.reshape(B * L, 512)).view(B, L, 1024)

        nA = L + 2 * vshift
        aw = torch.stack([m_mfcc[:, None, :, j * 4 : j * 4 + 20] for j in range(nA)], dim=1).reshape(B * nA, 1, 13, 20)
        a_emb = self.backbone.forward_aud(aw).view(B, nA, 1024)
        return self.head.forward_from_embeddings(v_emb, a_emb, L=L, vshift=vshift)

    @torch.no_grad()
    def extract_lip(self, frames_uint8, chunk: int = 64) -> torch.Tensor:
        dev = next(self.parameters()).device
        x = torch.from_numpy(frames_uint8)
        T = x.shape[0]
        nwin = T - 5
        out = []
        for s in range(0, nwin, chunk):
            e = min(nwin, s + chunk)
            v = x[s : e + 4].to(dev, non_blocking=True).float().permute(3, 0, 1, 2)[None]
            mid = self.backbone.netcnnlip(v)[0, :, :, 0, 0].transpose(0, 1)
            out.append(self.backbone.netfclip(mid).float().cpu())
        return torch.cat(out, 0)

    @torch.no_grad()
    def extract_aud(self, mfcc_np, nwin: int, batch: int = 512) -> torch.Tensor:
        dev = next(self.parameters()).device
        cct = torch.from_numpy(mfcc_np.astype("float32")).to(dev)[None, None]
        out = []
        for i in range(0, nwin, batch):
            idx = range(i, min(nwin, i + batch))
            b = torch.cat([cct[:, :, :, j * 4 : j * 4 + 20] for j in idx], 0)
            out.append(self.backbone.forward_aud(b).float().cpu())
        return torch.cat(out, 0)

    @torch.no_grad()
    def score_embeddings(self, v_emb: torch.Tensor, a_emb: torch.Tensor):
        dev = next(self.parameters()).device
        n = min(v_emb.shape[0], a_emb.shape[0])
        res = self.head.forward_from_embeddings(
            v_emb[:n].unsqueeze(0).to(dev),
            a_emb[:n].unsqueeze(0).to(dev),
            L=None,
            vshift=VSHIFT,
        )
        curve = res["clip_cos"][0].float().cpu().numpy()  # [31], higher = better match
        med = float(__import__("numpy").median(curve))
        best_idx = int(curve.argmax())
        conf = float(curve[best_idx] - med)
        pred_offset = int(VSHIFT - best_idx)
        # Local offset-tolerant confidence (|offset| <= 2 and <= 3)
        conf_loc2 = float(curve[VSHIFT - 2 : VSHIFT + 3].max() - med)
        conf_loc3 = float(curve[VSHIFT - 3 : VSHIFT + 4].max() - med)
        coh = float(res["coherence"][0].item())
        evp = float(res["ev_prob"][0].item())
        ev_score = 0.5 * coh + 0.5 * evp
        return {
            "conf": conf,
            "conf_local": conf_loc3,
            "conf_loc2": conf_loc2,
            "pred_offset": pred_offset,
            "coherence": coh,
            "ev_prob": evp,
            "ev_score": ev_score,
            "dist0": float(1.0 - curve[VSHIFT]),
        }
