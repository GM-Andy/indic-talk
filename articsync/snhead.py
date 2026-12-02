"""SyncNet's design on top of any frozen per-frame lip and speech features.

Third head in the encoder-controlled comparison (PREREG_ENCODER_DESIGN.md). It keeps SyncNet's design
(Chung and Zisserman, "Out of time", ACCV workshops 2016, and the released syncnet_python scorer): two
separate streams map a 0.2 s window (5 frames at 25 fps) of video and of audio to embeddings, trained with
a contrastive loss on Euclidean distance, where positives are in-sync pairs and negatives are the same clip
with the audio shifted by a random offset. A clip is scored as syncnet_python does: the distance between
video and audio embeddings is averaged over frames for each offset in -15..+15, and the confidence is the
median of that curve minus its minimum; the offset estimate is the arg min.

Differences forced by our features: each stream's convolutional trunk is replaced by a two-layer MLP over
the flattened 5-frame window of frozen features (the trunk turned pixels and MFCCs into features; our
inputs already are features), with BatchNorm and ReLU as in SyncNet. Embeddings are 1024-d, as in the
released syncnet_v2 model.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SN_WIN = 5
SN_EMB = 1024
MAX_LAG = 15


def stream(dim_in: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(SN_WIN * dim_in, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        nn.Linear(1024, SN_EMB),
    )


class SyncNetHead(nn.Module):
    def __init__(self, dim_v: int, dim_a: int):
        super().__init__()
        self.v_net, self.a_net = stream(dim_v), stream(dim_a)

    @staticmethod
    def windows(x: torch.Tensor) -> torch.Tensor:
        """[B, T, d] -> [B, T-4, 5*d]: every 5-frame window, frame-major."""
        return x.unfold(1, SN_WIN, 1).transpose(2, 3).reshape(x.shape[0], x.shape[1] - SN_WIN + 1, -1)

    def embed_v(self, v: torch.Tensor) -> torch.Tensor:
        """v [B, 5, d] -> [B, 1024]."""
        return self.v_net(v.reshape(v.shape[0], -1))

    def embed_a(self, a: torch.Tensor) -> torch.Tensor:
        return self.a_net(a.reshape(a.shape[0], -1))

    def embed_seq(self, x: torch.Tensor, net: nn.Module) -> torch.Tensor:
        """x [T, d] -> [T-4, 1024], one embedding per 5-frame window."""
        w = self.windows(x[None])[0]
        return net(w)


def contrastive_loss(ev: torch.Tensor, ea: torch.Tensor, y: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """SyncNet's loss: y d^2 + (1 - y) max(margin - d, 0)^2, averaged, with d the Euclidean distance."""
    d = torch.linalg.norm(ev - ea, dim=-1)
    return 0.5 * (y * d.pow(2) + (1 - y) * F.relu(margin - d).pow(2)).mean()


@torch.no_grad()
def clip_curves(head: SyncNetHead, v: torch.Tensor, auds: list[torch.Tensor], max_lag: int = MAX_LAG) -> torch.Tensor:
    """syncnet_python's distance curves. v [T, dv]; auds list of [T_i, da]. For each candidate audio, the mean
    over frames of ||v_t - a_{t+d}|| for d in -max_lag..max_lag, with the audio embeddings padded with zeros
    at the edges as syncnet_python (calc_pdist) pads: [N, 2*max_lag+1]."""
    head.eval()
    T = min(v.shape[0], min(a.shape[0] for a in auds))
    ev = head.embed_seq(v[:T], head.v_net)                                  # [L, E]
    L = ev.shape[0]
    curves = []
    for a in auds:
        ea = head.embed_seq(a[:T], head.a_net)
        pad = torch.cat([ea.new_zeros(max_lag, ea.shape[1]), ea, ea.new_zeros(max_lag, ea.shape[1])])
        stack = torch.stack([pad[max_lag + d : max_lag + d + L] for d in range(-max_lag, max_lag + 1)])  # [NL, L, E]
        curves.append(torch.linalg.norm(stack - ev[None], dim=-1).mean(1))
    return torch.stack(curves).float()


def score_from_curves(C: torch.Tensor, max_lag: int = MAX_LAG, score: str = "conf") -> dict:
    """score "conf" (native): median - min, offset = arg min. score "lo": near against far, as our scoring and
    the shift-aware score we give released SyncNet (scripts/eval_baselines.py): best distance at |d| >= 4
    minus best distance at |d| <= 2."""
    M = max_lag
    if score == "lo":
        far = torch.cat([C[:, : M - 3], C[:, M + 4 :]], dim=1).min(dim=1).values
        conf = far - C[:, M - 2 : M + 3].min(dim=1).values
    else:
        conf = C.median(dim=1).values - C.min(dim=1).values
    return {
        "sync_logodds": conf.cpu().numpy().astype(np.float32),
        "pred_offset": (C.argmin(dim=1) - M).float().cpu().numpy().astype(np.float32),
    }


@torch.no_grad()
def score_clip(head: SyncNetHead, v: torch.Tensor, auds: list[torch.Tensor], max_lag: int = MAX_LAG,
               score: str = "conf") -> dict:
    return score_from_curves(clip_curves(head, v, auds, max_lag), max_lag, score)
