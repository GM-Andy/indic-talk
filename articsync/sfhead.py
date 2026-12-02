"""Synchformer's synchronisation module on top of any frozen per-frame lip and speech features.

This is the second head in the encoder-controlled comparison (PREREG_ENCODER_DESIGN.md). It keeps
Synchformer's design: a linear projection of each stream to 768-d, a LayerNorm per stream, one sequence
[OFF, v_1..v_W, MOD, a_1..a_W] with a learned position embedding, 3 transformer blocks (8 heads), and a
linear classifier over offsets read from the OFF token, trained with cross-entropy on in-sync and shifted
pairs only (no wrong-speaker pairs). The transformer, its blocks and its initialisation are ported from
github.com/v-iashin/Synchformer (model/sync_model.py GlobalTransformer, model/modules/transformer.py Block;
MIT License, Copyright (c) 2024 Vladimir Iashin).

Differences from the released Synchformer, all forced by our features: tokens are per-frame features at
25 fps instead of Motionformer/AST segment tokens, the window is W = 50 frames (2 s) instead of 4.8 s so
that every test clip fits, and the 31 offset classes are -15..+15 frames (40 ms apart) instead of 21
classes 200 ms apart, so the head resolves the same shifts as ArticSync. A clip is scored by averaging
class probabilities over windows covering it; the accept score is the log-odds of an offset within
+-2 frames (+-80 ms, about the width of Synchformer's zero-offset class).
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from articsync.model import bayesian_posterior_log_odds

N_EMBD, N_HEAD, N_LAYER, PDROP = 768, 8, 3, 0.1
MAX_LAG = 15
NEAR = 2


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.key, self.query, self.value = (nn.Linear(N_EMBD, N_EMBD) for _ in range(3))
        self.attn_drop, self.resid_drop = nn.Dropout(PDROP), nn.Dropout(PDROP)
        self.proj = nn.Linear(N_EMBD, N_EMBD)

    def forward(self, x):
        B, T, C = x.size()
        k = self.key(x).view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2)
        q = self.query(x).view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2)
        v = self.value(x).view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2)
        att = F.softmax((q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1))), dim=-1)
        y = (self.attn_drop(att) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        self.attn = SelfAttention()
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(), nn.Linear(4 * N_EMBD, N_EMBD), nn.Dropout(PDROP))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)


class SyncTransformerHead(nn.Module):
    """vproj/aproj + Synchformer GlobalTransformer + offset classifier over 2*MAX_LAG+1 classes."""

    def __init__(self, dim_v: int, dim_a: int, win: int = 50, max_lag: int = MAX_LAG, n_null: int = 0):
        super().__init__()
        self.win, self.max_lag, self.n_null = win, max_lag, n_null
        self.vproj, self.aproj = nn.Linear(dim_v, N_EMBD), nn.Linear(dim_a, N_EMBD)
        self.vis_in_lnorm, self.aud_in_lnorm = nn.LayerNorm(N_EMBD), nn.LayerNorm(N_EMBD)
        self.OFF_tok = nn.Parameter(torch.randn(1, 1, N_EMBD))
        self.MOD_tok = nn.Parameter(torch.randn(1, 1, N_EMBD))
        self.pos_emb = nn.Parameter(torch.randn(1, 2 * win + 2, N_EMBD))
        self.drop = nn.Dropout(PDROP)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.off_head = nn.Linear(N_EMBD, 2 * max_lag + 1 + n_null)  # n_null=1: ArticSync's objective adds a no-sync state
        self.apply(init_weights)  # as Synchformer: applied after construction; the vproj/aproj Linears get it too

    def forward(self, v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """v [B, W, dim_v], a [B, W, dim_a] (raw features) -> offset logits [B, 2*max_lag+1]."""
        B = v.shape[0]
        v = self.vis_in_lnorm(self.vproj(v))
        a = self.aud_in_lnorm(self.aproj(a))
        x = torch.cat((self.OFF_tok.expand(B, -1, -1), v, self.MOD_tok.expand(B, -1, -1), a), dim=1)
        x = self.drop(x + self.pos_emb)
        x = self.ln_f(self.blocks(x))
        return self.off_head(x[:, 0, :])


def window_starts(T: int, win: int, stride: int) -> list[int]:
    if T <= win:
        return [0]
    n = int(math.ceil((T - win) / stride)) + 1
    return sorted({int(round(x)) for x in np.linspace(0, T - win, n)})


@torch.no_grad()
def clip_probs(head: SyncTransformerHead, v: torch.Tensor, auds: list[torch.Tensor], stride: int = 25) -> torch.Tensor:
    """v [T, dim_v]; auds list of [T_i, dim_a] (true, shifted and donor audio). Class probabilities averaged
    over windows of head.win frames covering the clip: [N, 2*max_lag+1 (+1 no-sync)]."""
    W = head.win
    T = min(v.shape[0], min(a.shape[0] for a in auds))
    if T < W:  # pad by repeating the last frame; only clips with 50 <= T < W would need it
        pad = W - T
        v = torch.cat([v[:T], v[T - 1 : T].expand(pad, -1)])
        auds = [torch.cat([a[:T], a[T - 1 : T].expand(pad, -1)]) for a in auds]
        T = W
    starts = window_starts(T, W, stride)
    vw = torch.stack([v[s : s + W] for s in starts])                      # [n, W, dv]
    N, n = len(auds), len(starts)
    aw = torch.stack([torch.stack([a[s : s + W] for s in starts]) for a in auds])  # [N, n, W, da]
    logits = head(vw.unsqueeze(0).expand(N, -1, -1, -1).reshape(N * n, W, -1), aw.reshape(N * n, W, -1))
    return torch.softmax(logits.float(), -1).view(N, n, -1).mean(1)


def score_from_probs(p: torch.Tensor, max_lag: int = MAX_LAG, n_null: int = 0, score: str = "near") -> dict:
    """score "near": log-odds of mass within +-2 frames against the rest (Synchformer-style).
    score "lo": ArticSync's prior-balanced log-odds (|d| <= 2 against |d| >= 4 or no-sync), as scoring.py."""
    M, N = max_lag, p.shape[0]
    lags = p[:, : 2 * M + 1]
    if score == "lo":
        lp = torch.log(p.clamp_min(1e-12))
        null = lp[:, 2 * M + 1] if n_null else torch.full((N,), -1e4, device=p.device)
        lo = bayesian_posterior_log_odds(lp[:, : 2 * M + 1], null, max_lag=M, delta_in=NEAR, delta_out=NEAR + 2)
    else:
        near = (lags[:, M - NEAR : M + NEAR + 1].sum(-1) / p.sum(-1)).clamp(1e-6, 1 - 1e-6)
        lo = torch.log(near / (1 - near))
    return {
        "sync_logodds": lo.cpu().numpy().astype(np.float32),
        "pred_offset": (lags.argmax(-1) - M).float().cpu().numpy().astype(np.float32),
    }


@torch.no_grad()
def score_clip(head: SyncTransformerHead, v: torch.Tensor, auds: list[torch.Tensor], stride: int = 25,
               score: str = "near") -> dict:
    return score_from_probs(clip_probs(head, v, auds, stride), head.max_lag, head.n_null, score)
