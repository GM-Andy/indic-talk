"""LagJudge head on cached AV-HuBERT hidden states.

Input per pair: video states V [B, E, Ly, T, 768] and audio states A [B, E, Ly, T, 768]
(E encoders: en, ja; Ly = 4 stored layers, last = what stock AV-HuBERT reads).
1. Layer routing: softmax weights over layers, per encoder and stream, then concat encoders.
2. Projection LayerNorm -> Linear(E*768, 256), two residual temporal Conv1d blocks (k=5, dilation 1, 2).
3. Evidence normalisation (optional): per clip and channel, subtract the temporal mean and divide by the
   temporal std, so a clip with little lip motion is scored on the shape of its motion, not its size.
4. Lag-correlation map C[t, d] = cos(v_t, a_{t+d}), d in -15..15, t with all lags valid.
5. Lag network (optional): small 2D CNN over the (time, lag) map with C and its per-frame lag z-score as
   channels; outputs a per-(t, d) logit and a per-t attention logit; clip lag logits l_d = sum_t w_t S[t, d].
   Without it: l_d = s * mean_t C[t, d] (a learned-temperature cosine curve).
6. A learned "unrelated" logit l_null. Output: 32 logits (31 lags + unrelated).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

M = 15
NL = 2 * M + 1


class TBlock(nn.Module):
    def __init__(self, h, dil):
        super().__init__()
        self.c1 = nn.Conv1d(h, h, 5, padding=2 * dil, dilation=dil)
        self.c2 = nn.Conv1d(h, h, 1)
        self.n = nn.GroupNorm(1, h)

    def forward(self, x):  # [B, h, T]
        return x + self.c2(F.gelu(self.n(self.c1(x))))


class Stream(nn.Module):
    def __init__(self, n_enc, n_lay, d=768, h=256, mix=True, evnorm=True):
        super().__init__()
        self.mix, self.evnorm, self.n_lay = mix, evnorm, n_lay
        self.w = nn.Parameter(torch.zeros(n_enc, n_lay))
        self.ln = nn.LayerNorm(n_enc * d)
        self.proj = nn.Linear(n_enc * d, h)
        self.blocks = nn.Sequential(TBlock(h, 1), TBlock(h, 2))
        self.drop = nn.Dropout(0.1)

    def forward(self, x):  # [B, E, Ly, T, D] -> [B, T, h] unit vectors
        if self.mix:
            w = torch.softmax(self.w, dim=-1)[None, :, :, None, None]
            x = (x * w).sum(2)
        else:
            x = x[:, :, -1]
        B, E, T, D = x.shape
        x = self.proj(self.drop(self.ln(x.permute(0, 2, 1, 3).reshape(B, T, E * D))))
        x = self.blocks(x.transpose(1, 2))  # [B, h, T]
        if self.evnorm:
            x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-4)
        return F.normalize(x.transpose(1, 2), dim=-1)


def lag_map(v, a):
    """v, a: [B, T, h] -> C [B, T-2M, 31], C[b, i, j] = <v[M+i], a[M+i+j-M]>."""
    T = v.shape[1]
    t = torch.arange(M, T - M, device=v.device)
    idx = t[:, None] + torch.arange(-M, M + 1, device=v.device)[None]
    return torch.einsum("btd,btld->btl", v[:, M:T - M], a[:, idx])


class LagNet(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, ch, (5, 5), padding=(2, 2)), nn.GELU(),
            nn.Conv2d(ch, ch, (5, 5), padding=(4, 2), dilation=(2, 1)), nn.GELU(),
            nn.Conv2d(ch, ch, (5, 3), padding=(4, 1), dilation=(2, 1)), nn.GELU(),
            nn.Conv2d(ch, 2, 1))

    def forward(self, C):  # [B, T', 31]
        z = (C - C.mean(-1, keepdim=True)) / (C.std(-1, keepdim=True) + 1e-4)
        o = self.net(torch.stack([C, z], 1))  # [B, 2, T', 31]
        S, g = o[:, 0], o[:, 1].amax(-1)  # [B, T', 31], [B, T']
        w = torch.softmax(g, dim=-1)
        return (w[:, :, None] * S).sum(1), w


class LagJudge(nn.Module):
    def __init__(self, n_enc=2, n_lay=4, mix=True, evnorm=True, lagnet=True, h=256):
        super().__init__()
        self.cfg = dict(n_enc=n_enc, n_lay=n_lay, mix=mix, evnorm=evnorm, lagnet=lagnet, h=h)
        self.sv = Stream(n_enc, n_lay, h=h, mix=mix, evnorm=evnorm)
        self.sa = Stream(n_enc, n_lay, h=h, mix=mix, evnorm=evnorm)
        self.lagnet = LagNet() if lagnet else None
        self.scale = nn.Parameter(torch.tensor(3.4))  # exp = 30
        self.null = nn.Parameter(torch.tensor(0.0))

    def embed(self, V, A):
        return self.sv(V), self.sa(A)

    def logits_from(self, v, a):
        C = lag_map(v, a)
        if self.lagnet is not None:
            l, _ = self.lagnet(C)
        else:
            l = self.scale.exp() * C.mean(1)
        return torch.cat([l, self.null.expand(l.shape[0], 1)], -1), C  # [B, 32]

    def forward(self, V, A):
        v, a = self.embed(V, A)
        return self.logits_from(v, a)[0]


def scores(logits):
    """Harness metrics from [B, 32] logits. Lag index j <-> d = j - M (video t matches audio t+d)."""
    lp = torch.log_softmax(logits.float(), -1)
    lag, nul = lp[:, :NL], lp[:, NL]
    d = torch.arange(-M, M + 1, device=logits.device).abs()
    return {
        "conf": (lag.max(-1).values - nul),
        "conf_local": torch.logsumexp(lag[:, d <= 3], -1) - nul,
        "conf_loc2": torch.logsumexp(lag[:, d <= 2], -1) - nul,
        "pred_offset": -(lag.argmax(-1) - M),
        "p_sync": lag.exp().sum(-1),
        "l0": logits[:, M],
    }
