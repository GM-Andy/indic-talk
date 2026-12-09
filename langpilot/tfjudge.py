"""Second judge architecture for the confirmation (research/langpilot/PREREG_CONFIRM.md).

A transformer sync judge with a 0.64 s window, closer to current judges (Synchformer, LatentSync's
StableSyncNet use 16-frame windows; Synchformer uses transformers over time) than Wav2Lip's SyncNet.
Video: 16 lower-half face frames (48x96 BGR); a small per-frame CNN gives one token per frame.
Audio: 51 mel frames (16 video frames at 3.2 mel frames per video frame); a 1-D CNN gives 16 tokens.
Each stream: 4 pre-norm transformer layers (width 256, 4 heads) with learned positions, mean pool,
linear projection, L2 norm. Cosine similarity; trained with the same multi-way matching loss as the
SyncNet arm (sync.sync_loss, head "mw"). Nothing is pretrained.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

T_V, T_A, D = 16, 51, 256


def _conv(cin, cout, s):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, s, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class _Tower(nn.Module):
    def __init__(self, n_tok, layers=4):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, n_tok, D))
        nn.init.normal_(self.pos, std=0.02)
        L = nn.TransformerEncoderLayer(D, 4, 4 * D, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(L, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)
        self.proj = nn.Linear(D, D)

    def forward(self, tok):
        x = self.norm(self.tf(tok + self.pos)).mean(1)
        return F.normalize(self.proj(x), dim=1)


class TfJudge(nn.Module):
    def __init__(self, head="mw", full_map=False):
        super().__init__()
        self.head, self.t_v, self.t_a = head, T_V, T_A
        self.log_s = nn.Parameter(torch.tensor(math.log(10.0)))
        self.b = nn.Parameter(torch.tensor(-5.0))
        # per-frame CNN: 48x96 -> 24x48 -> 12x24 -> 6x12 -> 3x6, then pool and project to D
        # full_map ("tf2"): keep the whole 3x6 map (mouth position detail) instead of pooling to 1x2
        pool, n_in = ((3, 6), 192 * 18) if full_map else ((1, 2), 384)
        self.frame = nn.Sequential(_conv(3, 32, 2), _conv(32, 64, 2), _conv(64, 128, 2), _conv(128, 192, 2),
                                   nn.AdaptiveAvgPool2d(pool), nn.Flatten(), nn.Linear(n_in, D))
        # mel CNN over time: [80, 51] -> [D, 51] -> 16 tokens
        self.mel = nn.Sequential(nn.Conv1d(80, D, 3, 1, 1), nn.GroupNorm(8, D), nn.GELU(),
                                 nn.Conv1d(D, D, 3, 1, 1), nn.GroupNorm(8, D), nn.GELU(),
                                 nn.AdaptiveAvgPool1d(T_V))
        self.vt, self.at = _Tower(T_V), _Tower(T_V)

    def embed_v(self, v):              # v: [B, 3 * 16, 48, 96] float in [0, 1]
        B = v.shape[0]
        f = self.frame(v.reshape(B * T_V, 3, v.shape[2], v.shape[3]))
        return self.vt(f.view(B, T_V, D))

    def embed_a(self, a):              # a: [B, 1, 80, 51]
        return self.at(self.mel(a[:, 0]).transpose(1, 2))

    def forward(self, v, a):
        ev, ea = self.embed_v(v), self.embed_a(a)
        if len(ev) != len(ea):         # multi-way batch: [B * K] video windows against [B] audio windows
            return (ev.view(len(ea), -1, ev.shape[1]) * ea[:, None]).sum(2)
        return (ev * ea).sum(1)


def build(arch, head):
    if arch in ("tf", "tf2"):
        return TfJudge(head, full_map=arch == "tf2")
    from sync import SyncNet
    return SyncNet(head, exact=arch == "w2l")
