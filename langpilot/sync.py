"""SyncNet-style judge trained from scratch, data on the GPU (research/langpilot/PREREG.md).

The network is the colour SyncNet that Wav2Lip uses as its lip-sync expert (Prajwal et al., 2020):
5 RGB frames of the lower half of a 96x96 face against 16 mel frames (0.2 s), conv towers with
residual blocks, ReLU embeddings, cosine similarity, binary cross-entropy. We add adaptive pooling
so odd crop sizes cannot break the shapes. Nothing is pretrained.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FPS, MEL_FPS, T_V, T_A = 25, 80, 5, 16
MEL_PER_FRAME = MEL_FPS / FPS          # 3.2


class Conv(nn.Module):
    def __init__(self, cin, cout, k, s, p, residual=False):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cin, cout, k, s, p), nn.BatchNorm2d(cout))
        self.residual = residual

    def forward(self, x):
        y = self.c(x)
        return F.relu(y + x if self.residual else y)


def _res(c, n):
    return [Conv(c, c, 3, 1, 1, residual=True) for _ in range(n)]


class SyncNet(nn.Module):
    def __init__(self, head="w2l", exact=False):
        super().__init__()
        # head "w2l": Wav2Lip's BCE on the cosine itself. head "logit": BCE on s * cos + b with a learnable
        # scale s (init 10) and bias b (init -5), as in contrastive sync judges.
        # head "mw": multi-way matching (Chung et al., "Perfect match", ICASSP 2019): one audio window
        # against the in-sync video window and N_NEG shifted windows of the same clip, softmax over s * cos.
        self.head = head
        self.t_v, self.t_a = T_V, T_A
        self.log_s = nn.Parameter(torch.tensor(math.log(10.0)))
        self.b = nn.Parameter(torch.tensor(-5.0))
        self.face = nn.Sequential(
            Conv(15, 32, (7, 7), 1, 3),
            Conv(32, 64, 5, (1, 2), 1), *_res(64, 2),
            Conv(64, 128, 3, 2, 1), *_res(128, 3),
            Conv(128, 256, 3, 2, 1), *_res(256, 2),
            # exact=False (the pilot's "sn" judge) differs from Wav2Lip's SyncNet_color in two places, found on
            # 9 Dec when loading the released expert: one 512-channel residual block instead of two, and
            # padding 1 instead of 0 in the second-last 3x3 conv (adaptive pooling then gives 1x1).
            # exact=True ("w2l" arch) is Wav2Lip's network layer for layer, so its released weights load.
            Conv(256, 512, 3, 2, 1), *_res(512, 2 if exact else 1),
            Conv(512, 512, 3, 2, 1), Conv(512, 512, 3, 1, 0 if exact else 1), Conv(512, 512, 1, 1, 0),
            nn.AdaptiveAvgPool2d(1))
        self.audio = nn.Sequential(
            Conv(1, 32, 3, 1, 1), *_res(32, 2),
            Conv(32, 64, 3, (3, 1), 1), *_res(64, 2),
            Conv(64, 128, 3, 3, 1), *_res(128, 2),
            Conv(128, 256, 3, (3, 2), 1), *_res(256, 2),
            Conv(256, 512, 3, 1, 0), Conv(512, 512, 1, 1, 0),
            nn.AdaptiveAvgPool2d(1))

    def embed_v(self, v):              # v: [B, 15, 48, 96] float in [0, 1]
        return F.normalize(self.face(v).flatten(1), dim=1)

    def embed_a(self, a):              # a: [B, 1, 80, 16]
        return F.normalize(self.audio(a).flatten(1), dim=1)

    def forward(self, v, a):
        ev, ea = self.embed_v(v), self.embed_a(a)
        if len(ev) != len(ea):         # multi-way batch: [B * K] video windows against [B] audio windows
            return (ev.view(len(ea), -1, ev.shape[1]) * ea[:, None]).sum(2)
        return (ev * ea).sum(1)


N_NEG = 4


def sync_loss(cos, y, model=None):
    if model is not None and model.head == "mw":          # cos: [B, 1 + N_NEG], column 0 is in sync
        return F.cross_entropy(model.log_s.exp() * cos.float(), y.long())
    if model is not None and model.head == "logit":
        return F.binary_cross_entropy_with_logits(model.log_s.exp() * cos.float() + model.b, y)
    if model is not None and model.head != "w2l":
        raise ValueError(model.head)
    return F.binary_cross_entropy(cos.float().clamp(1e-6, 1 - 1e-6), y)


class GPUData:
    """All clips of one arm on the GPU: frames uint8 [Nf, 48, 96, 3], mel f16 [Nm, 80]."""

    def __init__(self, clips, dev, t_v=T_V, t_a=T_A):
        self.t_v, self.t_a = t_v, t_a
        fr = [c["frames"] for c in clips]; me = [c["mel"].T for c in clips]
        self.nf = torch.tensor([len(f) for f in fr], device=dev)
        self.nm = torch.tensor([len(m) for m in me], device=dev)
        self.f_off = torch.cumsum(self.nf, 0) - self.nf
        self.m_off = torch.cumsum(self.nm, 0) - self.nm
        self.frames = torch.from_numpy(np.concatenate(fr)).to(dev)
        self.mel = torch.from_numpy(np.concatenate(me).astype(np.float16)).to(dev)
        # last usable start frame per clip: 5 video frames and 16 mel frames must fit
        last_v = self.nf - t_v
        last_a = torch.floor((self.nm - t_a).float() / MEL_PER_FRAME).long()
        self.last = torch.minimum(last_v, last_a)
        ok = self.last >= 20
        self.w = (self.last.clamp(min=0) * ok).float()
        self.dev = dev

    def video(self, c, t):
        idx = self.f_off[c, None] + t[:, None] + torch.arange(self.t_v, device=self.dev)
        x = self.frames[idx]                                   # [B, 5, 48, 96, 3]
        return x.permute(0, 1, 4, 2, 3).flatten(1, 2).float().div_(255)

    def audio(self, c, t):
        ms = torch.floor(t.float() * MEL_PER_FRAME).long()
        idx = self.m_off[c, None] + ms[:, None] + torch.arange(self.t_a, device=self.dev)
        return self.mel[idx].float().transpose(1, 2).unsqueeze(1)  # [B, 1, 80, 16]

    def shifted(self, t, L, g):
        """A video start 2..15 frames away from t (either side) that stays inside the clip."""
        B = len(t)
        k = torch.randint(2, 16, (B,), device=self.dev, generator=g)
        sgn = torch.where(torch.rand(B, device=self.dev, generator=g) < 0.5, -1, 1)
        tv = t + sgn * k
        tv = torch.where((tv < 0) | (tv > L), t - sgn * k, tv)
        bad = (tv < 0) | (tv > L)
        return torch.where(bad, (t + L // 2) % (L + 1), tv)     # very short clip: any other window

    def starts(self, B, g):
        c = torch.multinomial(self.w, B, replacement=True, generator=g)
        L = self.last[c]
        t = (torch.rand(B, device=self.dev, generator=g) * (L + 1).float()).long().clamp(max=L)
        return c, L, t

    def batch(self, B, g):
        c, L, t = self.starts(B, g)
        y = (torch.rand(B, device=self.dev, generator=g) < 0.5).float()
        tv = torch.where(y > 0, t, self.shifted(t, L, g))
        return self.video(c, tv), self.audio(c, t), y

    def batch_mw(self, B, g):
        """Video [B * (1 + N_NEG)] grouped per sample (in-sync window first), audio [B], target 0."""
        c, L, t = self.starts(B, g)
        tv = torch.stack([t] + [self.shifted(t, L, g) for _ in range(N_NEG)], 1)    # [B, 1 + N_NEG]
        cc = c[:, None].expand_as(tv)
        return self.video(cc.flatten(), tv.flatten()), self.audio(c, t), torch.zeros(B, device=self.dev)


@torch.no_grad()
def clip_curve(model, frames, mel, dev, max_off=15):
    """Mean cosine distance between video window t and audio window t+k, for k in -15..15.

    Returns (dist[31], n_windows). Video windows t run over the range where every offset fits.
    """
    v = torch.from_numpy(frames).to(dev)
    a = torch.from_numpy(mel.T.astype(np.float32)).to(dev)
    T_V, T_A = model.t_v, model.t_a
    nf = len(v); last = min(nf - T_V, int(math.floor((len(a) - T_A) / MEL_PER_FRAME)))
    ts = torch.arange(max_off, last - max_off + 1, device=dev)
    if len(ts) < 5:
        return None, 0
    allt = torch.arange(0, last + 1, device=dev)
    vi = allt[:, None] + torch.arange(T_V, device=dev)
    vx = v[vi].permute(0, 1, 4, 2, 3).flatten(1, 2).float().div_(255)
    ms = torch.floor(allt.float() * MEL_PER_FRAME).long()
    ax = a[ms[:, None] + torch.arange(T_A, device=dev)].transpose(1, 2).unsqueeze(1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev != "cpu"):
        ev = torch.cat([model.embed_v(x) for x in vx.split(512)]).float()
        ea = torch.cat([model.embed_a(x) for x in ax.split(512)]).float()
    d = []
    for k in range(-max_off, max_off + 1):
        d.append((1 - (ev[ts] * ea[ts + k]).sum(1)).mean())   # audio moved by k frames against the video
    return torch.stack(d).cpu().numpy(), len(ts)
