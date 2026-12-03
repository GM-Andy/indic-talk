"""PhaseSync head: a lip-sync score that reads only timing, not how much articulation evidence a clip has.

Known ideas applied here (named for what they are):
- GCC-PHAT (Knapp and Carter, 1976): generalized cross-correlation with the phase transform. The cross-spectrum of
  lip and speech channels is divided by its own magnitude, so the correlation-vs-delay curve depends only on whether
  the phases of the two streams line up at each modulation frequency, not on how large the lip motion or audio
  modulation is. beta-PHAT (divide by |C|^beta) interpolates between a plain cross-correlation (beta = 0, what the
  dot-product ArticSync head computes) and full PHAT (beta = 1).
- Studentised readout: the curve is centred and scaled by its own far-delay values, so each clip is judged
  against its own null rather than against a threshold shared by all clips.
- Gradient reversal (Ganin and Lempitsky, 2015) against a language classifier on the channel time series.

Why these three, from what we measured on SyncNet-family judges and ArticSync: confidence mixes sync with
evidence quality (kappa), the amount of usable lip-audio evidence; speaking rate changes the autocorrelation of both
streams, which widens or narrows the curve and changes how far noise peaks reach; training language moves the gap.
PHAT removes the first two from the null distribution by construction; the adversary targets the third.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverse.apply(x, lam)


class ChannelStem(nn.Module):
    """Frozen-encoder features -> K scalar channel time series, standardised per clip and channel."""

    def __init__(self, dim_in: int, k: int = 32, dim_hid: int = 256):
        super().__init__()
        self.k = k
        self.proj_in = nn.Linear(dim_in, dim_hid)
        self.dw = nn.Conv1d(dim_hid, dim_hid, kernel_size=3, padding=1, groups=dim_hid)
        self.pw = nn.Linear(dim_hid, dim_hid)
        self.norm = nn.LayerNorm(dim_hid)
        self.out = nn.Linear(dim_hid, k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = F.gelu(self.proj_in(x))
        hd = self.dw(h0.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h0 + F.gelu(self.pw(hd)))
        c = self.out(h)  # [B, T, K]
        c = c - c.mean(dim=1, keepdim=True)
        c = c / (c.std(dim=1, keepdim=True) + 1e-4)
        # [B, T, 1, K] / sqrt(K): a per-frame dot product is then a mean over channels (same scale as cosine).
        return (c / math.sqrt(self.k)).unsqueeze(2)


class PhaseHead(nn.Module):
    """beta-PHAT cross-correlation over delays, studentised per clip, then the same lag/null log-odds as ArticSync."""

    def __init__(
        self,
        max_lag: int = 15,
        delta_in: int = 1,
        delta_out: int = 3,
        beta: float | None = 1.0,
        studentise: bool = True,
        fps: float = 25.0,
        band_hz: tuple[float, float] = (0.5, 10.0),
        weighting: str = "phat",
    ):
        super().__init__()
        self.max_lag = max_lag
        self.delta_in = delta_in
        self.delta_out = delta_out
        self.studentise = studentise
        self.fps = fps
        self.band_hz = band_hz
        # "phat": divide by |C|^beta. "ht": Hannan-Thomson (maximum-likelihood GCC) weighting, the textbook fix for
        # PHAT at low coherence: phase C/|C| weighted by g2 / (1 - g2), with g2 the magnitude-squared coherence
        # estimated across the K channels. Incoherent frequencies get little weight instead of equal weight.
        self.weighting = weighting
        # beta=None: learned in (0, 1); otherwise fixed.
        self.learn_beta = beta is None
        self.raw_beta = nn.Parameter(torch.tensor(2.0)) if beta is None else None
        self.fixed_beta = 1.0 if beta is None else float(beta)
        self.log_scale = nn.Parameter(torch.tensor(math.log(4.0 if studentise else (40.0 if weighting == "ht" else 20.0))))
        self.raw_tau_null = nn.Parameter(torch.tensor(1.0 if studentise else 0.2))
        # Eval-time windowing (dev diagnosis, 3 Dec): heads train on 56-frame windows, but eval scored whole clips,
        # so the PHAT curve's scale and noise floor at eval differ from training. With eval_win > 0, a clip longer
        # than eval_win is cut into windows of eval_win frames (hop eval_win // 2) and the per-window curves are
        # averaged, so every window is scored exactly as in training. Set by PHASE_EVAL_WIN; 0 = whole clip.
        self.eval_win = int(os.environ.get("PHASE_EVAL_WIN", "0"))

    @property
    def beta(self) -> torch.Tensor:
        if self.learn_beta:
            return torch.sigmoid(self.raw_beta)
        return torch.tensor(self.fixed_beta)

    def curve(self, zv: torch.Tensor, za: torch.Tensor) -> torch.Tensor:
        """zv, za: [B, T, 1, K]. Returns r[B, 2M+1], r[d] = sum_t x(t) y(t+d) after PHAT weighting."""
        x = zv[:, :, 0, :].float()
        y = za[:, :, 0, :].float()
        T = min(x.shape[1], y.shape[1])
        x, y = x[:, :T], y[:, :T]
        M = self.max_lag
        W = self.eval_win
        if W > 0 and not self.training and T > W + W // 2:
            hop = W // 2
            starts = list(range(0, T - W + 1, hop))
            if starts[-1] != T - W:
                starts.append(T - W)
            B, K = x.shape[0], x.shape[-1]
            xs = torch.stack([x[:, s : s + W] for s in starts], dim=1).reshape(B * len(starts), W, K)
            ys = torch.stack([y[:, s : s + W] for s in starts], dim=1).reshape(B * len(starts), W, K)
            # re-standardise each window per channel, as the stem does for a training window
            xs = (xs - xs.mean(1, keepdim=True)) / (xs.std(1, keepdim=True) + 1e-4) / math.sqrt(K)
            ys = (ys - ys.mean(1, keepdim=True)) / (ys.std(1, keepdim=True) + 1e-4) / math.sqrt(K)
            self.eval_win, w0 = 0, W
            try:
                r = self.curve(xs.unsqueeze(2), ys.unsqueeze(2))
            finally:
                self.eval_win = w0
            return r.reshape(B, len(starts), -1).mean(dim=1)
        n = 1 << int(math.ceil(math.log2(T + M + 1)))
        X = torch.fft.rfft(x, n=n, dim=1)
        Y = torch.fft.rfft(y, n=n, dim=1)
        C = (X.conj() * Y).sum(dim=-1)  # [B, F] multichannel cross-spectrum
        f_hz = torch.fft.rfftfreq(n, d=1.0 / self.fps).to(C.device)
        band = ((f_hz >= self.band_hz[0]) & (f_hz <= self.band_hz[1])).float()
        mag = C.abs()
        eps = 1e-3 * mag.mean(dim=-1, keepdim=True) + 1e-8
        if self.weighting == "ht":
            sxx = (X.abs() ** 2).sum(dim=-1)
            syy = (Y.abs() ** 2).sum(dim=-1)
            g2 = (mag**2 / (sxx * syy + 1e-12)).clamp(max=0.95)
            W = C / (mag + eps) * (g2 / (1.0 - g2)) * band[None, :]
        else:
            beta = self.beta.to(C.device)
            W = C * band[None, :] / (mag + eps).pow(beta)
        r_full = torch.fft.irfft(W, n=n, dim=-1)  # r_full[d mod n]
        idx = torch.arange(-M, M + 1, device=C.device) % n
        r = r_full[:, idx]
        if not self.learn_beta and self.fixed_beta == 0.0:
            r = r / T  # plain cross-correlation as a mean over frames, the dot-product head's scale
        return r

    def forward_streams(self, zv: torch.Tensor, za: torch.Tensor) -> dict[str, torch.Tensor]:
        from .model import bayesian_posterior_log_odds

        r = self.curve(zv, za)
        M = self.max_lag
        lags = torch.arange(-M, M + 1, device=r.device)
        far = torch.abs(lags) >= self.delta_out + 1
        if self.studentise:
            rf = r[:, far]
            mu = rf.mean(dim=-1, keepdim=True)
            sd = rf.std(dim=-1, keepdim=True) + 1e-6
            rz = (r - mu) / sd
        else:
            rz = r
        sc = self.log_scale.exp().clamp(max=60.0)
        logits_lag = rz * sc
        logit_null = (self.raw_tau_null * sc).view(1, 1).expand(r.shape[0], 1)
        lo = bayesian_posterior_log_odds(logits_lag, logit_null, max_lag=M, delta_in=self.delta_in, delta_out=self.delta_out)
        return {"logits_lag": logits_lag, "logit_null": logit_null, "sync_logodds": lo, "raw_curve": rz}


class LanguageAdversary(nn.Module):
    """Predicts training language from a channel time series (through gradient reversal)."""

    def __init__(self, k: int = 32, n_lang: int = 3, hid: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(k, hid, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(hid, hid, kernel_size=5, padding=2, dilation=1), nn.GELU(),
        )
        self.fc = nn.Linear(2 * hid, n_lang)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv(z[:, :, 0, :].transpose(1, 2))  # [B, hid, T]
        return self.fc(torch.cat([h.mean(dim=-1), h.std(dim=-1)], dim=-1))
