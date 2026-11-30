"""ArticSync: Cross-lingual audio-visual lip-sync verification and offset estimation."""

from .model import (
    ACVDeconvBlock2D,
    ACVHead,
    ArticSyncACVModel,
    ArticulatoryStem,
    BiEncoderHead,
    LoRALinear,
    MultiVSRLoRAEncoder,
    bayesian_posterior_log_odds,
    delta_rms_torch,
    multihead_cost_volume,
)
from .scoring import clip_metrics, score_pair_curves

__all__ = [
    "ACVDeconvBlock2D",
    "ACVHead",
    "ArticSyncACVModel",
    "ArticulatoryStem",
    "BiEncoderHead",
    "LoRALinear",
    "MultiVSRLoRAEncoder",
    "bayesian_posterior_log_odds",
    "clip_metrics",
    "delta_rms_torch",
    "multihead_cost_volume",
    "score_pair_curves",
]
