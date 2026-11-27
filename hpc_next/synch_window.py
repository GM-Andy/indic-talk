"""Synchformer with a shorter decision window, nothing else changed.

Synchformer (LRS3 'Full Scene' checkpoint 23-12-23T18-33-57) reads a 4.8 s span as 14 segments of
16 frames with 50% overlap. Each segment gives 8 visual and 6 audio tokens. A 3-layer transformer
reads [OFF, 14*8 visual, MOD, 14*6 audio] (198 tokens, learned position per token) and classifies
the offset into 21 classes over -2..+2 s.

Segment features are computed per segment, so the decision window can be shortened by feeding the
transformer only S consecutive segments: window = (S + 1) * 8 frames = 0.64 s (S=1) .. 4.8 s (S=14).
The feature extractors, weights, input pipeline and the offset head stay identical. Only the number
of segments the transformer integrates changes. That is the single manipulated variable.

Position embeddings: "native" gives each kept token the embedding it has in the full 14-segment
window (segments k..k+S-1 keep their original positions). "start" gives them positions 0..S-1, as
the repo's own load_state_dict trimming would (it trims a prefix, which for S < 14 would also misalign
the MOD and audio tokens, so we do not use that path). "native" is primary, "start" is a sensitivity
check. Tiling: a 14-segment span is split into floor(14/S) non-overlapping sub-windows; the per-clip
score is the mean over tiles, so every window length sees the same 4.8 s of evidence.

All functions use the repo's own code (example.patch_config, get_model, get_transforms). No offset
correction is applied anywhere.
"""
import os
import sys

import numpy as np
import torch

N_SEG, TV, TA = 14, 8, 6
WINDOWS = (14, 7, 4, 2, 1)          # segments; 4.8, 2.56, 1.6, 0.96, 0.64 s


def window_sec(s):
    return (s + 1) * 8 / 25.0


def load(sy_dir, exp="23-12-23T18-33-57", device="cuda"):
    sys.path.insert(0, sy_dir)
    cwd = os.getcwd()
    os.chdir(sy_dir)
    try:
        from omegaconf import OmegaConf
        from example import patch_config
        from dataset.transforms import make_class_grid
        from scripts.train_utils import get_model, get_transforms
        cfg = patch_config(OmegaConf.load(f"logs/sync_models/{exp}/cfg-{exp}.yaml"))
        if device == "cpu":         # CPU only: the half-precision RGB transform needs float here
            for t in cfg.transform_sequence_test:
                t.target = str(t.target).replace("RGBToHalfToZeroOne", "RGBToFloatToZeroOne")
        _, model = get_model(cfg, torch.device(device))
        sd = torch.load(f"logs/sync_models/{exp}/{exp}.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"])
        model.eval()
        tf = get_transforms(cfg, ["test"])["test"]
        n_cls = cfg.model.params.transformer.params.off_head_cfg.params.out_features
        grid = make_class_grid(-cfg.data.max_off_sec, cfg.data.max_off_sec, n_cls).numpy()
        assert int(cfg.data.n_segments) == N_SEG, cfg.data.n_segments
    finally:
        os.chdir(cwd)
    return model, tf, grid, cfg


@torch.no_grad()
def features(model, batch, device, half):
    """Per-segment token features: vis (B, 14, 8, D), aud (B, 14, 6, D)."""
    vid, aud = batch["video"].to(device), batch["audio"].to(device)
    with torch.autocast("cuda", enabled=half and device != "cpu"):
        v = model.vproj(model.extract_vfeats(vid, for_loop=False))
        a = model.aproj(model.extract_afeats(aud, for_loop=False))
    assert v.shape[1:3] == (N_SEG, TV) and a.shape[1:3] == (N_SEG, TA), (v.shape, a.shape)
    return v, a


def _pos_index(k, s, mode):
    vk = k if mode == "native" else 0
    vis = list(range(1 + vk * TV, 1 + (vk + s) * TV))
    aud0 = 2 + N_SEG * TV
    aud = list(range(aud0 + vk * TA, aud0 + (vk + s) * TA))
    return [0] + vis + [1 + N_SEG * TV] + aud


@torch.no_grad()
def window_logits(model, v, a, k, s, mode="native", device="cuda", half=True):
    """Offset logits from segments k..k+s-1 only. s=14, k=0 equals the official forward pass."""
    tr = model.transformer
    vs = v[:, k:k + s].reshape(v.shape[0], s * TV, -1)
    as_ = a[:, k:k + s].reshape(a.shape[0], s * TA, -1)
    B = vs.shape[0]
    with torch.autocast("cuda", enabled=half and device != "cpu"):
        off = tr.OFF_tok.expand(B, 1, -1)
        mod = tr.MOD_tok.expand(B, 1, -1)
        x = torch.cat((off, tr.vis_in_lnorm(vs), mod, tr.aud_in_lnorm(as_)), dim=1)
        pe = tr.pos_emb_cfg.pos_emb[:, _pos_index(k, s, mode), :]
        x = tr.drop(x + pe)
        x = tr.ln_f(tr.blocks(x))
        return tr.off_head(x[:, 0, :]).float()


def tiles(s):
    return [i * s for i in range(N_SEG // s)]
