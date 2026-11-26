"""More lip-sync judges behind one interface (PREREG_JUDGES.md).

Every judge exposes
    prep_video(frames, lm) -> state or None      once per clip version
    score(state, wav)      -> (score, pred_offset_frames, p_true, dist0)
where frames are the 224x224 BGR face crops of WORK/versions/<uid>/<v>.mp4 at 25 fps, lm the
MediaPipe 468-point landmarks per frame (common.mp_landmarks, None where no face) and wav a
16 kHz int16 numpy array. score is "higher = more in sync" for every judge.

Embedding judges (Wav2Lip expert, AV-HuBERT) use the same confidence as 08's StableSyncNet:
dist(d) = 1 - mean_t cos(v_t, a_{t+d}) for audio lags d in [-15, 15] frames, over a fixed range
of t so every lag averages the same frames; score = median_d dist - min_d dist (the LSE-C
construction of syncnet_python); pred_offset = -argmin_d (08's sign convention); dist0 = dist(0).

Judges:
  wav2lip_expert  Wav2Lip SyncNet_color (lipsync_expert.pth, LRS2), 5 frames (0.2 s).
  synchformer_as  Synchformer AudioSet checkpoint 24-01-04T16-39-21 (the MMAudio DeSync judge),
                  same construction as 08; score = p(true offset class).
  avh_<name>      AV-HuBERT, unimodal passes TE(V,0) and TE(0,A), last encoder layer (AVS_u of
                  Yaman et al. 2024). Checkpoints are HF folders written by convert_fairseq().
"""
import importlib
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FPS = 25.0
VS = 15                      # lag range in frames, as 08's StableSyncNet
NAN4 = (np.nan, np.nan, np.nan, np.nan)


# ---------------------------------------------------------------- shared scoring
def lag_sweep(v, a, vs=VS, start=None, stop=None):
    """v: [Nv, D] video embeddings, a: [Na, D] audio embeddings, both unit norm, row i = the
    window or frame starting at video frame i. Returns (score, pred_offset, dist0) or NaNs."""
    n = min(len(v), len(a))
    i0 = vs if start is None else start
    i1 = n - vs if stop is None else stop
    if i1 - i0 < 8:
        return np.nan, np.nan, np.nan
    t = torch.arange(i0, i1, device=v.device)
    ds = torch.stack([1 - (v[t] * a[t + d]).sum(1).mean() for d in range(-vs, vs + 1)])
    ds = ds.float().cpu().numpy()
    k = int(ds.argmin())
    return float(np.median(ds) - ds.min()), float(vs - k), float(ds[vs])


def _unit(x):
    return F.normalize(x.float().reshape(x.shape[0], -1), dim=1)


# ---------------------------------------------------------------- Wav2Lip expert
_W2L_MEL = None


def w2l_mel(x):
    """Wav2Lip audio.melspectrogram with its hparams (16 kHz, n_fft = win = 800, hop 200,
    80 mels 55-7600 Hz, preemphasis 0.97, ref 20 dB, min -100 dB, symmetric +-4), ported
    because Wav2Lip's file calls a librosa API removed in librosa 0.10."""
    global _W2L_MEL
    import librosa
    from scipy import signal
    if _W2L_MEL is None:
        _W2L_MEL = librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600)
    D = librosa.stft(y=signal.lfilter([1, -0.97], [1], x), n_fft=800, hop_length=200,
                     win_length=800)
    S = 20 * np.log10(np.maximum(1e-5, _W2L_MEL @ np.abs(D))) - 20
    return np.clip(8 * ((S + 100) / 100) - 4, -4, 4).astype(np.float32)


class Wav2LipExpert:
    """SyncNet_color from Rudrabha/Wav2Lip (models/syncnet.py, audio.py, hparams.py).
    Input as in color_syncnet_train.py: 5 BGR frames resized to 96x96, lower half, /255,
    channel-concatenated; 80 x 16 mel window starting at int(80 * frame / 25).
    Deviation: Wav2Lip crops faces with S3FD boxes; we resize our 224 tracked crops."""
    name = "wav2lip_expert"
    T = 5
    MEL_STEP = 16

    def __init__(self, w2l_dir, ckpt, device="cuda"):
        sys.path.insert(0, str(w2l_dir))
        from models.syncnet import SyncNet_color          # noqa: E402
        sys.path.remove(str(w2l_dir))
        net = SyncNet_color()
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
        self.net, self.dev = net.to(device).eval(), device

    @torch.no_grad()
    def prep_video(self, frames, lm=None):
        import cv2
        if len(frames) < self.T + 2 * VS + 8:
            return None
        x = np.stack([cv2.resize(f, (96, 96)) for f in frames]).astype(np.float32) / 255.
        x = torch.from_numpy(x[:, 48:]).permute(0, 3, 1, 2)            # [N, 3, 48, 96]
        n = len(frames) - self.T + 1
        win = torch.stack([x[i:i + self.T].reshape(-1, 48, 96) for i in range(n)])
        emb = torch.cat([_unit(self.net.face_encoder(win[c:c + 256].to(self.dev)))
                         for c in range(0, n, 256)])
        return emb

    @torch.no_grad()
    def score(self, ve, wav):
        mel = w2l_mel(wav.astype(np.float32) / 32768.0)                     # [80, Tm]
        n = ve.shape[0]
        need = int(80. * (n - 1) / FPS) + self.MEL_STEP
        if mel.shape[1] < need:
            mel = np.pad(mel, ((0, 0), (0, need - mel.shape[1])))
        aw = np.stack([mel[:, int(80. * i / FPS):int(80. * i / FPS) + self.MEL_STEP]
                       for i in range(n)])
        aw = torch.from_numpy(aw).unsqueeze(1).float()
        ae = torch.cat([_unit(self.net.audio_encoder(aw[c:c + 512].to(self.dev)))
                        for c in range(0, n, 512)])
        s, p, d0 = lag_sweep(ve, ae)
        return s, p, np.nan, d0


# ---------------------------------------------------------------- AV-HuBERT
MEAN_GRAY, STD_GRAY = 0.421, 0.165
# 96 px mouth crop of the AV-HuBERT LRS3 recipe, in units of the inter-ocular distance of
# 20words_mean_face.npy (IOD 54.29 px, crop 96 px, centred on the mean of points 48-67).
META_CROP_IOD = 96 / 54.2918
MP_EYES = ((33, 133), (362, 263))           # MediaPipe eye corners (left, right)
MP_MOUTH = (61, 291, 0, 17, 13, 14)         # corners, outer and inner lip centres
REAZON_BOX = (5, 411, 199, 187)             # landmark_indices of ReazonSpeech's extractor


def _interp(x):
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return x
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def _medfilt(x, k=5):
    p = k // 2
    xp = np.pad(x, (p, p), mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])


def mouth_rois(frames, lm, kind):
    """Grayscale mouth ROIs, 88x88 uint8, one per frame; zeros where no face was ever found.
    kind="meta": the AV-HuBERT LRS3 recipe (eye-line aligned, 1.77 IOD square on the mouth,
    96 px, centre crop 88), geometry median-smoothed over 5 frames.
    kind="reazon": ReazonSpeech's crop (square over landmarks 5, 411, 199, 187, resized to 88)."""
    import cv2
    T = len(frames)
    out = np.zeros((T, 88, 88), np.uint8)
    have = [l is not None for l in lm]
    if not any(have):
        return out, 0.0
    if kind == "reazon":
        for i, (fr, l) in enumerate(zip(frames, lm)):
            if l is None:
                continue
            P = l[list(REAZON_BOX)]
            (x0, y0), (x1, y1) = P.min(0), P.max(0)
            half = int(max(x1 - x0, y1 - y0) / 2)
            yc, xc = int(y0) + int((y1 - y0) / 2), int(x0) + int((x1 - x0) / 2)
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            patch = g[max(0, yc - half):yc + half, max(0, xc - half):xc + half]
            if patch.size:
                out[i] = cv2.resize(patch, (88, 88))
        return out, float(np.mean(have))
    cx, cy, iod, ang = (np.full(T, np.nan) for _ in range(4))
    for i, l in enumerate(lm):
        if l is None:
            continue
        el, er = l[list(MP_EYES[0])].mean(0), l[list(MP_EYES[1])].mean(0)
        m = l[list(MP_MOUTH)].mean(0)
        cx[i], cy[i] = m
        iod[i] = np.linalg.norm(er - el)
        ang[i] = math.degrees(math.atan2(er[1] - el[1], er[0] - el[0]))
    cx, cy, iod, ang = (_medfilt(_interp(z)) for z in (cx, cy, iod, ang))
    for i, fr in enumerate(frames):
        side = META_CROP_IOD * iod[i]
        M = cv2.getRotationMatrix2D((cx[i], cy[i]), ang[i], 96.0 / side)
        M[:, 2] += (48 - cx[i], 48 - cy[i])
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        out[i] = cv2.warpAffine(g, M, (96, 96), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)[4:92, 4:92]
    return out, float(np.mean(have))


def avh_audio_feats(wav, sr=16000):
    """26 log filterbanks at 100 Hz, stacked by 4 -> [T, 104] at 25 Hz, per-frame layer norm
    (AV-HuBERT hubert_dataset.py and ReazonSpeech's extractor do the same)."""
    from python_speech_features import logfbank
    fb = logfbank(wav.astype(np.float32), samplerate=sr).astype(np.float32)
    r = (-len(fb)) % 4
    if r:
        fb = np.concatenate([fb, np.zeros((r, fb.shape[1]), np.float32)])
    fb = torch.from_numpy(fb.reshape(-1, 4 * fb.shape[1]))
    return F.layer_norm(fb, fb.shape[1:])


def load_avhubert(hf_dir):
    """Import the ReazonSpeech modeling code shipped in hf_dir as a package and load the
    weights. (transformers' trust_remote_code refuses the files because they import
    deepspeed inside a branch we never take.)"""
    hf_dir = Path(hf_dir).resolve()
    pkg = "avh_" + "".join(c if c.isalnum() else "_" for c in hf_dir.name)
    if pkg not in sys.modules:
        import types
        mod = types.ModuleType(pkg)
        mod.__path__ = [str(hf_dir)]
        sys.modules[pkg] = mod
    modeling = importlib.import_module(f"{pkg}.modeling_avhubert")
    return modeling.AVHubertModel.from_pretrained(str(hf_dir))


class AVHubertJudge:
    def __init__(self, name, hf_dir, roi="meta", device="cuda", layer=-1):
        self.name, self.roi, self.layer, self.dev = name, roi, layer, device
        self.model = load_avhubert(hf_dir).to(device).eval()

    def _encode(self, **kw):
        out = self.model(**kw, output_hidden_states=self.layer != -1)
        h = out.last_hidden_state if self.layer == -1 else out.hidden_states[self.layer]
        return F.normalize(h[0].float(), dim=-1)

    @torch.no_grad()
    def prep_video(self, frames, lm):
        if lm is None or len(frames) < 2 * VS + 8:
            return None
        rois, rate = mouth_rois(frames, lm, self.roi)
        if rate < 0.5:
            return None
        x = (torch.from_numpy(rois).float() / 255. - MEAN_GRAY) / STD_GRAY
        return self._encode(pixel_values=x[None, :, None].to(self.dev))     # [T, D]

    @torch.no_grad()
    def score(self, ve, wav):
        a = avh_audio_feats(wav)
        T = ve.shape[0]
        a = a[:T] if len(a) >= T else torch.cat([a, torch.zeros(T - len(a), a.shape[1])])
        ae = self._encode(input_values=a[None].to(self.dev))
        s, p, d0 = lag_sweep(ve, ae)
        return s, p, np.nan, d0


def convert_fairseq(ckpt, out_dir, template_dir):
    """fairseq AV-HuBERT checkpoint (pretrained or fine-tuned) -> HF folder loadable with
    the ReazonSpeech AVHubertModel code (copied from template_dir). No fairseq needed."""
    import json
    import pickle
    from safetensors.torch import save_file

    class _Stub(dict):
        def __init__(self, *a, **k):
            super().__init__()

        def __setstate__(self, st):
            if isinstance(st, dict):
                self.update(st)

    class _U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.split(".")[0] not in ("torch", "numpy", "collections", "builtins", "_codecs",
                                         "copyreg"):
                return _Stub
            return super().find_class(mod, name)

    class _PM:
        Unpickler = _U
        load = pickle.load

    sd = torch.load(ckpt, map_location="cpu", pickle_module=_PM, weights_only=False)["model"]
    pre = "encoder.w2v_model."
    if any(k.startswith(pre) for k in sd):
        sd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    new = {}
    for k, v in sd.items():
        if k in ("mask_emb", "label_embs_concat") or k.startswith("final_proj"):
            continue
        k2 = (k.replace(".self_attn_layer_norm.", ".layer_norm.")
               .replace(".self_attn.", ".attention.")
               .replace(".fc1.", ".feed_forward.intermediate_dense.")
               .replace(".fc2.", ".feed_forward.output_dense.")
               .replace("encoder.pos_conv.0.weight_g",
                        "encoder.pos_conv_embed.conv.parametrizations.weight.original0")
               .replace("encoder.pos_conv.0.weight_v",
                        "encoder.pos_conv_embed.conv.parametrizations.weight.original1")
               .replace("encoder.pos_conv.0.bias", "encoder.pos_conv_embed.conv.bias"))
        new[k2] = v.contiguous()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in Path(template_dir).glob("*.py"):
        shutil.copy(f, out_dir / f.name)
    for f in ("preprocessor_config.json",):
        if (Path(template_dir) / f).exists():
            shutil.copy(Path(template_dir) / f, out_dir / f)
    cfg = json.load(open(Path(template_dir) / "config.json"))
    dim = new["feature_extractor_audio.proj.weight"].shape[0]
    cfg.update(encoder_embed_dim=dim,
               encoder_layers=1 + max(int(k.split(".")[2]) for k in new if k.startswith("encoder.layers.")),
               encoder_ffn_embed_dim=new["encoder.layers.0.feed_forward.intermediate_dense.weight"].shape[0],
               encoder_attention_heads=16 if dim == 1024 else 12)
    json.dump(cfg, open(out_dir / "config.json", "w"), indent=1)
    save_file(new, str(out_dir / "model.safetensors"))
    return out_dir


# ---------------------------------------------------------------- Synchformer (other ckpt)
class SynchformerJudge:
    """Same construction as 08_judges.sbatch, any checkpoint id under SY_DIR/logs/sync_models."""

    def __init__(self, name, sy_dir, exp, device="cuda"):
        import torchvision
        from omegaconf import OmegaConf
        for p in (str(sy_dir), f"{sy_dir}/model/modules/feat_extractors/visual"):
            if p not in sys.path:
                sys.path.insert(0, p)
        from utils.utils import instantiate_from_config
        cfg = OmegaConf.load(f"{sy_dir}/logs/sync_models/{exp}/cfg-{exp}.yaml")
        for k in ("afeat_extractor", "vfeat_extractor"):
            cfg.model.params[k].params.ckpt_path = None
        cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
            ".modules.feature_selector.", ".sync_model.")
        m = instantiate_from_config(cfg.model).to(device).eval()
        m.load_state_dict(torch.load(f"{sy_dir}/logs/sync_models/{exp}/{exp}.pt",
                                     map_location="cpu", weights_only=False)["model"])
        self.name, self.cfg, self.m, self.dev = name, cfg, m, device
        self.tf = torchvision.transforms.Compose(
            [instantiate_from_config(c) for c in cfg.transform_sequence_test])
        self.grid = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec),
                                int(cfg.data.num_off_cls))

    def prep_video(self, frames, lm=None):
        return torch.from_numpy(np.asarray(frames)[..., ::-1].copy()).permute(0, 3, 1, 2)

    @torch.no_grad()
    def score(self, v, wav, shift=0):
        """wav is already shifted by the caller; shift (frames) only sets the true class."""
        a = torch.from_numpy(wav.astype(np.float32) / 32768.0)
        item = dict(video=v, audio=a,
                    meta={"video": {"fps": [FPS]}, "audio": {"framerate": [16000.0]}},
                    path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
        b = torch.utils.data.default_collate([self.tf(item)])
        with torch.autocast("cuda", enabled=bool(self.cfg.training.use_half_precision)
                            and self.dev == "cuda"):
            _, logits = self.m(b["video"].to(self.dev), b["audio"].to(self.dev))
        p = torch.softmax(logits[0].float(), -1).cpu().numpy()
        truth = int(np.clip(np.argmin(np.abs(self.grid + shift / FPS)), 0, len(self.grid) - 1))
        pred = float(self.grid[int(logits[0].argmax())]) * FPS
        return float(p[truth]), pred, float(p[truth]), np.nan
