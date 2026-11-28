"""Faster versions of the judge code in hpc_next (same maths, same outputs within float noise).

Import after JUDGE_LIB has been exec'd (it defines synch, tf, cfg, DEV, GRID, FPS), or import only
the SyncNet part, which needs nothing from JUDGE_LIB.

1. syncnet_score(video, wav): drop-in replacement for hpc_next/syncnet_kaggle_bridge.syncnet_score.
   SyncNet v2's lip tower has a temporal kernel of 5 in its first conv and 1 in every later layer, so
   running it once over the whole clip [1,3,T,224,224] gives exactly the per-window outputs that the
   official code gets by cutting overlapping 5-frame windows. FLOPs are the same (measured on CPU:
   3.5 s vs 3.6 s per 317-frame clip); what goes away is the 5x copy of the frames, the float64 copy
   of the whole video, and the batch-of-20 launches (chunks of 64 windows, audio in 512s), which
   matter on a GPU slice. fp32 throughout: LSE-C matches the official code to 2e-6 on the
   syncnet_python example clip (speedup/bench_syncnet.py).

2. SynchVisCache: Synchformer's visual tower (Motionformer) is the expensive half and does not
   depend on the audio. Scoring one clip at 7 audio shifts, or a clip and its swap donor, ran it
   7 or 2 times. The cache runs it once per (video) and reuses the features for every audio.
   Same transform, same autocast; see speedup/bench_synch.py for the equivalence check.
"""
import math
import os
import sys

import cv2
import numpy as np
import torch

SYNCNET_DIR = os.environ.get("SYNCNET_PY_DIR", "/kaggle/tmp/software/syncnet_python")
_NET = None
_LIP_CACHE = {}
_LIP_CACHE_MAX = int(os.environ.get("FAST_LIP_CACHE", "32"))


def _net():
    global _NET
    if _NET is None:
        if SYNCNET_DIR not in sys.path:
            sys.path.insert(0, SYNCNET_DIR)
        from SyncNetModel import S
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = S(num_layers_in_fc_layers=1024)
        sd = torch.load(f"{SYNCNET_DIR}/data/syncnet_v2.model", map_location="cpu")
        net.load_state_dict(sd if not hasattr(sd, "state_dict") else sd.state_dict())
        _NET = net.to(dev).eval()
    return _NET


def read_frames_224(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[0] != 224 or fr.shape[1] != 224:
            fr = cv2.resize(fr, (224, 224))
        out.append(fr)
    cap.release()
    return out


@torch.no_grad()
def lip_feats_sliding(net, frames, chunk=int(os.environ.get("FAST_LIP_CHUNK", "64"))):
    """frames: list/array of T BGR uint8 [224,224,3] -> [T-4, 1024] float32 on CPU.
    One conv pass per chunk of windows; chunks overlap by 4 frames so every window is complete."""
    dev = next(net.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(np.stack(frames)))      # T,H,W,3 uint8
    T = x.shape[0]
    nwin = T - 5            # the official loop uses range(0, n_imgs - 5): T-5 windows, not T-4
    out = []
    for s in range(0, nwin, chunk):
        e = min(nwin, s + chunk)
        v = x[s:e + 4].to(dev, non_blocking=True).float().permute(3, 0, 1, 2)[None]   # 1,3,t,H,W
        mid = net.netcnnlip(v)                                          # 1,512,t-4,1,1
        mid = mid[0, :, :, 0, 0].transpose(0, 1)                        # t-4, 512
        out.append(net.netfclip(mid).float().cpu())
    return torch.cat(out, 0)


def _mfcc(audio):
    import python_speech_features
    m = zip(*python_speech_features.mfcc(audio, 16000))
    return np.stack([np.array(i) for i in m])


def _read_wav(wav):
    from scipy.io import wavfile
    sr, audio = wavfile.read(str(wav))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, 16000)
        audio = resample_poly(audio.astype(np.float32), 16000 // g, sr // g)
    if audio.dtype != np.int16:
        audio = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    return audio


@torch.no_grad()
def aud_feats(net, mfcc, nwin, batch=512):
    dev = next(net.parameters()).device
    cct = torch.from_numpy(mfcc.astype(np.float32)).to(dev)[None, None]          # 1,1,13,F
    out = []
    for i in range(0, nwin, batch):
        idx = range(i, min(nwin, i + batch))
        b = torch.cat([cct[:, :, :, j * 4:j * 4 + 20] for j in idx], 0)
        out.append(net.forward_aud(b).float().cpu())
    return torch.cat(out, 0)


def calc_pdist(feat1, feat2, vshift=15):
    """Vectorised SyncNetInstance.calc_pdist: returns [N, 2*vshift+1] distances."""
    win = 2 * vshift + 1
    f2 = torch.nn.functional.pad(feat2, (0, 0, vshift, vshift))
    idx = torch.arange(feat1.shape[0])[:, None] + torch.arange(win)[None]
    return torch.nn.functional.pairwise_distance(
        feat1[:, None, :].expand(-1, win, -1).reshape(-1, feat1.shape[1]),
        f2[idx].reshape(-1, feat1.shape[1])).view(feat1.shape[0], win)


def syncnet_score(video, wav, frames=None):
    """-> (LSE-C, min dist, offset frames), as syncnet_kaggle_bridge.syncnet_score."""
    net = _net()
    vkey = str(video)
    audio = _read_wav(wav)
    if vkey in _LIP_CACHE:
        n_imgs, im_feat_all = _LIP_CACHE[vkey]
    else:
        fr = frames if frames is not None else read_frames_224(vkey)
        n_imgs = len(fr)
        im_feat_all = lip_feats_sliding(net, fr)
        if len(_LIP_CACHE) >= _LIP_CACHE_MAX:
            _LIP_CACHE.clear()
        _LIP_CACHE[vkey] = (n_imgs, im_feat_all)
    min_length = min(n_imgs, math.floor(len(audio) / 640))
    lastframe = min_length - 5
    if lastframe <= 0:
        raise ValueError(f"clip too short for syncnet_v2: n_imgs={n_imgs}, n_aud={len(audio)}")
    im_feat = im_feat_all[:lastframe]
    cc_feat = aud_feats(net, _mfcc(audio), lastframe)
    d = calc_pdist(im_feat, cc_feat, 15)              # [N, 31]
    mdist = d.mean(0)
    minval, minidx = torch.min(mdist, 0)
    conf = torch.median(mdist) - minval
    return float(conf), float(d.min()), float(15 - minidx)


# ---------------------------------------------------------------- Synchformer visual-feature cache
class SynchVisCache:
    """Wraps the JUDGE_LIB Synchformer so the visual features of one prepared video are computed once.

    usage (after exec(JUDGE_LIB)):
        sc = SynchVisCache(synch, tf, cfg, DEV)
        p = sc.probs(prep)                  # prep = synch_prep(frames, wav); shift 0
        p_true, pred = sc.score(prep, shift)   # same as synch_score(prep, shift)
    The cache holds the last video only (scoring loops go clip by clip) and is keyed on the
    transformed video tensor's contents, so it is safe whatever prep is passed in.
    """

    def __init__(self, synch, tf, cfg, dev, grid, fps):
        self.m, self.tf, self.cfg, self.dev, self.grid, self.fps = synch, tf, cfg, dev, grid, fps
        self.half = bool(cfg.training.use_half_precision)
        self._key, self._vfeat = None, None
        self.hits = self.misses = 0

    @staticmethod
    def with_audio(prep, wav_path):
        """Same video tensor, new audio (looped to 5 s exactly as synch_prep does)."""
        from scipy.io import wavfile
        v, _, info = prep
        sr, arr = wavfile.read(str(wav_path))
        arr = arr.astype(np.float32) / (32768.0 if arr.dtype == np.int16 else 1.0)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        return v, torch.from_numpy(arr), info

    def _batch(self, v, a, info):
        item = dict(video=v, audio=a,
                    meta={"video": {"fps": [info["video_fps"]]}, "audio": {"framerate": [info["audio_fps"]]}},
                    path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
        return torch.utils.data.default_collate([self.tf(item)])

    @torch.no_grad()
    def logits(self, prep):
        """Synchformer.forward with the visual branch cached. The cache hit test compares the transformed
        video tensor itself (torch.equal), so a different crop or trim can never reuse stale features."""
        v, a, info = prep
        b = self._batch(v, a, info)
        vis_in = b["video"]
        with torch.autocast("cuda", enabled=self.half):
            if self._key is None or self._key.shape != vis_in.shape or not torch.equal(self._key, vis_in):
                self._vfeat = self.m.vproj(self.m.extract_vfeats(vis_in.to(self.dev), False))
                self._key = vis_in
                self.misses += 1
            else:
                self.hits += 1
            aud = self.m.aproj(self.m.extract_afeats(b["audio"].to(self.dev), False))
            vis = self._vfeat
            B, S, tv, D = vis.shape
            _, Sa, ta, _ = aud.shape
            logits = self.m.transformer(vis.view(B, S * tv, D), aud.view(B, Sa * ta, D))
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits

    def probs(self, prep):
        return torch.softmax(self.logits(prep)[0].float(), -1).cpu().numpy()

    def score(self, prep, shift):
        v, a, info = prep
        n = int(round(shift / self.fps * info["audio_fps"]))
        if n > 0:
            a = torch.cat([torch.zeros(min(n, a.shape[0]), dtype=a.dtype), a])[:len(a)]
        elif n < 0:
            a = torch.cat([a[-n:], torch.zeros(min(-n, a.shape[0]), dtype=a.dtype)])[:len(a)]
        lg = self.logits((v, a, info))
        p = torch.softmax(lg[0].float(), -1).cpu().numpy()
        truth = int(np.clip(np.argmin(np.abs(self.grid + shift / self.fps)), 0, len(self.grid) - 1))
        return float(p[truth]), float(self.grid[int(lg[0].argmax())]) * self.fps
