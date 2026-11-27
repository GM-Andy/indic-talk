"""Course mini-cycle, diagnosis: do normalisation layers decide how much a judge's confidence
depends on language? Inference only. Prereg: research/course/PREREG_COURSE.md.

For each clip of the 577-clip TalkVid study set (r100 crops) the three judges score the true
pair and one swapped pair (audio of the next clip of the same language, other speaker) under
interventions on their internals:

SyncNet v2 (BatchNorm with fixed running statistics)
  stock            the judge as published
  bn_clip_all      every BatchNorm uses the statistics of the clip itself (all its windows)
  bn_clip_conv     same, conv BatchNorms only (fc BatchNorm1d keeps running statistics)
  bn_clip_lip / bn_clip_aud   one tower only
  bn_clip_l1..l6   one lip conv BatchNorm at a time
  bn_en, bn_ja     running statistics re-estimated on English (Japanese) calibration speakers (AdaBN)
  patch_l1..l7     activation patching: at lip layer k the clip's dynamic part (deviation from
                   its mean over windows) is rescaled to the English median energy at that layer
StableSyncNet (GroupNorm, statistics of each input)
  stock, rgb       stock is BGR as in our pipeline; rgb feeds RGB (what LatentSync trains on)
  gn_fix_v, gn_fix_a, gn_fix_va   GroupNorm uses fixed English statistics (per group) instead of
                   each input's own, i.e. turned into an eval-mode BatchNorm-like layer
  attn_skip_v1, attn_skip_v2, attn_skip_a1, attn_skip_a2   one self-attention block bypassed
Synchformer LRS3 (LayerNorm per token; 3-block transformer on frozen MotionFormer/AST tokens)
  stock (re-implemented forward; fidelity vs the stock logits written out)
  ln_fix_v, ln_fix_a, ln_fix_va   input LayerNorm uses fixed English token statistics
  skip_b0..b2      one transformer block bypassed
  head_b{l}_h{h}   one attention head zeroed (24 heads)
  lens_b0..b3      logit lens: OFF token read after the input and after each block
Output: OUT/syncnet.csv, OUT/stable.csv, OUT/synch.csv, one row per uid x condition with the
true and swap score, predicted offset, plus OUT/meta.json (timings, fidelity).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import wavfile

ap = argparse.ArgumentParser()
ap.add_argument("--versions", required=True, help="DIR/<uid>/r100.mp4 + r100.wav (224 crops)")
ap.add_argument("--sample", required=True, help="judge_sample.csv (uid, group, speaker_id)")
ap.add_argument("--sw", required=True)
ap.add_argument("--w", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--judges", default="syncnet,stable,synch")
ap.add_argument("--limit", type=int, default=0, help="clips per language (smoke)")
ap.add_argument("--max_frames", type=int, default=150)
A = ap.parse_args()
SW, W, VD, OUT = Path(A.sw), Path(A.w), Path(A.versions), Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FPS, SR, VS = 25, 16000, 15
T0 = time.time()
META = {"device": DEV}
torch.backends.cudnn.benchmark = True


def log(*x):
    print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)


# ------------------------------------------------------------------ data
S = pd.read_csv(A.sample, dtype={"uid": str})
S = S.rename(columns={"group": "lang", "speaker_id": "speaker"})
S["speaker"] = S.speaker.astype(str).str.replace(r"\.0$", "", regex=True)
S = S[[(VD / u / "r100.mp4").exists() and (VD / u / "r100.wav").exists() for u in S.uid]].reset_index(drop=True)
if A.limit:
    S = S.groupby("lang").head(A.limit).reset_index(drop=True)
# calibration speakers: half of each language's speakers (seed 0); conditions that estimate
# statistics (bn_en, bn_ja, gn_fix, ln_fix, patch refs) use them, and the analysis reports
# every condition on the other half
rng = np.random.default_rng(0)
calib = set()
for lang, g in S.groupby("lang"):
    sp = np.sort(g.speaker.unique())
    calib |= {(lang, s) for s in rng.choice(sp, len(sp) // 2, replace=False)}
S["calib"] = [int((l, s) in calib) for l, s in zip(S.lang, S.speaker)]
if not ((S.lang == "en") & (S.calib == 1)).any():  # tiny smoke: one English speaker
    S.loc[S.lang == "en", "calib"] = 1
partner = {}
for lang, g in S.groupby("lang"):
    rows = g.to_dict("records")
    for i, r in enumerate(rows):
        for j in range(1, len(rows)):
            q = rows[(i + j) % len(rows)]
            if q["speaker"] != r["speaker"]:
                partner[r["uid"]] = q["uid"]
                break
S["partner"] = S.uid.map(partner)
S.to_csv(OUT / "sample_used.csv", index=False)
log(f"device {DEV}; clips {len(S)}; per lang {S.lang.value_counts().to_dict()}")

_cache = {}


def load(uid):
    if uid in _cache:
        return _cache[uid]
    cap, fr = cv2.VideoCapture(str(VD / uid / "r100.mp4")), []
    while len(fr) < A.max_frames:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    cap.release()
    _, au = wavfile.read(str(VD / uid / "r100.wav"))
    if au.ndim > 1:
        au = au[:, 0]
    au = au[:int(len(fr) / FPS * SR)].astype(np.int16)
    if len(_cache) > 1500:
        _cache.clear()
    _cache[uid] = (fr, au)
    return fr, au


def lse_euclid(v, a):
    T = min(len(v), len(a)); v, a = v[:T].double(), a[:T].double()
    ap_ = F.pad(a, (0, 0, VS, VS))
    idx = torch.arange(T)[:, None] + torch.arange(2 * VS + 1)[None]
    d = torch.sqrt(((v[:, None, :] - ap_[idx] + 1e-6) ** 2).sum(2))
    c = d.mean(0); k = int(torch.argmin(c))
    return float(torch.median(c) - c[k]), float(VS - k)


def write(rows, name):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / name, index=False)
    return df


JUDGES = A.judges.split(",")

# ------------------------------------------------------------------ SyncNet v2
if "syncnet" in JUDGES:
    sys.path.insert(0, str(SW / "syncnet_python"))
    from SyncNetModel import S as SyncS  # noqa: E402
    import python_speech_features  # noqa: E402

    net = SyncS(num_layers_in_fc_layers=1024)
    sd = torch.load(W / "syncnet_v2.model", map_location="cpu")
    net.load_state_dict(sd if isinstance(sd, dict) else sd.state_dict())
    net = net.to(DEV).eval()

    class BNX(nn.Module):
        """BatchNorm wrapper: mode run (running stats) | clip (stats of this input) | fixed."""

        def __init__(self, bn):
            super().__init__()
            self.bn, self.mode, self.fixed, self.rec = bn, "run", None, None

        def forward(self, x):
            b = self.bn
            dims = [0] + list(range(2, x.dim()))
            if self.rec is not None:
                xf = x.float()
                self.rec.append((xf.mean(dims), (xf * xf).mean(dims)))
            if self.mode == "clip":
                return F.batch_norm(x, None, None, b.weight, b.bias, True, 0.0, b.eps)
            if self.mode == "fixed":
                m, v = self.fixed
                return F.batch_norm(x, m, v, b.weight, b.bias, False, 0.0, b.eps)
            return b(x)

    BN = {}
    for tower in ("netcnnlip", "netcnnaud", "netfclip", "netfcaud"):
        seq = getattr(net, tower)
        k = 0
        for i, m in enumerate(seq):
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                k += 1
                seq[i] = BNX(m).to(DEV)
                BN[f"{tower}.{k}"] = seq[i]
    LIP_CONV = [f"netcnnlip.{k}" for k in range(1, 7)]
    AUD_CONV = [f"netcnnaud.{k}" for k in range(1, 7)]
    # lip layer outputs for patching: ReLU after each conv BN (6) and fc1 ReLU (7)
    relus = [m for m in net.netcnnlip if isinstance(m, nn.ReLU)] + [m for m in net.netfclip if isinstance(m, nn.ReLU)]
    for m in relus:
        m.inplace = False
    PATCH = {"layer": None, "ref": None, "energy": None}

    def mk_hook(k):
        def hook(mod, inp, out):
            o = out.float()
            mu = o.mean(0, keepdim=True)
            dyn = o - mu
            e = dyn.flatten(1).pow(2).sum(1).mean().sqrt()
            if PATCH["energy"] is not None:
                PATCH["energy"][k] = float(e)
            if PATCH["layer"] == k:
                return (mu + dyn * (PATCH["ref"] / (e + 1e-9))).to(out.dtype)
            return None
        return hook

    for k, m in enumerate(relus, 1):
        m.register_forward_hook(mk_hook(k))

    def set_bn(mode_map):
        for n, b in BN.items():
            b.mode, b.fixed = "run", None
        for n, (mode, fixed) in mode_map.items():
            BN[n].mode, BN[n].fixed = mode, fixed

    def sn_inputs(fr, au):
        im = torch.from_numpy(np.stack(fr, 3)[None].transpose(0, 3, 4, 1, 2).astype(np.float32))
        mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au, SR))])
        cct = torch.from_numpy(mf[None, None].astype(np.float32))
        n = min(len(fr), math.floor(len(au) / 640))
        last = n - 5
        lw = torch.cat([im[:, :, v:v + 5] for v in range(last)], 0)
        return lw, cct, last

    def aud_windows(au, last):
        mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au, SR))])
        cct = torch.from_numpy(mf[None, None].astype(np.float32))
        nl = min(last, (cct.shape[-1] - 20) // 4 + 1)
        return torch.cat([cct[:, :, :, v * 4:v * 4 + 20] for v in range(nl)], 0)

    @torch.no_grad()
    def sn_embed(lw, aw_t, aw_s):
        v = net.forward_lip(lw.to(DEV)).float().cpu()
        a = net.forward_aud(aw_t.to(DEV)).float().cpu()
        s = net.forward_aud(aw_s.to(DEV)).float().cpu() if aw_s is not None else None
        return v, a, s

    def clip_inputs(r):
        fr, au = load(r.uid)
        lw, _, last = sn_inputs(fr, au)
        aw_t = aud_windows(au, last)
        aw_s = None
        if isinstance(r.partner, str):
            _, aus = load(r.partner)
            aus = np.pad(aus, (0, max(0, len(au) - len(aus))))[:len(au)]
            aw_s = aud_windows(aus, last)
        return lw, aw_t, aw_s

    def score_row(r, cond, v, a, s):
        ct, ot = lse_euclid(v, a)
        cs, os_ = lse_euclid(v, s) if s is not None else (np.nan, np.nan)
        return dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, judge="syncnet_v2", cond=cond,
                    score=ct, off=ot, score_swap=cs, off_swap=os_)

    # pass A: stock scores, per-layer dynamic energy, BN statistics of calibration speakers
    log("syncnet pass A")
    rows, energy, stats = [], {}, {"en": {n: [] for n in BN}, "ja": {n: [] for n in BN}}
    for r in S.itertuples():
        try:
            lw, aw_t, aw_s = clip_inputs(r)
            set_bn({})
            PATCH["energy"] = {}
            rec = r.calib == 1 and r.lang in ("en", "ja")
            if rec:
                for n in BN:
                    BN[n].rec = []
                set_bn({n: ("clip", None) for n in BN})  # record this clip's own statistics
                with torch.no_grad():
                    net.forward_lip(lw.to(DEV)); net.forward_aud(aw_t.to(DEV))
                for n in BN:
                    stats[r.lang][n] += BN[n].rec
                    BN[n].rec = None
                set_bn({})
            PATCH["energy"] = {}
            v, a, s = sn_embed(lw, aw_t, aw_s)
            energy[r.uid] = dict(PATCH["energy"])
            PATCH["energy"] = None
            rows.append(score_row(r, "stock", v, a, s))
        except Exception as e:  # noqa: BLE001
            log("syncnet A fail", r.uid, type(e).__name__, str(e)[:120])
            PATCH["energy"] = None
    pooled = {}
    for lang in ("en", "ja"):
        pooled[lang] = {}
        for n, lst in stats[lang].items():
            m = torch.stack([x[0] for x in lst]).mean(0); m2 = torch.stack([x[1] for x in lst]).mean(0)
            pooled[lang][n] = (m.to(DEV), (m2 - m * m).clamp_min(0).to(DEV))
    en_cal = S[(S.lang == "en") & (S.calib == 1)].uid
    ref_e = {k: float(np.median([energy[u][k] for u in en_cal if u in energy])) for k in range(1, 8)}
    META["syncnet_ref_energy"] = ref_e
    E = pd.DataFrame([dict(uid=u, **{f"e{k}": x for k, x in d.items()}) for u, d in energy.items()])
    E.to_csv(OUT / "syncnet_energy.csv", index=False)

    conds = {
        "bn_clip_all": ({n: ("clip", None) for n in BN}, None),
        "bn_clip_conv": ({n: ("clip", None) for n in LIP_CONV + AUD_CONV}, None),
        "bn_clip_lip": ({n: ("clip", None) for n in BN if "lip" in n}, None),
        "bn_clip_aud": ({n: ("clip", None) for n in BN if "aud" in n}, None),
        **{f"bn_clip_l{k}": ({f"netcnnlip.{k}": ("clip", None)}, None) for k in range(1, 7)},
        "bn_en": ({n: ("fixed", pooled["en"][n]) for n in BN}, None),
        "bn_ja": ({n: ("fixed", pooled["ja"][n]) for n in BN}, None),
        **{f"patch_l{k}": ({}, k) for k in range(1, 8)},
    }
    log("syncnet pass B,", len(conds), "conditions")
    for i, r in enumerate(S.itertuples()):
        try:
            lw, aw_t, aw_s = clip_inputs(r)
            for cond, (mm, layer) in conds.items():
                set_bn(mm)
                PATCH["layer"] = layer
                PATCH["ref"] = ref_e.get(layer) if layer else None
                v, a, s = sn_embed(lw, aw_t, aw_s)
                rows.append(score_row(r, cond, v, a, s))
            PATCH["layer"] = None
            set_bn({})
        except Exception as e:  # noqa: BLE001
            log("syncnet B fail", r.uid, type(e).__name__, str(e)[:120])
            PATCH["layer"] = None
        if i % 50 == 0:
            log(f"syncnet B {i}/{len(S)}")
            write(rows, "syncnet.csv")
    write(rows, "syncnet.csv")
    META["t_syncnet"] = time.time() - T0
    del net
    if DEV == "cuda":
        torch.cuda.empty_cache()

# ------------------------------------------------------------------ StableSyncNet
LS, SYD = SW / "LatentSync", SW / "Synchformer"
sys.path[:0] = [str(SYD), str(LS)]
from omegaconf import OmegaConf  # noqa: E402
from einops import rearrange  # noqa: E402

if "stable" in JUDGES:
    _cwd = os.getcwd(); os.chdir(LS)
    from latentsync.models.stable_syncnet import StableSyncNet, AttentionBlock2D  # noqa: E402
    from latentsync.utils.audio import melspectrogram  # noqa: E402
    os.chdir(_cwd)
    scfg = OmegaConf.load(LS / "configs/syncnet/syncnet_16_pixel_attn.yaml")
    ssn = StableSyncNet(OmegaConf.to_container(scfg.model))
    sd = torch.load(W / "stable_syncnet.pt", map_location="cpu", weights_only=True)
    ssn.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    HALF = DEV == "cuda"
    DT = torch.float16 if HALF else torch.float32
    ssn = ssn.to(DEV, DT).eval()
    NF, MEL = int(scfg.data.num_frames), 80
    MELW, RES = math.ceil(NF / 5 * 16), int(scfg.data.resolution)

    class GNX(nn.Module):
        def __init__(self, gn):
            super().__init__()
            self.gn, self.mode, self.rec, self.fixed = gn, "stock", None, None

        def forward(self, x):
            g = self.gn
            if self.rec is None and self.mode == "stock":
                return g(x)
            B, C = x.shape[:2]
            xg = x.float().reshape(B, g.num_groups, -1)
            if self.rec is not None:
                self.rec.append((xg.mean(2).sum(0), (xg * xg).mean(2).sum(0), B))
            if self.mode == "fixed":
                m, v = self.fixed
                y = (xg - m[None, :, None]) / torch.sqrt(v[None, :, None] + g.eps)
                y = y.reshape(x.shape) * g.weight.float().view(1, C, *([1] * (x.dim() - 2))) + \
                    g.bias.float().view(1, C, *([1] * (x.dim() - 2)))
                return y.to(x.dtype)
            return g(x)

    GN = {"v": [], "a": []}
    for key, enc in (("v", ssn.visual_encoder), ("a", ssn.audio_encoder)):
        for name, mod in list(enc.named_modules()):
            for cn, ch in list(mod.named_children()):
                if isinstance(ch, nn.GroupNorm):
                    w = GNX(ch); setattr(mod, cn, w); GN[key].append(w)
    ATT = {"v": [m for m in ssn.visual_encoder.down_blocks if isinstance(m, AttentionBlock2D)],
           "a": [m for m in ssn.audio_encoder.down_blocks if isinstance(m, AttentionBlock2D)]}
    META["stable_gn_layers"] = {k: len(v) for k, v in GN.items()}
    META["stable_attn_blocks"] = {k: len(v) for k, v in ATT.items()}
    _skip = set()
    for key, lst in ATT.items():
        for j, m in enumerate(lst, 1):
            tag = f"{key}{j}"
            m.register_forward_hook(lambda mod, inp, out, tag=tag: inp[0] if tag in _skip else None)

    emb = lambda enc, x: F.normalize(enc(x).reshape(x.shape[0], -1).float(), dim=1)

    @torch.no_grad()
    def st_video(crops, rgb=False):
        fr = [c[..., ::-1] if rgb else c for c in crops]
        pix = torch.from_numpy(np.stack([cv2.resize(np.ascontiguousarray(c), (RES, RES)) for c in fr])).permute(0, 3, 1, 2).float() / 127.5 - 1
        pix = pix[:, :, pix.shape[2] // 2:, :]
        i0, i1 = VS, pix.shape[0] - NF - VS
        if i1 - i0 < 8:
            return None
        ve = torch.cat([emb(ssn.visual_encoder, torch.stack(
            [rearrange(pix[i:i + NF], "f c h w -> (f c) h w") for i in range(c, min(c + 16, i1))]).to(DEV, DT))
            for c in range(i0, i1, 16)])
        return ve, i0, i1

    @torch.no_grad()
    def st_score(prep, au):
        ve, i0, i1 = prep
        mel = melspectrogram(au.astype(np.float32) / 32768)
        Tm = mel.shape[1]
        if Tm < MELW:
            mel = np.pad(mel, ((0, 0), (0, MELW - Tm))); Tm = MELW
        st = lambda j: max(0, min(int(MEL * j / FPS), Tm - MELW))
        uniq = sorted({st(j) for j in range(i0 - VS, i1 + VS)}); pos = {s: k for k, s in enumerate(uniq)}
        x = torch.from_numpy(np.stack([mel[:, s:s + MELW] for s in uniq])).unsqueeze(1).to(DEV, DT)
        ae_u = torch.cat([emb(ssn.audio_encoder, x[k:k + 256]) for k in range(0, len(x), 256)])
        ds = []
        for d in range(-VS, VS + 1):
            ae = ae_u[[pos[st(i + d)] for i in range(i0, i1)]]
            ds.append((1 - (ve * ae).sum(1)).mean().item())
        ds = np.array(ds); k = int(ds.argmin())
        return float(np.median(ds) - ds.min()), float(VS - k)

    def st_set(fix=(), skip=(), rec=False):
        for key in ("v", "a"):
            for g in GN[key]:
                g.mode = "fixed" if key in fix else "stock"
                g.fixed = GSTAT[key][id(g)] if key in fix else None
                g.rec = [] if rec else None
        _skip.clear(); _skip.update(skip)

    GSTAT = {"v": {}, "a": {}}
    log("stable: GroupNorm statistics from English calibration speakers")
    acc = {}
    st_set(rec=True)
    for r in S[(S.lang == "en") & (S.calib == 1)].itertuples():
        try:
            fr, au = load(r.uid)
            p = st_video(fr)
            if p is not None:
                st_score(p, au)
        except Exception as e:  # noqa: BLE001
            log("stable calib fail", r.uid, str(e)[:100])
    for key in ("v", "a"):
        for g in GN[key]:
            m = sum(x[0] for x in g.rec); m2 = sum(x[1] for x in g.rec); n = sum(x[2] for x in g.rec)
            m, m2 = m / n, m2 / n
            GSTAT[key][id(g)] = (m, (m2 - m * m).clamp_min(0))
    st_set()
    sconds = {"stock": {}, "rgb": {"rgb": True}, "gn_fix_v": {"fix": ("v",)}, "gn_fix_a": {"fix": ("a",)},
              "gn_fix_va": {"fix": ("v", "a")}, "attn_skip_v1": {"skip": ("v1",)}, "attn_skip_v2": {"skip": ("v2",)},
              "attn_skip_a1": {"skip": ("a1",)}, "attn_skip_a2": {"skip": ("a2",)}, "attn_skip_v12": {"skip": ("v1", "v2")}}
    rows = []
    log("stable conditions", len(sconds))
    for i, r in enumerate(S.itertuples()):
        try:
            fr, au = load(r.uid)
            aus = None
            if isinstance(r.partner, str):
                aus = load(r.partner)[1]; aus = np.pad(aus, (0, max(0, len(au) - len(aus))))[:len(au)]
            for cond, kw in sconds.items():
                st_set(fix=kw.get("fix", ()), skip=kw.get("skip", ()))
                p = st_video(fr, rgb=kw.get("rgb", False))
                if p is None:
                    continue
                ct, ot = st_score(p, au)
                cs, os_ = st_score(p, aus) if aus is not None else (np.nan, np.nan)
                rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, judge="stable_syncnet",
                                 cond=cond, score=ct, off=ot, score_swap=cs, off_swap=os_))
        except Exception as e:  # noqa: BLE001
            log("stable fail", r.uid, type(e).__name__, str(e)[:120])
        st_set()
        if i % 50 == 0:
            log(f"stable {i}/{len(S)}")
            write(rows, "stable.csv")
    write(rows, "stable.csv")
    META["t_stable"] = time.time() - T0
    del ssn
    if DEV == "cuda":
        torch.cuda.empty_cache()

# ------------------------------------------------------------------ Synchformer
if "synch" in JUDGES:
    import torchvision  # noqa: E402
    sys.path.insert(0, str(SYD / "model/modules/feat_extractors/visual"))
    from utils.utils import instantiate_from_config  # noqa: E402
    cfg = OmegaConf.load(W / "sy_cfg.yaml")
    for k in ("afeat_extractor", "vfeat_extractor"):
        cfg.model.params[k].params.ckpt_path = None
    cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
        ".modules.feature_selector.", ".sync_model.")
    _cwd = os.getcwd(); os.chdir(SYD)
    synch = instantiate_from_config(cfg.model)
    synch.load_state_dict(torch.load(W / "sy.pt", map_location="cpu", weights_only=False)["model"])
    synch = synch.to(DEV).eval()
    tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])
    os.chdir(_cwd)
    GRID = np.linspace(-float(cfg.data.max_off_sec), float(cfg.data.max_off_sec), int(cfg.data.num_off_cls))
    I0, IZP = int(np.argmin(np.abs(GRID))), int(np.argmin(np.abs(GRID - 0.2)))
    HALF = DEV == "cuda" and bool(cfg.training.use_half_precision)

    @torch.no_grad()
    def sy_tokens(frames_bgr, au):
        v = torch.from_numpy(np.asarray(frames_bgr)[..., ::-1].copy()).permute(0, 3, 1, 2)
        a = torch.from_numpy(au.astype(np.float32) / 32768.0)
        item = dict(video=v, audio=a, meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                    path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
        b = torch.utils.data.default_collate([tf(item)])
        vid, aud = b["video"].to(DEV), b["audio"].to(DEV)
        if not HALF:
            vid, aud = vid.float(), aud.float()
        with torch.autocast("cuda", enabled=HALF):
            _, logits = synch(vid, aud)
            V = synch.vproj(synch.extract_vfeats(vid, False))
            Aa = synch.aproj(synch.extract_afeats(aud, False))
        Bv, Sg, tv, D = V.shape
        return V.float().reshape(Sg * tv, D), Aa.float().reshape(-1, D), logits[0].float().cpu()

    tr = synch.transformer.float().eval()
    NH = tr.blocks[0].attn.n_head

    def ln_apply(ln, x, fixed):
        if fixed is None:
            return ln(x)
        m, v = fixed
        return (x - m) / torch.sqrt(v + ln.eps) * ln.weight + ln.bias

    @torch.no_grad()
    def tf_fwd(V, Aa, ln_v=None, ln_a=None, skip=None, head=None):
        v, a = ln_apply(tr.vis_in_lnorm, V[None], ln_v), ln_apply(tr.aud_in_lnorm, Aa[None], ln_a)
        x = torch.cat((tr.OFF_tok, v, tr.MOD_tok, a), 1)
        if hasattr(tr, "pos_emb_cfg"):
            x = tr.pos_emb_cfg(x)
        lens = [tr.off_head(tr.ln_f(x[:, 0]))[0]]
        for li, blk in enumerate(tr.blocks):
            if skip == li:
                lens.append(lens[-1]); continue
            h = blk.ln1(x); sa = blk.attn; Bn, T, C = h.shape; nh = sa.n_head
            k = sa.key(h).view(Bn, T, nh, C // nh).transpose(1, 2)
            q = sa.query(h).view(Bn, T, nh, C // nh).transpose(1, 2)
            val = sa.value(h).view(Bn, T, nh, C // nh).transpose(1, 2)
            att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1)), -1)
            y = att @ val
            if head is not None and head[0] == li:
                y[:, head[1]] = 0
            y = y.transpose(1, 2).reshape(Bn, T, C)
            x = x + sa.proj(y)
            x = x + blk.mlp(blk.ln2(x))
            lens.append(tr.off_head(tr.ln_f(x[:, 0]))[0])
        return lens

    def mets(lg):
        l = lg.double().cpu().numpy()
        lse = lambda i: float(np.log(np.exp(np.delete(l, i) - l.max()).sum()) + l.max())
        p = np.exp(l - l.max()); p /= p.sum()
        return dict(mzp=float(l[IZP] - lse(IZP)), m0=float(l[I0] - lse(I0)), p0=float(p[I0]),
                    pzp=float(p[IZP]), pred_s=float(GRID[int(l.argmax())]))

    log("synch tokens")
    TOK, fid = {}, []
    for i, r in enumerate(S.itertuples()):
        try:
            fr, au = load(r.uid)
            V, Aa, lg = sy_tokens(fr, au)
            TOK[r.uid] = (V, Aa)
            fid.append(float((tf_fwd(V, Aa)[-1].cpu() - lg).abs().max()))
        except Exception as e:  # noqa: BLE001
            log("synch tok fail", r.uid, type(e).__name__, str(e)[:120])
        if i % 100 == 0:
            log(f"synch tokens {i}/{len(S)}")
    META["synch_fidelity_max"] = float(np.max(fid)) if fid else None
    META["synch_fidelity_median"] = float(np.median(fid)) if fid else None
    en_cal = [u for u in S[(S.lang == "en") & (S.calib == 1)].uid if u in TOK]

    def tokstat(X):  # LayerNorm statistics per token, pooled: mean of token means and variances
        return (torch.stack([X[u][0].mean(1).mean() for u in en_cal]).mean(),
                torch.stack([X[u][0].var(1, unbiased=False).mean() for u in en_cal]).mean())

    lnv = tokstat({u: (TOK[u][0],) for u in en_cal})
    lna = tokstat({u: (TOK[u][1],) for u in en_cal})
    yconds = {"stock": {}, "ln_fix_v": {"ln_v": lnv}, "ln_fix_a": {"ln_a": lna}, "ln_fix_va": {"ln_v": lnv, "ln_a": lna},
              **{f"skip_b{l}": {"skip": l} for l in range(len(tr.blocks))},
              **{f"head_b{l}_h{h}": {"head": (l, h)} for l in range(len(tr.blocks)) for h in range(NH)}}
    rows = []
    log("synch conditions", len(yconds))
    for i, r in enumerate(S.itertuples()):
        if r.uid not in TOK:
            continue
        V, Aa = TOK[r.uid]
        As = TOK[r.partner][1] if isinstance(r.partner, str) and r.partner in TOK else None
        for cond, kw in yconds.items():
            lt = tf_fwd(V, Aa, **kw)
            mt = mets(lt[-1])
            ms = mets(tf_fwd(V, As, **kw)[-1]) if As is not None else {}
            row = dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, judge="synchformer", cond=cond,
                       score=mt["mzp"], off=mt["pred_s"] * FPS, score_swap=ms.get("mzp", np.nan),
                       off_swap=ms.get("pred_s", np.nan) * FPS, m0=mt["m0"], m0_swap=ms.get("m0", np.nan),
                       p0=mt["p0"], pzp=mt["pzp"])
            rows.append(row)
            if cond == "stock":
                for li, lg in enumerate(lt):
                    m = mets(lg)
                    rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, judge="synchformer",
                                     cond=f"lens_b{li}", score=m["mzp"], off=m["pred_s"] * FPS, m0=m["m0"], p0=m["p0"], pzp=m["pzp"]))
        if i % 100 == 0:
            log(f"synch {i}/{len(S)}")
    write(rows, "synch.csv")
    META["t_synch"] = time.time() - T0

json.dump(META, open(OUT / "meta.json", "w"), indent=1, default=str)
log("done")
