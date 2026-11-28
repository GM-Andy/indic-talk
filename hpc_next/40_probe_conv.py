"""Swarm internals sweep, conv two-tower judges (research/swarm/internals/PREREG_SWEEP.md).

Judges (JUDGE env): syncnet_v2, syncnet_v2_rand (random init, probe control only),
stable_syncnet, wav2lip_expert.

STEP=dump (GPU). For every clip of SAMPLE:
  versions r076, r100, r132 at mouth gain 1, and r100 at mouth gains 0.5 and 1.5
  (internals_lib.motion_gain: x' = L + alpha (x - L) on the lower face; audio untouched).
  At every tapped layer of the visual tower (all five) and the audio tower (r076/r100/r132),
  each window's activation is pooled over non-channel axes; the clip mean and std over windows
  are saved: DUMP/<judge>/<uid>.npz keys "<tower>|<layer>|<ver>|mean|std", "score|<ver>".
  r100 final embeddings ve, ae are saved too (float16), for the intervention pass.
STEP=intervene (GPU). Reads DIRS (written by 40b_probe_analyse.py: directions fit on English
  speakers of half A only). For each tapped layer and each condition, re-runs the tower from
  that layer with the edit and re-scores with the judge's own rule:
    erase  rank-k orthogonal projection, all clips of INT_LANGS, real directions
           (rate, amp, lang, artic = span(rate, amp)) and controls (rank-matched random
           directions, seeds 0-2; top-k English principal components)
    steer  Japanese clips only, x + beta d with beta = English minus Japanese mean projection
           on half A; controls: random unit directions at the same beta (seeds 0-1)
  Swap negatives: each clip gets 2 same-language other-speaker partners (seed 0). For a visual
  edit the negative is (edited video i, raw audio j); for an audio edit (raw video j, edited
  audio i). Output RESULTS/probe_int_<judge>.csv: uid, cond, pos, neg0, neg1.
Env: JUDGE, STEP, SAMPLE, VERSIONS_DIR, DUMP, DIRS, RESULTS, LIMIT (clips per language),
     SHARD i/k, MAXL (layers per tower, default 6), INT_LANGS (default en,ja,ko).
"""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import internals_lib as L  # noqa: E402
import probe_lib as P  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
JUDGE = os.environ.get("JUDGE", "syncnet_v2")
STEP = os.environ.get("STEP", "dump")
VDIR = Path(os.environ.get("VERSIONS_DIR", "."))
DUMP = Path(os.environ.get("DUMP", "dump")) / JUDGE
RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
LIMIT = int(os.environ.get("LIMIT", "0"))
MAXL = int(os.environ.get("MAXL", "6"))
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
VERS = ["r076", "r100", "r132"]
INT_VER = os.environ.get("INT_VER", "r100")          # dose: score a degraded video version, clean audio
INT_VDIR = Path(os.environ.get("INT_VDIR", str(VDIR)))
VSUF = "" if INT_VER == "r100" else f"@{INT_VER}"
COND_RX = os.environ.get("COND_RX", "")
COND_TOWERS = os.environ.get("COND_TOWERS", "v,a").split(",")
SAME_AUDIO = set(os.environ.get("SAME_AUDIO_VERS", "r050,r062").split(","))   # versions whose own wav must be used
GAINS = [0.5, 1.5]


def read_frames(p):
    import cv2
    cap, fr = cv2.VideoCapture(str(p)), []
    while True:
        ok, x = cap.read()
        if not ok:
            break
        fr.append(x if x.shape[:2] == (224, 224) else cv2.resize(x, (224, 224)))
    return np.stack(fr)


# ------------------------------------------------------------------ adapters
class SyncNetA:
    """syncnet_python SyncNetInstance maths (as 30_internals_dump.feats)."""
    metric = "euclid"

    def __init__(self, random_init=False):
        sn = os.environ["SYNCNET_DIR"]; sys.path.insert(0, sn)
        from SyncNetModel import S
        torch.manual_seed(0)
        net = S(num_layers_in_fc_layers=1024)
        if not random_init:
            net.load_state_dict(torch.load(f"{sn}/data/syncnet_v2.model", map_location="cpu"))
        self.net = net.to(DEV).eval()
        self.vroots = [("lip", net.netcnnlip), ("fclip", net.netfclip)]
        self.aroots = [("aud", net.netcnnaud), ("fcaud", net.netfcaud)]

    @torch.no_grad()
    def video(self, crops, bs=64):
        x = torch.from_numpy(crops.astype(np.float32)).permute(3, 0, 1, 2)[None]
        n = len(crops) - 5; out = []
        for i in range(0, n, bs):
            xv = torch.cat([x[:, :, j:j + 5] for j in range(i, min(n, i + bs))]).to(DEV)
            out.append(self.net.netfclip(self.net.netcnnlip(xv).view(xv.shape[0], -1)))
        return torch.cat(out).float()

    @torch.no_grad()
    def audio(self, wav, T=None, bs=64):
        import python_speech_features
        mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(wav, 16000))])
        cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
        n = int(np.floor(len(wav) / 640)) - 5; out = []
        for i in range(0, n, bs):
            xa = torch.cat([cct[:, :, :, j * 4:j * 4 + 20] for j in range(i, min(n, i + bs))]).to(DEV)
            out.append(self.net.netfcaud(self.net.netcnnaud(xa).view(xa.shape[0], -1)))
        return torch.cat(out).float()

    def score(self, v, a):
        return P.t_lse_euclid(v, a)


class StableA:
    """LatentSync StableSyncNet, judge code extracted from 08_judges.sbatch (as 25_embed_dump)."""
    metric = "cos"

    def __init__(self):
        g = {"__name__": "judge_lib"}
        exec(open(os.environ["JUDGE_LIB"]).read(), g)
        self.g = g; ssn = g["ssn"]
        self.vroots = [("vis", ssn.visual_encoder)]; self.aroots = [("aud", ssn.audio_encoder)]

    @torch.no_grad()
    def video(self, frames):
        import cv2
        g = self.g; RES_, NF = g["RES"], g["NF"]
        pix = torch.from_numpy(np.stack([cv2.resize(fr, (RES_, RES_)) for fr in frames])).permute(0, 3, 1, 2).float() / 127.5 - 1
        pix = pix[:, :, pix.shape[2] // 2:, :]
        idx = list(range(0, pix.shape[0] - NF + 1))
        win = lambda c: torch.stack([pix[i:i + NF].reshape(-1, pix.shape[2], pix.shape[3]) for i in idx[c:c + 32]])
        return torch.cat([g["emb"](g["ssn"].visual_encoder, win(c).half().to(DEV)) for c in range(0, len(idx), 32)]).float()

    @torch.no_grad()
    def audio(self, wav, T):
        g = self.g; NF, MELW, MEL, FPS = g["NF"], g["MELW"], g["MEL"], g["FPS"]
        mel = g["melspectrogram"](wav.astype(np.float32) / 32768); Tm = mel.shape[1]
        if Tm < MELW:
            mel = np.pad(mel, ((0, 0), (0, MELW - Tm))); Tm = MELW
        st = [max(0, min(int(MEL * i / FPS), Tm - MELW)) for i in range(0, T - NF + 1)]
        aw = np.stack([mel[:, q:q + MELW] for q in st])
        return torch.cat([g["emb"](g["ssn"].audio_encoder, torch.from_numpy(aw[c:c + 64]).unsqueeze(1).half().to(DEV))
                          for c in range(0, len(aw), 64)]).float()

    def score(self, v, a):
        return P.t_lse_cos(v, a)


class W2LA:
    """Wav2Lip SyncNet_color (judges_extra.Wav2LipExpert maths)."""
    metric = "cos"

    def __init__(self):
        import judges_extra as J
        self.J = J
        jw = Path(os.environ.get("JW", "."))
        self.jd = J.Wav2LipExpert(Path(os.environ.get("W2L_DIR", jw / "Wav2Lip")), jw / "lipsync_expert.pth", DEV)
        self.vroots = [("face", self.jd.net.face_encoder)]; self.aroots = [("audio", self.jd.net.audio_encoder)]

    @torch.no_grad()
    def video(self, frames):
        import cv2
        x = np.stack([cv2.resize(f, (96, 96)) for f in frames]).astype(np.float32) / 255.
        x = torch.from_numpy(x[:, 48:]).permute(0, 3, 1, 2)
        n = len(frames) - 5 + 1
        win = torch.stack([x[i:i + 5].reshape(-1, 48, 96) for i in range(n)])
        return torch.cat([self.J._unit(self.jd.net.face_encoder(win[c:c + 256].to(DEV))) for c in range(0, n, 256)]).float()

    @torch.no_grad()
    def audio(self, wav, T):
        J = self.J; mel = J.w2l_mel(wav.astype(np.float32) / 32768.0); n = T - 5 + 1
        need = int(80. * (n - 1) / J.FPS) + 16
        if mel.shape[1] < need:
            mel = np.pad(mel, ((0, 0), (0, need - mel.shape[1])))
        aw = torch.from_numpy(np.stack([mel[:, int(80. * i / J.FPS):int(80. * i / J.FPS) + 16] for i in range(n)])).unsqueeze(1).float()
        return torch.cat([self.J._unit(self.jd.net.audio_encoder(aw[c:c + 512].to(DEV))) for c in range(0, n, 512)]).float()

    def score(self, v, a):
        return float(self.J.lag_sweep(v, a)[0])


def make(judge):
    return {"syncnet_v2": lambda: SyncNetA(), "syncnet_v2_rand": lambda: SyncNetA(True),
            "stable_syncnet": StableA, "wav2lip_expert": W2LA}[judge]()


def sample():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    if LIMIT:
        s = s.groupby("group").head(LIMIT)
    return s


def load_clip(uid, ver, gain=1.0):
    vid, wav = VDIR / uid / f"{ver}.mp4", VDIR / uid / f"{ver}.wav"
    if not (vid.exists() and wav.exists()):
        return None, None
    fr = read_frames(vid); _, w = wavfile.read(str(wav))
    return (L.motion_gain(fr, gain) if gain != 1.0 else fr), w


# ------------------------------------------------------------------ dump
def dump():
    A = make(JUDGE); DUMP.mkdir(parents=True, exist_ok=True)
    vl, al = P.pick_layers(A.vroots, MAXL), P.pick_layers(A.aroots, MAXL)
    print("visual layers:", [n for n, _ in vl], "\naudio layers:", [n for n, _ in al], flush=True)
    s = sample().iloc[si::sk]; ok = fail = 0
    for r in s.itertuples():
        f = DUMP / f"{r.uid}.npz"
        if f.exists():
            continue
        t0 = time.time(); out = {}
        try:
            for ver in VERS:
                fr, w = load_clip(r.uid, ver)
                if fr is None:
                    continue
                gains = [1.0] + (GAINS if ver == "r100" else [])
                with P.Taps(al) as ta:
                    ae = A.audio(w, len(fr))
                ra = ta.take()
                for g in gains:
                    frg = L.motion_gain(fr, g) if g != 1.0 else fr
                    with P.Taps(vl) as tv:
                        ve = A.video(frg)
                    rv = tv.take(); tag = ver if g == 1.0 else f"{ver}g{int(g * 100):03d}"
                    for k, x in rv.items():
                        out[f"v|{k}|{tag}|mean"], out[f"v|{k}|{tag}|std"] = x.mean(0), x.std(0)
                    out[f"score|{tag}"] = np.float32(A.score(ve, ae))
                    if tag == "r100":
                        out["ve"], out["ae"] = ve.cpu().half().numpy(), ae.cpu().half().numpy()
                for k, x in ra.items():
                    out[f"a|{k}|{ver}|mean"], out[f"a|{k}|{ver}|std"] = x.mean(0), x.std(0)
            if "ve" not in out:
                raise RuntimeError("no r100 version")
            np.savez_compressed(str(f) + ".tmp.npz", **out); os.replace(str(f) + ".tmp.npz", f); ok += 1
        except Exception as e:  # noqa: BLE001 (counted and printed)
            fail += 1; print("failed", r.uid, type(e).__name__, str(e)[:200], flush=True)
        AE[r.uid] = ae_keep                    # partners' negatives always use the clean r100 audio
        print(f"{r.uid} {time.time() - t0:.1f}s", flush=True)
    print(f"probe dump {JUDGE}: ok {ok} failed {fail} files {len(list(DUMP.glob('*.npz')))}", flush=True)


# ------------------------------------------------------------------ intervene
def conditions(D, s_lang):
    """Yield (cond, tower, layer, mode, fn_factory_args). D: dict from DIRS npz."""
    keys = sorted({k.rsplit("|", 2)[0] for k in D if k.count("|") >= 3})  # "<tower>|<layer>"
    for tl in keys:
        tower, layer = tl.split("|", 1)
        mu = D[f"{tl}|mu|vec"]
        for name in [k.split("|")[-2] for k in D if k.startswith(tl + "|") and k.endswith("|U")]:
            yield f"erase|{tl}|{name}", tower, layer, "erase", (D[f"{tl}|{name}|U"], mu)
        for name in ("rate", "amp", "lang"):
            if f"{tl}|{name}|beta" in D:
                beta = float(D[f"{tl}|{name}|beta"]); d = D[f"{tl}|{name}|U"][:, 0]
                yield f"steer|{tl}|{name}", tower, layer, "steer", (d, beta)
                for sd in (0, 1):
                    rng = np.random.default_rng(1000 + sd); rd = rng.standard_normal(len(d)); rd /= np.linalg.norm(rd)
                    yield f"steer|{tl}|rand{sd}_for_{name}", tower, layer, "steer", (rd.astype(np.float32), beta)


def intervene():
    A = make(JUDGE)
    lay = {"v": dict(P.pick_layers(A.vroots, MAXL)), "a": dict(P.pick_layers(A.aroots, MAXL))}
    D = dict(np.load(os.environ["DIRS"]))
    langs = os.environ.get("INT_LANGS", "en,ja,ko").split(",")
    s = sample(); s = s[s.lang.isin(langs)]
    s = s[[(DUMP / f"{u}.npz").exists() for u in s.uid]].reset_index(drop=True)
    E = {u: np.load(DUMP / f"{u}.npz") for u in s.uid}
    VE = {u: torch.from_numpy(E[u]["ve"].astype(np.float32)).to(DEV) for u in s.uid}
    AE = {u: torch.from_numpy(E[u]["ae"].astype(np.float32)).to(DEV) for u in s.uid}
    rng = np.random.default_rng(0); partners = {}
    for i, r in s.iterrows():
        cand = s[(s.lang == r.lang) & (s.speaker != r.speaker)].uid.values
        partners[r.uid] = list(rng.choice(cand, size=min(2, len(cand)), replace=False))
    conds = [c for c in conditions(D, None) if c[1] in COND_TOWERS and (not COND_RX or re.search(COND_RX, c[0]))]
    if INT_VER != "r100":
        assert COND_TOWERS == ["v"], "dose runs edit the visual tower only (negatives keep clean partner audio)"
    print(f"{len(s)} clips, {len(conds)} conditions", flush=True)
    rows = []
    mine = s.iloc[si::sk]
    for r in mine.itertuples():
        t0 = time.time()
        if INT_VER == "r100":
            fr, w = load_clip(r.uid, "r100")
        else:
            vid = INT_VDIR / r.uid / f"{INT_VER}.mp4"
            fr = read_frames(vid) if vid.exists() else None
        if fr is None:
            continue
        ae_keep = AE[r.uid]; NA = {}
        if INT_VER != "r100":                  # degraded video, clean audio embedding from the dump
            with torch.no_grad():
                VE[r.uid] = A.video(fr)
                wav_p = INT_VDIR / r.uid / f"{INT_VER}.wav"
                if INT_VER in SAME_AUDIO and wav_p.exists():   # speed versions: audio is stretched too
                    AE[r.uid] = A.audio(wavfile.read(str(wav_p))[1], len(fr))
                    for j in partners[r.uid]:          # matched negatives: partner audio at the same speed
                        wj = INT_VDIR / j / f"{INT_VER}.wav"
                        if wj.exists():
                            NA[j] = A.audio(wavfile.read(str(wj))[1], len(fr))
        neg = lambda v, a, pick: [A.score(v, NA.get(j, AE[j])) if pick == "v" else A.score(VE[j], a) for j in partners[r.uid]]
        rows.append(dict(uid=r.uid, cond="raw", pos=A.score(VE[r.uid], AE[r.uid]),
                         **{f"neg{k}": x for k, x in enumerate(neg(VE[r.uid], AE[r.uid], "v"))}))
        for cond, tower, layer, mode, args in conds:
            if mode == "steer" and r.lang != "ja":
                continue
            fn = P.erase_fn(*args) if mode == "erase" else P.steer_fn(*args)
            with P.Taps([(layer, lay[tower][layer])]) as t:
                t.record, t.edit = False, (layer, fn)
                if tower == "v":
                    v, a = A.video(fr), AE[r.uid]
                else:
                    v, a = VE[r.uid], A.audio(w, len(fr))
            rows.append(dict(uid=r.uid, cond=cond, pos=A.score(v, a),
                             **{f"neg{k}": x for k, x in enumerate(neg(v, a, tower))}))
        AE[r.uid] = ae_keep                    # partners' negatives always use the clean r100 audio
        print(f"{r.uid} {time.time() - t0:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(RES / f"probe_int_{JUDGE}{VSUF}_{si}of{sk}.csv", index=False)
    print(f"intervene {JUDGE}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    dump() if STEP == "dump" else intervene()
