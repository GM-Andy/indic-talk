"""Frozen per-frame features for PREREG_MODERN.md (dev clips and English training tracks).

python feats.py --sample S.csv --out DIR --backbones sn,mvsr,peav,mms --doses clean,null18,fps8,crf40,occ75,occfh75
  S.csv columns: uid, vdir, flat (1 = vdir/<uid>.mp4, 0 = vdir/<uid>/r100.mp4)
Writes DIR/<uid>__audio.npz (audio side, clean only) and DIR/<uid>__<dose>.npz (video side), all at 25 fps:
  sn_a, sn_v  SyncNet v2 window embeddings (1024), placed at each window's centre frame
  mms         MMS_FA wav2vec2 layer 15 (1024), the shared audio input of every head arm
  vtp         VTP lip feature extractor (512; Prajwal et al. 2022, English lip-reading data)
  mvsr        MultiVSR lip-reading encoder output (768; trained on 13 languages, ICASSP 2025)
  mvsr_lang   MultiVSR language-ID distribution over Whisper language tokens (clean only, diagnostic)
  pe_v, pe_a  PE-AV frame embeddings (Meta 2025, contrastive on about 100M audio-video pairs)
Resumable: existing files are skipped. Weights are read from local paths only (compute nodes are offline).
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FPS, SR, HOP, apply_dose, frame_align_windows, load_clip, resample_rows, stem_of  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ SyncNet v2
class SN:
    def __init__(self, syncnet_dir, code_root):
        sys.path.insert(0, syncnet_dir)
        sys.path.insert(0, os.path.join(code_root, "fix"))
        from SyncNetModel import S
        from extract import syncnet_feats
        self.f = syncnet_feats
        self.net = S(num_layers_in_fc_layers=1024).to(DEV).eval()
        sd = torch.load(f"{syncnet_dir}/data/syncnet_v2.model", map_location=DEV)
        self.net.load_state_dict(sd if isinstance(sd, dict) else sd.state_dict())

    def __call__(self, fr, audio):
        a16 = np.clip(audio * 32768, -32768, 32767).astype(np.int16)
        v, a = self.f(self.net, fr, a16, DEV)
        T = len(fr)
        return frame_align_windows(v, T), frame_align_windows(a, T)


# ------------------------------------------------------------------ MultiVSR (VTP + multilingual encoder)
class MVSR:
    def __init__(self, repo, ckpt, fe_ckpt):
        sys.path.insert(0, repo)
        from models import build_model, build_visual_encoder
        import tokenizer as T                            # (dataloader.py is not imported: it parses sys.argv)
        self.submask = lambda n: torch.from_numpy(np.triu(np.ones((1, n, n)), k=1).astype("uint8")) == 0
        self.model = build_model().to(DEV).eval()
        s = torch.load(ckpt, map_location="cpu")["state_dict"]
        self.model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in s.items()})
        self.enc = build_visual_encoder().to(DEV).eval()
        s = torch.load(fe_ckpt, map_location="cpu")["state_dict"]
        self.enc.load_state_dict({k.replace("module.face_encoder.", ""): v for k, v in s.items() if "face_encoder" in k})
        tok = T.get_tokenizer()
        self.sot = tok.sot_sequence[0]                   # 50258, the start symbol inference.py uses
        self.lang_ids = {c: self.sot + 1 + i for i, c in enumerate(T.LANGUAGES.keys())}

    @torch.no_grad()
    def __call__(self, fr, want_lang=False):
        x = np.stack([cv2.resize(f, (160, 160))[:, :, ::-1] for f in fr]).astype(np.float32) / 255.0   # RGB, as decord
        x = torch.from_numpy(x).permute(3, 0, 1, 2)[None]                                                # 1,3,T,160,160
        o = (160 - 96) // 2
        x = x[:, :, :, o:o + 96, o:o + 96].contiguous().to(DEV)
        T = x.shape[2]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            vtp = self.enc(x)                                                     # 1,T,512
            mask = torch.ones(1, 1, vtp.shape[1], dtype=torch.long, device=DEV)
            mem, mask = self.model.encode(vtp, mask)                              # 1,T,768
            lang = None
            if want_lang and self.lang_ids:
                tgt = torch.tensor([[self.sot]], device=DEV)
                logp = self.model.decode(mem, mask, tgt, self.submask(1).to(DEV).long())                   # log-probs over the vocabulary
                logp = logp.reshape(-1, logp.shape[-1])[-1].float()
                ids = list(self.lang_ids.values())
                p = torch.softmax(logp[ids], 0).cpu().numpy()
                lang = {c: float(q) for c, q in zip(self.lang_ids, p) if q > 1e-3}
        vtp = vtp[0].float().cpu().numpy(); mem = mem[0].float().cpu().numpy()
        return resample_rows(vtp, T), resample_rows(mem, T), lang


# ------------------------------------------------------------------ PE-AV
class PEAV:
    def __init__(self, path, fate_repo):
        import importlib.util                            # load FATE's frame-level PE-AV code under its own name
        d = os.path.join(fate_repo, "models", "pe_av")   # (MultiVSR also ships a top-level "models" module)
        spec = importlib.util.spec_from_file_location("fate_pe_av", os.path.join(d, "__init__.py"),
                                                      submodule_search_locations=[d])
        mod = importlib.util.module_from_spec(spec); sys.modules["fate_pe_av"] = mod; spec.loader.exec_module(mod)
        from safetensors.torch import load_file
        from transformers import PeAudioVideoProcessor
        cfg = mod.PeAudioVideoConfig.from_pretrained(path)
        n_cls = json.load(open(os.path.join(path, "config.json")))["audio_video_config"]["video_config"]["vision_config"]["num_classes"]
        seen = set()
        def fix(c):                                      # recent transformers rebuild the timm head with 2 labels
            if id(c) in seen or not hasattr(c, "to_dict"):
                return
            seen.add(id(c))
            if type(c).__name__ == "TimmWrapperConfig":
                c.num_labels = n_cls
            for v in vars(c).values():
                fix(v)
        fix(cfg)
        m = mod.PeAudioVideoModel(cfg)
        # The released checkpoint nests the encoders under video_model. / audio_model.; FATE's frame-level
        # class keeps them at the top level. Strip the prefix and require every encoder and head weight.
        sd = {}
        for k, v in load_file(os.path.join(path, "model.safetensors")).items():
            for pre in ("video_model.", "audio_model."):
                if k.startswith(pre) and k[len(pre):].split(".")[0] in ("video_encoder", "video_head", "audio_encoder", "audio_head"):
                    sd[k[len(pre):]] = v
        missing, unexpected = m.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.endswith(("num_batches_tracked", "bands", "inv_freq"))]
        if missing or unexpected:
            raise RuntimeError(f"PE-AV weights do not match: missing {missing[:5]} ({len(missing)}), unexpected {unexpected[:5]}")
        self.model = m.to(DEV).eval()
        self.proc = PeAudioVideoProcessor.from_pretrained(path)

    @torch.no_grad()
    def video(self, fr):
        vid = torch.from_numpy(np.ascontiguousarray(fr[:, :, :, ::-1])).permute(0, 3, 1, 2)        # T,3,H,W RGB uint8
        inp = self.proc.video_processor(videos=[vid], return_tensors="pt")
        inp = {k: v.to(DEV) for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out = self.model.video_encoder(**inp)
            h = self.model.video_head(out.last_hidden_state)
        return resample_rows(h[0].float().cpu().numpy(), len(fr))

    @torch.no_grad()
    def audio(self, audio, T):
        import torchaudio
        sr = getattr(self.proc.feature_extractor, "sampling_rate", 48000)
        a = torchaudio.functional.resample(torch.from_numpy(audio), SR, sr).numpy()
        inp = self.proc.feature_extractor(a, sampling_rate=sr, return_tensors="pt")
        inp = {k: v.to(DEV) for k, v in inp.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out = self.model.audio_encoder(**inp)
            h = self.model.audio_head(out.last_hidden_state)
        return resample_rows(h[0].float().cpu().numpy(), T)


# ------------------------------------------------------------------ MMS
class MMS:
    def __init__(self, code_root):
        sys.path.insert(0, os.path.join(code_root, "research", "judge"))
        import torchaudio
        from pj_mms import feats
        self.f = feats
        self.model = torchaudio.pipelines.MMS_FA.get_model(with_star=False).to(DEV).eval()

    def __call__(self, audio, T):
        m, _, _ = self.f(self.model, audio.astype(np.float32), 15, DEV)
        return resample_rows(m, T)


def save(path, **kw):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **{k: (v.astype(np.float16) if isinstance(v, np.ndarray) and v.dtype.kind == "f" else v)
                                for k, v in kw.items()})
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--backbones", default="sn,mvsr,peav,mms")
    ap.add_argument("--doses", default="clean")
    ap.add_argument("--syncnet_dir", default=""); ap.add_argument("--code_root", default="")
    ap.add_argument("--mvsr_repo", default=""); ap.add_argument("--mvsr_ckpt", default=""); ap.add_argument("--vtp_ckpt", default="")
    ap.add_argument("--peav", default=""); ap.add_argument("--fate_repo", default="")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    code = a.code_root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    bb = set(a.backbones.split(",")); doses = a.doses.split(",")
    S = pd.read_csv(a.sample, dtype=str).iloc[a.shard::a.nshards]
    if a.limit:
        S = S.head(a.limit)
    sn = SN(a.syncnet_dir, code) if "sn" in bb else None
    mv = MVSR(a.mvsr_repo, a.mvsr_ckpt, a.vtp_ckpt) if "mvsr" in bb else None
    pe = PEAV(a.peav, a.fate_repo) if "peav" in bb else None
    mm = MMS(code) if "mms" in bb else None
    print("device", DEV, "backbones", sorted(bb), "doses", doses, "clips", len(S), flush=True)
    log = os.path.join(a.out, f"feats_log_{a.shard}.jsonl")
    ok = fail = skip = 0; t0 = time.time()
    for i, r in enumerate(S.itertuples()):
        stem = stem_of(r.vdir, r.uid, str(r.flat) == "1")
        try:
            todo = [d for d in doses if not os.path.exists(os.path.join(a.out, f"{r.uid}__{d}.npz"))]
            fa = os.path.join(a.out, f"{r.uid}__audio.npz")
            if not todo and os.path.exists(fa):
                skip += 1; continue
            fr, au = load_clip(stem)
            T = len(fr)
            if T < 40:
                raise RuntimeError(f"clip too short ({T} frames)")
            rec = dict(uid=r.uid, T=T)
            if not os.path.exists(fa):
                kw = {}
                if sn: kw["sn_a"] = sn(fr, au)[1]
                if mm: kw["mms"] = mm(au, T)
                if pe: kw["pe_a"] = pe.audio(au, T)
                save(fa, **kw)
            for d in todo:
                fd = apply_dose(fr, d)
                kw = {}
                if sn: kw["sn_v"] = sn(fd, au)[0]
                if mv:
                    vtp, enc, lang = mv(fd, want_lang=(d == "clean"))
                    kw["vtp"], kw["mvsr"] = vtp, enc
                    if lang:
                        kw["mvsr_lang"] = np.array(json.dumps(lang)); rec["mvsr_top"] = max(lang, key=lang.get)
                if pe: kw["pe_v"] = pe.video(fd)
                save(os.path.join(a.out, f"{r.uid}__{d}.npz"), **kw)
            ok += 1; rec["ok"] = True
        except Exception as e:                                        # noqa: BLE001  record and continue
            fail += 1; rec = dict(uid=r.uid, ok=False, err=f"{type(e).__name__}: {str(e)[:200]}")
            print("failed", rec, flush=True)
            if DEV == "cuda":
                torch.cuda.empty_cache()
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(S)} clips, ok {ok}, fail {fail}, skip {skip}, {time.time() - t0:.0f} s", flush=True)
    print(f"feats done: ok {ok}, fail {fail}, skip {skip}, {time.time() - t0:.0f} s", flush=True)
    sys.exit(0 if fail <= max(3, 0.03 * len(S)) else 1)


if __name__ == "__main__":
    main()
