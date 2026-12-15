"""ArticSync (BiEncoder-1D) for the decision head (ArticSync fix/COMBINED.md): per-frame embeddings and its own scores.

For each clip (a LatentSync-aligned face crop from ls_judge.py prep), frames are read at 25 fps and 224 px without a
second face crop, then MultiVSR/VTP and MMS features go through a trained checkpoint's encoders exactly as
scripts/predict.py does. ev[t] and ea[t] are the per-frame articulatory embeddings (heads flattened; each head is
already L2-normalised by the stems), written to OUT/emb/<uid>.npz for dmhead.py --emb_dir.

--score also writes OUT/scores.csv in dmhead.py's format: the checkpoint's own readout (sync log-odds from
articsync.scoring.score_pair_curves) for the same candidates dmhead.py scores (audio advanced by 0, +-3, +-5
frames; up to 4 same-speaker donors; the clip's own audio rotated by half its length). offset = its lag argmax.
"""
import argparse, csv, os, sys
from pathlib import Path
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--utts", required=True); ap.add_argument("--uids", required=True); ap.add_argument("--eval_utts", default="")
ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ckpt", required=True); ap.add_argument("--sw_root", required=True)
ap.add_argument("--code", required=True, help="scratch-repo root (articsync package, scripts/evaluate.py)")
ap.add_argument("--score", type=int, default=0); ap.add_argument("--max_t", type=int, default=400)
a = ap.parse_args()
sys.path.insert(0, a.code); sys.path.insert(0, os.path.join(a.code, "scripts")); sys.path.insert(0, os.path.join(a.code, "hpc_next"))
from articsync.features import HOP, MMSWrapper, MVSRWrapper, delta_rms_f32, read_video_frames_224, read_wav_float32, shift_audio_f32  # noqa: E402
from articsync.scoring import score_pair_curves  # noqa: E402
from evaluate import load_ckpt_model  # noqa: E402

dev = "cuda"
model, cfg = load_ckpt_model(Path(a.ckpt), dev, a.sw_root)
assert not cfg.get("finetune_mvsr", False), "fine-tuned MultiVSR checkpoints are not supported here"
sw = Path(a.sw_root); mv = MVSRWrapper(sw, dev); mm = MMSWrapper(dev)
meta = {r["uid"]: r for f in a.utts.split(",") for r in csv.DictReader(open(f))}
uids = []
for f in a.uids.split(","):
    uids += ([r["uid"] for r in csv.DictReader(open(a.eval_utts)) if r["role"] == "eval"] if f == "eval"
             else [l.strip() for l in open(f) if l.strip()])
uids = [u for u in sorted(set(uids)) if os.path.exists(os.path.join(a.crops, f"{u}.mp4"))]
os.makedirs(os.path.join(a.out, "emb"), exist_ok=True)


@torch.no_grad()
def enc_v(frames):
    vtp, mvsr = mv(frames)
    vt = torch.from_numpy(delta_rms_f32(vtp)).to(dev)[None] if cfg["use_vtp"] else None
    mvt = torch.from_numpy(delta_rms_f32(mvsr)).to(dev)[None] if cfg.get("use_mvsr", True) else None
    return model.encode_v(mvsr=mvt, vtp=vt, raw_vtp=None)[0]          # [T, H, d_h]


@torch.no_grad()
def enc_a(wav, T):
    return model.encode_a(torch.from_numpy(delta_rms_f32(mm(wav, T))).to(dev)[None])[0]


wavs, zvs = {}, {}
for j, u in enumerate(uids):
    try:
        p = Path(a.crops) / f"{u}.mp4"
        wav = read_wav_float32(p, sw.parent)
        fr = read_video_frames_224(p, max_t=a.max_t, face_crop_if_wide=False, mp_detector=None)
        T = min(len(fr), len(wav) // HOP)
        if T < 48:
            raise ValueError("too short")
        zv = enc_v(fr[:T]); za = enc_a(wav, T)
        dst = os.path.join(a.out, "emb", f"{u}.npz")
        if not os.path.exists(dst):
            np.savez(dst, ev=zv.flatten(1).half().cpu().numpy(), ea=za.flatten(1).half().cpu().numpy())
        if a.score:
            wavs[u], zvs[u] = wav[:T * HOP], zv
    except Exception as e:
        print(u, type(e).__name__, str(e)[:100], flush=True)
    if (j + 1) % 200 == 0:
        print(j + 1, "clips", flush=True)

if a.score:
    by_spk = {}
    for u in wavs:
        by_spk.setdefault(meta[u]["spk"], []).append(u)
    with open(os.path.join(a.out, "scores.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["uid", "spk", "lang", "cand", "shift", "score", "offset"])
        for u, wav in wavs.items():
            r = meta[u]; zv = zvs[u]; T = zv.shape[0]
            cands = [("sync", shift_audio_f32(wav, -s), s) for s in (0, -5, -3, 3, 5)]   # -s: audio advanced by s
            for o in sorted(o for o in by_spk[r["spk"]] if o != u)[:4]:
                x = wavs[o]
                cands.append(("ss", np.tile(x, int(np.ceil(len(wav) / len(x))))[:len(wav)], 0))
            cands.append(("self", np.roll(wav, (T // 2) * HOP), 0))
            res = score_pair_curves(model, zv, [enc_a(x.astype(np.float32), T) for _, x, _ in cands])
            for k, (c, _, s) in enumerate(cands):
                w.writerow([u, r["spk"], r["lang"], c, s, f"{float(res['sync_logodds'][k]):.5f}", int(res["pred_offset"][k])])
    print("scores written", len(wavs), "clips", flush=True)
print("AS_EXPORT_DONE", len(uids), flush=True)
