"""Synchformer for the decision head (ArticSync fix/COMBINED.md): per-frame embeddings and its own scores.

Embeddings: for each clip (a LatentSync-aligned face crop from ls_judge.py prep, 25 fps, 16 kHz audio), the
frozen feature extractors of the released judge read every 16-frame segment of the whole clip (stride 8), and
the tokens are mapped back to 25 fps exactly as scripts/extract_synchformer_feats.py does (its
SynchformerEncoders class is reused). ev[t], ea[t] (768-d, scaled to unit norm) go to OUT/emb/<uid>.npz, the input that
dmhead.py --emb_dir reads. Native token rates are 12.5 Hz (video) and lower (audio), so lags under 2 frames
are interpolated, not observed.

--score also writes OUT/scores.csv in dmhead.py's format: Synchformer's own readout, p(offset class 0), for the
same candidates dmhead.py scores (audio shifted by 0, +-3, +-5 frames; up to 4 same-speaker donors; the clip's
own audio rotated by half its length). offset = its argmax class in frames.
"""
import argparse, csv, math, os, subprocess, sys, tempfile
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--utts", required=True, help="utts.csv files, comma-separated (spk, lang, role)")
ap.add_argument("--uids", required=True, help="uid list files, comma-separated, or 'eval' for --eval_utts eval rows")
ap.add_argument("--eval_utts", default="")
ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--sy", required=True, help="Synchformer repo dir"); ap.add_argument("--exp", default="23-12-23T18-33-57")
ap.add_argument("--hpcnext", required=True); ap.add_argument("--score", type=int, default=0)
ap.add_argument("--work", required=True, help="WORK dir (software/Synchformer, software/LatentSync)")
ap.add_argument("--tag", default="sf_lrs3", help="extract_synchformer_feats.py EXPS key for the checkpoint")
a = ap.parse_args()
sys.path.insert(0, a.hpcnext)
import judges_extra as J  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(a.hpcnext), "scripts"))
from extract_synchformer_feats import SynchformerEncoders  # noqa: E402
from pathlib import Path  # noqa: E402

FPS, SR, NEED = 25, 16000, 5.0
dev = "cuda"
enc = SynchformerEncoders(Path(a.work), a.tag, dev)
jd = J.SynchformerJudge("synchformer", a.sy, a.exp, dev) if a.score else None
m = jd.m if jd else None
meta = {r["uid"]: r for f in a.utts.split(",") for r in csv.DictReader(open(f))}
uids = []
for f in a.uids.split(","):
    if f == "eval":
        uids += [r["uid"] for r in csv.DictReader(open(a.eval_utts)) if r["role"] == "eval"]
    else:
        uids += [l.strip() for l in open(f) if l.strip()]
uids = [u for u in sorted(set(uids)) if os.path.exists(os.path.join(a.crops, f"{u}.mp4"))]
os.makedirs(os.path.join(a.out, "emb"), exist_ok=True)
tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))


def read(u):
    p = os.path.join(a.crops, f"{u}.mp4"); wav = os.path.join(tmp, "a.wav")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", p, "-ac", "1", "-ar", str(SR), "-vn", wav], check=True)
    from scipy.io import wavfile
    from decord import VideoReader, cpu
    _, x = wavfile.read(wav)
    fr = VideoReader(p, ctx=cpu(0))[:].asnumpy()                      # T, H, W, 3 RGB
    v = torch.from_numpy(fr).permute(0, 3, 1, 2)                      # T, C, H, W uint8
    return v, torch.from_numpy(x.astype(np.float32) / 32768.0)


def five(v, au):
    dur = min(len(au) / SR, v.shape[0] / FPS)
    if dur < NEED - 1e-6:
        nf, ns, reps = int(dur * FPS), int(dur * SR), int(math.ceil(NEED / dur))
        v = v[:nf].repeat(reps, 1, 1, 1)[:int(round(NEED * FPS))]
        au = au[:ns].repeat(reps)[:int(NEED * SR)]
    return v[:int(NEED * FPS)], au[:int(NEED * SR)]


def batch(v, au):
    item = dict(video=v, audio=au, meta={"video": {"fps": [float(FPS)]}, "audio": {"framerate": [float(SR)]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    return torch.utils.data.default_collate([jd.tf(item)])


def embed(v, au):
    bgr = v.permute(0, 2, 3, 1).numpy()[..., ::-1]
    T = min(len(bgr), len(au) // (SR // FPS))
    unit = lambda x: (x / np.linalg.norm(x.astype(np.float32), axis=1, keepdims=True).clip(1e-6)).astype(np.float16)
    return unit(enc.video(bgr, T)), unit(enc.audio(au.numpy(), T))   # unit norm, like the other judges' embeddings


@torch.no_grad()
def native(v, au):
    b = batch(*five(v, au))
    with torch.autocast("cuda", enabled=bool(jd.cfg.training.use_half_precision)):
        _, lo = m(b["video"].to(dev), b["audio"].to(dev))
    p = torch.softmax(lo[0].float(), -1).cpu().numpy()
    k0 = int(np.argmin(np.abs(jd.grid)))
    return float(p[k0]), int(round(float(jd.grid[int(p.argmax())]) * FPS))


def shift_audio(au, k):
    n = abs(k) * (SR // FPS)
    if k > 0:
        return torch.cat([au[n:], torch.zeros(n)])
    return torch.cat([torch.zeros(n), au[:len(au) - n]]) if k < 0 else au


clips = {}
for j, u in enumerate(uids):
    try:
        v, au = read(u)
        dst = os.path.join(a.out, "emb", f"{u}.npz")
        if not os.path.exists(dst):
            ev, ea = embed(v, au)
            np.savez(dst, ev=ev, ea=ea)
        if a.score:
            clips[u] = au                       # audio only; video is read again when scoring (memory)
    except Exception as e:
        print(u, type(e).__name__, str(e)[:100], flush=True)
    if (j + 1) % 200 == 0:
        print(j + 1, "clips", flush=True)

if a.score:
    by_spk = {}
    for u in clips:
        by_spk.setdefault(meta[u]["spk"], []).append(u)
    with open(os.path.join(a.out, "scores.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["uid", "spk", "lang", "cand", "shift", "score", "offset"])
        for u, au in clips.items():
            v, _ = read(u)
            r = meta[u]; n = min(v.shape[0], int(len(au) / SR * FPS))
            cands = [("sync", shift_audio(au, s), s) for s in (0, -5, -3, 3, 5)]
            cands += [("ss", clips[o], 0) for o in sorted(o for o in by_spk[r["spk"]] if o != u)[:4]]
            cands += [("self", torch.roll(au, (n // 2) * (SR // FPS)), 0)]
            for c, x, s in cands:
                if len(x) < len(au):                  # a shorter donor is looped to the clip's length
                    x = x.repeat(int(math.ceil(len(au) / len(x))))
                sc, off = native(v, x[:len(au)])
                w.writerow([u, r["spk"], r["lang"], c, s, f"{sc:.5f}", off])
    print("scores written", len(clips), "clips", flush=True)
print("SF_EXPORT_DONE", len(uids), flush=True)
