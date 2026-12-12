"""StableSyncNet (LatentSync) arm of amendment 2 (research/langpilot/PREREG_CONFIRM.md, R1).

prep:  from each raw clip, a loose square crop around the VoxBlink2 track (2.2 x the box side, 384 px,
       25 fps), then LatentSync's own face alignment (VideoProcessor.affine_transform_video, 256 px) and
       its audio muxing, as in its preprocess/affine_transform.py. Clips where alignment fails are dropped,
       as LatentSync's pipeline drops them. No SyncNet-confidence filter (it would carry the judge's bias).
lists: train/val file lists per arm (EN, JA, MIXa) of aligned clips; val is 64 clips of the same arm (monitoring only).
eval:  score aligned wave 2 clips like hpc_next/04_judges.sbatch's stable_score (16-frame windows, cosine
       distance, vshift 15, conf = median - min), with the frames already aligned.
export: per-frame embeddings for the decision head (dmhead.py --emb_dir): for each clip, ev[t] = the visual
       encoder on the 16 frames from t, ea[t] = the audio encoder on the mel window from frame t, both
       L2-normalised; written as OUT/<uid>.npz (ev, ea, float16). One checkpoint per call (--runs name=ckpt).
Copied from the trainlang branch (langpilot/ls_judge.py); lists and export added for the combined fix.
Run from the LatentSync directory (its audio config is read at import time)."""
import argparse, csv, os, subprocess, sys, tempfile
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["prep", "lists", "eval", "export"])
ap.add_argument("--utts"); ap.add_argument("--tracks"); ap.add_argument("--raw"); ap.add_argument("--crops")
ap.add_argument("--uids", help="comma-separated uid list files, or 'eval' for the selection's eval role")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--arms_dir"); ap.add_argument("--out")
ap.add_argument("--runs", help="name=ckpt,... ; ckpt 'base' = the released stable_syncnet.pt")
ap.add_argument("--ls", default=os.environ.get("LS_DIR", "."))
a = ap.parse_args()


def ff(*x):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *x], check=True)


def uid_list():
    out = []
    for f in a.uids.split(","):
        if f == "eval":
            out += [r["uid"] for r in csv.DictReader(open(a.utts)) if r["role"] == "eval"]
        else:
            out += [l.strip() for l in open(f) if l.strip()]
    return sorted(set(out))


if a.cmd == "prep":
    import cv2, torch
    sys.path.insert(0, a.ls); os.chdir(a.ls)
    from latentsync.utils.image_processor import VideoProcessor
    from latentsync.utils.util import write_video
    vp = VideoProcessor(256, "cuda")
    si, sk = (int(x) for x in a.shard.split("/"))
    tz = [np.load(t) for t in a.tracks.split(",")]
    tracks = {k: z for z in tz for k in z.files}
    todo = [u for j, u in enumerate(uid_list()) if j % sk == si]
    os.makedirs(a.crops, exist_ok=True)
    st = os.path.join(a.crops, f"_lsprep_{si}of{sk}.csv")
    seen = {r["uid"] for r in csv.DictReader(open(st))} if os.path.exists(st) else set()
    f = open(st, "a", newline=""); w = csv.writer(f)
    if not seen:
        w.writerow(["uid", "ok", "error", "n_frames"])
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
    print(f"shard {si}/{sk}: {len(todo)} clips, {len(seen)} done", flush=True)
    for i, u in enumerate(todo):
        if u in seen:
            continue
        src, dst = os.path.join(a.raw, f"{u}.mp4"), os.path.join(a.crops, f"{u}.mp4")
        try:
            if not os.path.exists(src) or u not in tracks:
                raise FileNotFoundError("no raw clip" if not os.path.exists(src) else "no track")
            h, wd = (int(v) for v in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=height,width", "-of", "csv=p=0:s=x", src], capture_output=True, text=True).stdout.strip().split("x")[::-1])
            v = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", src, "-vf", "fps=25", "-f", "rawvideo", "-pix_fmt",
                                "bgr24", "-"], capture_output=True).stdout
            fr = np.frombuffer(v, np.uint8).reshape(-1, h, wd, 3)
            tr = tracks[u][u].astype(np.float32)
            sc = 1.0 if ((tr[:, 0] + tr[:, 2]).max() <= wd * 1.02 and (tr[:, 1] + tr[:, 3]).max() <= h * 1.02) else h / 720
            tr = tr * sc
            k = 5; pad_ = np.pad(tr, ((k // 2, k // 2), (0, 0)), mode="edge")
            tr = np.stack([np.convolve(pad_[:, j], np.ones(k) / k, mode="valid") for j in range(4)], 1)
            n = min(len(fr), len(tr))
            if n < 48:
                raise ValueError("too short")
            loose = np.empty((n, 384, 384, 3), np.uint8)
            for t in range(n):
                s = int(round(2.2 * max(tr[t, 2], tr[t, 3]))); cx, cy = tr[t, 0] + tr[t, 2] / 2, tr[t, 1] + tr[t, 3] / 2
                img = cv2.copyMakeBorder(fr[t], s, s, s, s, cv2.BORDER_CONSTANT)
                l, tp = int(round(cx - s / 2)) + s, int(round(cy - s / 2)) + s
                loose[t] = cv2.resize(img[tp:tp + s, l:l + s], (384, 384), interpolation=cv2.INTER_AREA)
            lp = os.path.join(tmp, "loose.mp4"); vt = os.path.join(tmp, "v.mp4"); at = os.path.join(tmp, "a.wav")
            write_video(lp, loose[..., ::-1].copy(), fps=25)
            al = vp.affine_transform_video(lp)                       # (T, 256, 256, 3) RGB, LatentSync's alignment
            write_video(vt, al, fps=25)
            ff("-i", src, "-t", f"{n / 25:.3f}", "-ac", "1", "-ar", "16000", "-vn", at)
            ff("-i", vt, "-i", at, "-c:v", "libx264", "-c:a", "aac", "-map", "0:v", "-map", "1:a", "-q:v", "0", "-q:a", "0", dst)
            w.writerow([u, 1, "", n])
        except Exception as e:
            w.writerow([u, 0, f"{type(e).__name__}: {e}"[:160], ""])
        f.flush()
        if (i + 1) % 100 == 0:
            print(i + 1, "done", flush=True)

elif a.cmd == "lists":
    ok = set()
    for fn in os.listdir(a.crops):
        if fn.startswith("_lsprep_"):
            ok |= {r["uid"] for r in csv.DictReader(open(os.path.join(a.crops, fn))) if r["ok"] == "1"}
    os.makedirs(a.out, exist_ok=True)
    for arm in ("EN", "JA", "MIXa"):
        us = [l.strip() for l in open(os.path.join(a.arms_dir, f"{arm}.txt")) if l.strip()]
        keep = [os.path.join(a.crops, f"{u}.mp4") for u in us if u in ok]
        open(os.path.join(a.out, f"train_{arm}.txt"), "w").write("\n".join(keep) + "\n")
        open(os.path.join(a.out, f"val_{arm}.txt"), "w").write("\n".join(keep[:64]) + "\n")
        print(arm, "arm clips", len(us), "aligned", len(keep))

elif a.cmd == "export":
    import math, torch
    from einops import rearrange
    from omegaconf import OmegaConf
    from scipy.io import wavfile
    sys.path.insert(0, a.ls); os.chdir(a.ls)
    from latentsync.models.stable_syncnet import StableSyncNet
    from latentsync.utils.audio import melspectrogram
    from decord import VideoReader, cpu
    scfg = OmegaConf.load("configs/syncnet/syncnet_16_pixel_attn.yaml")
    NF, FPS = int(scfg.data.num_frames), 25
    MELW, MEL = math.ceil(NF / 5 * 16), 80
    emb = lambda net, x: torch.nn.functional.normalize(net(x).reshape(x.shape[0], -1).float(), dim=1)
    (name, ck), = [r.split("=", 1) for r in a.runs.split(",")]
    net = StableSyncNet(OmegaConf.to_container(scfg.model)).cuda().half().eval()
    sd = torch.load("checkpoints/stable_syncnet.pt" if ck == "base" else ck, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd); net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
    todo = [u for u in uid_list() if os.path.exists(os.path.join(a.crops, f"{u}.mp4"))
            and not os.path.exists(os.path.join(a.out, f"{u}.npz"))]
    print(name, len(todo), "clips to export", flush=True)
    for j, u in enumerate(todo):
        try:
            p = os.path.join(a.crops, f"{u}.mp4"); wav = os.path.join(tmp, "a.wav")
            ff("-i", p, "-ac", "1", "-vn", "-acodec", "pcm_s16le", "-ar", "16000", wav)
            _, x = wavfile.read(wav); mel = melspectrogram(x.astype(np.float32) / 32768)
            fr = VideoReader(p, ctx=cpu(0))[:].asnumpy()
            pix = rearrange(torch.from_numpy(fr), "t h w c -> t c h w").float() / 127.5 - 1
            pix = pix[:, :, pix.shape[2] // 2:, :]
            Tm = mel.shape[1]
            n = min(pix.shape[0] - NF + 1, int((Tm - MELW) * FPS / MEL) + 1)
            if n < 64:
                raise ValueError("too short")
            with torch.no_grad():
                ev = torch.cat([emb(net.visual_encoder, torch.stack([rearrange(pix[i:i + NF], "f c h w -> (f c) h w")
                                for i in range(c, min(c + 16, n))]).half().cuda()) for c in range(0, n, 16)])
                idx = [int(MEL * q / FPS) for q in range(n)]
                aw = torch.from_numpy(np.stack([mel[:, k:k + MELW] for k in idx])).unsqueeze(1).half().cuda()
                ea = torch.cat([emb(net.audio_encoder, aw[b:b + 512]) for b in range(0, n, 512)])
            np.savez(os.path.join(a.out, f"{u}.npz"), ev=ev.half().cpu().numpy(), ea=ea.half().cpu().numpy())
        except Exception as e:
            print(u, type(e).__name__, str(e)[:100], flush=True)
        if (j + 1) % 200 == 0:
            print(j + 1, "clips exported", flush=True)

else:  # eval
    import math, torch
    from einops import rearrange
    from omegaconf import OmegaConf
    from scipy.io import wavfile
    sys.path.insert(0, a.ls); os.chdir(a.ls)
    from latentsync.models.stable_syncnet import StableSyncNet
    from latentsync.utils.audio import melspectrogram
    from decord import VideoReader, cpu
    scfg = OmegaConf.load("configs/syncnet/syncnet_16_pixel_attn.yaml")
    NF, FPS, VS = int(scfg.data.num_frames), 25, 15
    MELW, MEL = math.ceil(NF / 5 * 16), 80
    emb = lambda net, x: torch.nn.functional.normalize(net(x).reshape(x.shape[0], -1).float(), dim=1)
    meta = {r["uid"]: r for r in csv.DictReader(open(a.utts)) if r["role"] == "eval"}
    clips = [u for u in sorted(meta) if os.path.exists(os.path.join(a.crops, f"{u}.mp4"))]
    print(len(clips), "of", len(meta), "eval clips aligned", flush=True)
    tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
    nets = {}
    for spec in a.runs.split(","):
        name, ck = spec.split("=", 1)
        net = StableSyncNet(OmegaConf.to_container(scfg.model)).cuda().half().eval()
        sd = torch.load("checkpoints/stable_syncnet.pt" if ck == "base" else ck, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd); net.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
        nets[name] = net
    rows = []
    for j, u in enumerate(clips):
        m = meta[u]
        try:
            p = os.path.join(a.crops, f"{u}.mp4"); wav = os.path.join(tmp, "a.wav")
            ff("-i", p, "-ac", "1", "-vn", "-acodec", "pcm_s16le", "-ar", "16000", wav)
            _, x = wavfile.read(wav); mel = melspectrogram(x.astype(np.float32) / 32768)
            fr = VideoReader(p, ctx=cpu(0))[:].asnumpy()
            pix = rearrange(torch.from_numpy(fr), "t h w c -> t c h w").float() / 127.5 - 1
            pix = pix[:, :, pix.shape[2] // 2:, :]
            T, Tm, i0, i1 = pix.shape[0], mel.shape[1], VS, pix.shape[0] - NF - VS
            if i1 - i0 < 8 or Tm < MELW + 4:
                raise ValueError("too short")
            vin = [torch.stack([rearrange(pix[i:i + NF], "f c h w -> (f c) h w") for i in range(c, min(c + 16, i1))]).half().cuda()
                   for c in range(i0, i1, 16)]
            # one audio window per distinct start frame (i + d), encoded once and reused for every shift
            st = np.arange(i0 - VS, i1 + VS)
            idx = np.array([max(0, min(int(MEL * q / FPS), Tm - MELW)) for q in st])
            aw = torch.from_numpy(np.stack([mel[:, j:j + MELW] for j in idx])).unsqueeze(1).half().cuda()
            for name, net in nets.items():
                with torch.no_grad():
                    ve = torch.cat([emb(net.visual_encoder, v) for v in vin])
                    ae = torch.cat([emb(net.audio_encoder, aw[b:b + 512]) for b in range(0, len(aw), 512)])
                    n = ve.shape[0]
                    ds = np.array([(1 - (ve * ae[d:d + n]).sum(1)).mean().item() for d in range(2 * VS + 1)])
                kk = int(ds.argmin())
                rows.append([name, u, m["spk"], m["lang"], 1, i1 - i0, f"{np.median(ds) - ds.min():.6g}", VS - kk])
        except Exception as e:
            rows += [[name, u, m["spk"], m["lang"], 0, 0, "", ""] for name in nets]
            print(u, type(e).__name__, str(e)[:100], flush=True)
        if (j + 1) % 100 == 0:
            print(j + 1, "clips scored", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "uid", "spk", "lang", "ok", "n_windows", "conf", "offset"]); w.writerows(rows)
    print("wrote", a.out, len(rows), "rows")
