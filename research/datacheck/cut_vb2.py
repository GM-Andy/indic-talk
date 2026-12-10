"""Cut 5.2 s audit clips from downloaded VoxBlink2 utterances with the Split A/B recipe
(scrape/voxblink2/vb2_download.py): union of VoxBlink2's face track over the first 130 frames,
expanded by 0.02 of the frame, made square, cropped, scaled to 512x512, 25 fps, H.264 CRF 23;
audio 16 kHz mono AAC 128k. Box rescaled by height/720 when it does not fit our frame (as there).

Usage: python cut_vb2.py UTTS.csv TRACKS.npz RAW_DIR OUT_DIR TABLE_OUT.csv DATASET [--role eval] [--shard i/k]
       [--nproc 8]
UTTS.csv rows (uid, spk, lang, role, youtube_id, dur); RAW_DIR/<uid>.mp4 starts at the utterance start.
Writes OUT_DIR/<uid>.mp4, OUT_DIR/_cut_<i>of<k>.csv (uid, ok, error, w, h, box_scale, oob, face_w_med) and,
for clips that exist, TABLE_OUT.csv (uid, lang, dataset, cluster, path) for audit_judges.py. Resumable.
"""
import argparse, csv, os, subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ap = argparse.ArgumentParser()
for a in ("utts", "tracks", "raw", "out", "table", "dataset"):
    ap.add_argument(a)
ap.add_argument("--role", default="eval")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--nproc", type=int, default=8)
ap.add_argument("--ref_h", type=float, default=0, help="track coordinates are for this frame height (KMSAV 720): always rescale by h/ref_h")
A = ap.parse_args()
SEG, FPS = 5.2, 25
os.makedirs(A.out, exist_ok=True)
si, sk = (int(x) for x in A.shard.split("/"))
rows = [r for r in csv.DictReader(open(A.utts)) if A.role in ("all", r["role"]) and float(r["dur"]) >= SEG]
rows = sorted(rows, key=lambda r: r["uid"])[si::sk]
_z = np.load(A.tracks)   # read eagerly: a lazy NpzFile shared by worker processes corrupts reads
TR = {r["uid"]: _z[r["uid"]] for r in rows if r["uid"] in _z.files}


def square(t, b, l, r, h, w):            # identical to replication/mt_download.py
    t, b, l, r = max(t - .02, 0), min(b + .02, 1), max(l - .02, 0), min(r + .02, 1)
    t, b, l, r = round(t * h), round(b * h), round(l * w), round(r * w)
    side = max(b - t, r - l)
    cy, cx = (t + b) // 2, (l + r) // 2
    side = min(side, h, w)
    t = min(max(cy - side // 2, 0), h - side)
    l = min(max(cx - side // 2, 0), w - side)
    return side, t, l


def one(r):
    uid = r["uid"]; src = os.path.join(A.raw, uid + ".mp4"); dst = os.path.join(A.out, uid + ".mp4")
    if os.path.exists(dst) and os.path.getsize(dst) > 10_000:
        return dict(uid=uid, ok=1, error="exists")
    if not os.path.exists(src):
        return dict(uid=uid, ok=0, error="no raw clip")
    if uid not in TR:
        return dict(uid=uid, ok=0, error="no track")
    fr = TR[uid][: int(SEG * FPS)].astype(float)
    if len(fr) < int(SEG * FPS) - 2:
        return dict(uid=uid, ok=0, error="short track")
    x0, y0 = fr[:, 0].min(), fr[:, 1].min()
    x1, y1 = (fr[:, 0] + fr[:, 2]).max(), (fr[:, 1] + fr[:, 3]).max()
    q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip().split(",")
    if len(q) != 2 or not q[0].isdigit():
        return dict(uid=uid, ok=0, error="unreadable raw clip")
    w, h = int(q[0]), int(q[1])
    sc = h / A.ref_h if A.ref_h else 1.0 if (h >= 720 or (x1 <= w * 1.02 and y1 <= h * 1.02)) else h / 720
    x0, y0, x1, y1 = x0 * sc, y0 * sc, x1 * sc, y1 * sc
    oob = int(x1 > w * 1.02 or y1 > h * 1.02)
    side, t, l = square(y0 / h, y1 / h, x0 / w, x1 / w, h, w)
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-t", f"{SEG:.3f}",
                        "-vf", f"fps=25,crop={side}:{side}:{l}:{t},scale=512:512",
                        "-c:v", "libx264", "-crf", "23", "-preset", "fast", "-threads", "1",
                        "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "128k", dst], capture_output=True, text=True)
    if p.returncode or not os.path.exists(dst):
        if os.path.exists(dst):
            os.remove(dst)
        return dict(uid=uid, ok=0, error="ffmpeg: " + p.stderr.strip()[-100:].replace(",", ";"), w=w, h=h)
    return dict(uid=uid, ok=1, error="", w=w, h=h, box_scale=round(sc, 3), oob=oob,
                face_w_med=int(np.median(fr[:, 2]) * sc))


cols = ["uid", "ok", "error", "w", "h", "box_scale", "oob", "face_w_med"]
st = os.path.join(A.out, f"_cut_{si}of{sk}.csv")
with open(st, "w", newline="") as f, ProcessPoolExecutor(A.nproc) as ex:
    wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); wr.writeheader()
    for n, res in enumerate(ex.map(one, rows, chunksize=4)):
        wr.writerow(res)
        if n % 200 == 0:
            f.flush(); print(n, res["uid"], res["ok"], res["error"], flush=True)
by = {r["uid"]: r for r in rows}
ok = [x for x in csv.DictReader(open(st)) if x["ok"] == "1"]
new = not os.path.exists(A.table)
with open(A.table, "a", newline="") as f:
    wr = csv.writer(f)
    if new:
        wr.writerow(["uid", "lang", "dataset", "cluster", "path"])
    for x in ok:
        r = by[x["uid"]]
        wr.writerow([x["uid"], r["lang"], A.dataset, "vb_spk" + r["spk"], os.path.join(A.out, x["uid"] + ".mp4")])
print(f"{len(ok)} of {len(rows)} clips cut", flush=True)
