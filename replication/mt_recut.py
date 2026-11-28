"""Re-cut a subset of MultiTalk clips with an accurate cut, to test the audio/video zero point.

The original recipe (mt_download.py) used yt-dlp --download-sections with --force-keyframes-at-cuts.
Here the section is padded by PAD seconds on each side, downloaded without forced keyframes, and
trimmed with ffmpeg after decoding (-ss after -i, both streams cut by timestamp). The start times
of the raw video and audio streams are logged so the source of any skew can be seen.

Usage: python mt_recut.py SAMPLE_CSV CLIP_DIR [N_WORKERS]
Writes CLIP_DIR/<uid>.mp4 and CLIP_DIR/_recut.csv (uid, ok, v_start, a_start, out_v_start, out_a_start, error).
"""
import csv, os, shlex, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sample, out = Path(sys.argv[1]), Path(sys.argv[2])
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
out.mkdir(parents=True, exist_ok=True)
YTDLP = shlex.split(os.environ.get("YTDLP", "yt-dlp"))
PAD = 3.0
FMT = "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=720]+ba/b"


def square(t, b, l, r, h, w):
    t, b, l, r = max(t - .02, 0), min(b + .02, 1), max(l - .02, 0), min(r + .02, 1)
    t, b, l, r = round(t * h), round(b * h), round(l * w), round(r * w)
    side = max(b - t, r - l)
    cy, cx = (t + b) // 2, (l + r) // 2
    side = min(side, h, w)
    return side, min(max(cy - side // 2, 0), h - side), min(max(cx - side // 2, 0), w - side)


def start(path, kind):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", kind, "-show_entries", "stream=start_time",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    return o.splitlines()[0] if o else ""


def one(r):
    dst = out / f"{r['uid']}.mp4"
    s, e = float(r["start"]), float(r["end"])
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.mp4"
        s0 = max(s - PAD, 0.0)
        p = subprocess.run([*YTDLP, "-q", "--no-warnings", "-f", FMT, "--merge-output-format", "mp4",
                            "--download-sections", f"*{s0:.3f}-{e + PAD:.3f}",
                            "-o", str(raw), f"https://www.youtube.com/watch?v={r['youtube_id']}"],
                           capture_output=True, text=True, timeout=300)
        if not raw.exists():
            return [r["uid"], 0, "", "", "", "", (p.stderr.strip().splitlines() or ["no file"])[-1][:120]]
        vs, as_ = start(raw, "v:0"), start(raw, "a:0")
        q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(raw)], capture_output=True, text=True).stdout.strip().split(",")
        w, h = int(q[0]), int(q[1])
        side, t, l = square(float(r["top"]), float(r["bottom"]), float(r["left"]), float(r["right"]), h, w)
        # -ss after -i: decode, then cut by timestamp on both streams. Offset is measured from the
        # first timestamp of each stream, which is the section start s0 as yt-dlp wrote it.
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-ss", f"{s - s0:.3f}", "-t", f"{e - s:.3f}",
                            "-vf", f"fps=25,crop={side}:{side}:{l}:{t},scale=512:512",
                            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
                            "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "128k", str(dst)],
                           capture_output=True, text=True)
        if p.returncode or not dst.exists():
            dst.unlink(missing_ok=True)
            return [r["uid"], 0, vs, as_, "", "", "ffmpeg: " + p.stderr.strip()[-100:]]
        return [r["uid"], 1, vs, as_, start(dst, "v:0"), start(dst, "a:0"), ""]


def safe(r):
    try:
        return one(r)
    except Exception as ex:
        return [r["uid"], 0, "", "", "", "", f"{type(ex).__name__}: {ex}"[:120]]


rows = list(csv.DictReader(open(sample)))
st = out / "_recut.csv"
done = {x["uid"] for x in csv.DictReader(open(st)) if x["ok"] == "1"} if st.exists() else set()
todo = [r for r in rows if r["uid"] not in done]
print(len(rows), "clips,", len(todo), "to fetch", flush=True)
with open(st, "a", newline="") as f, ThreadPoolExecutor(workers) as ex:
    w = csv.writer(f)
    if not st.stat().st_size:
        w.writerow(["uid", "ok", "v_start", "a_start", "out_v_start", "out_a_start", "error"])
    for i, row in enumerate(ex.map(safe, todo), 1):
        w.writerow(row); f.flush()
        if i % 20 == 0:
            print(i, "fetched", flush=True)
