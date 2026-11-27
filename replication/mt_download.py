"""Download and crop MultiTalk candidates exactly as MultiTalk's download_and_process.py:
bbox expanded by 0.02, made square, cropped, scaled to 512x512, 25 fps. Audio 16 kHz mono.

Usage: python mt_download.py SAMPLE_CSV CLIP_DIR [N_WORKERS]
Writes CLIP_DIR/<uid>.mp4 and CLIP_DIR/_status.csv (uid, ok, error). Resumable.
Clips and source video are never committed (CLAUDE.md).
"""
import csv, os, shlex, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sample, out = Path(sys.argv[1]), Path(sys.argv[2])
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
out.mkdir(parents=True, exist_ok=True)
YTDLP = shlex.split(os.environ.get("YTDLP", "yt-dlp"))
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
LOC = ["--ffmpeg-location", FFMPEG] if "FFMPEG" in os.environ else []
FMT = "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=720]+ba/b"


def square(t, b, l, r, h, w):
    t, b, l, r = max(t - .02, 0), min(b + .02, 1), max(l - .02, 0), min(r + .02, 1)
    t, b, l, r = round(t * h), round(b * h), round(l * w), round(r * w)
    side = max(b - t, r - l)
    cy, cx = (t + b) // 2, (l + r) // 2
    side = min(side, h, w)
    t = min(max(cy - side // 2, 0), h - side)
    l = min(max(cx - side // 2, 0), w - side)
    return side, t, l


def one(r):
    dst = out / f"{r['uid']}.mp4"
    if dst.exists() and dst.stat().st_size > 10_000:
        return r["uid"], 1, ""
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.mp4"
        s, e = float(r["start"]), float(r["end"])
        p = subprocess.run([*YTDLP, *LOC, "-q", "--no-warnings", "-f", FMT, "--merge-output-format", "mp4",
                            "--download-sections", f"*{s:.3f}-{e + 1:.3f}", "--force-keyframes-at-cuts",
                            "-o", str(raw), f"https://www.youtube.com/watch?v={r['youtube_id']}"],
                           capture_output=True, text=True, timeout=300)
        if not raw.exists():
            return r["uid"], 0, (p.stderr.strip().splitlines() or ["no file"])[-1][:160]
        q = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(raw)],
                           capture_output=True, text=True).stdout.strip().split(",")
        w, h = int(q[0]), int(q[1])
        side, t, l = square(float(r["top"]), float(r["bottom"]), float(r["left"]), float(r["right"]), h, w)
        p = subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", str(raw), "-t", f"{e - s:.3f}",
                            "-vf", f"fps=25,crop={side}:{side}:{l}:{t},scale=512:512",
                            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
                            "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "128k", str(dst)],
                           capture_output=True, text=True)
        if p.returncode or not dst.exists():
            dst.unlink(missing_ok=True)
            return r["uid"], 0, ("ffmpeg: " + p.stderr.strip()[-150:])
    return r["uid"], 1, ""


def _safe(r):
    try:
        return one(r)
    except Exception as e:
        return r["uid"], 0, f"{type(e).__name__}: {e}"[:160]


rows = list(csv.DictReader(open(sample)))
status = out / "_status.csv"
done = {}
if status.exists():
    done = {x["uid"]: x for x in csv.DictReader(open(status))}
todo = [r for r in rows if r["uid"] not in done or done[r["uid"]]["ok"] != "1"]
print(f"{len(rows)} candidates, {len(todo)} to fetch", flush=True)
with open(status, "a", newline="") as f, ThreadPoolExecutor(workers) as ex:
    w = csv.writer(f)
    if not done:
        w.writerow(["uid", "ok", "error"])
    for i, (uid, ok, err) in enumerate(ex.map(lambda r: _safe(r), todo), 1):
        w.writerow([uid, ok, err]); f.flush()
        if i % 50 == 0:
            print(i, "fetched", flush=True)
