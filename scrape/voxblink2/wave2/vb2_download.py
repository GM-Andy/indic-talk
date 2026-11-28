"""(Wave 2 copy of the bilingual downloader: random 6 to 15 s sleeps, stop on rate limiting. See PREREG_WAVE2.md.)
Step 3: download and crop VoxBlink2 sample clips with the MultiTalk recipe
(replication/mt_download.py): face box expanded by 0.02 of the frame, made square, cropped,
scaled to 512x512, 25 fps, H.264 CRF 23; audio 16 kHz mono AAC.

Usage: python vb2_download.py SAMPLE_CSV CLIP_DIR [N_WORKERS] [LANGS] [MAX_SPK_RANK]
The box is VoxBlink2's per-frame track union (pixels of its <=720p download). We fetch the
same <=720p stream; if our frame size differs from the box frame, the box is rescaled by
the height ratio assuming 720p (recorded in box_scale). Writes CLIP_DIR/<uid>.mp4 and
CLIP_DIR/_status.csv (uid, ok, error, w, h, box_scale, oob). Resumable. Never commit clips.
Env: YTDLP_COOKIES (cookies.txt path, read from the environment only; used by the web client),
YTDLP_SLEEP_MIN / YTDLP_SLEEP_MAX (random sleep per request per worker, default 6 to 15 s),
STOP_AFTER (consecutive rate-limit errors before the run stops with exit 3, default 5).
"""
import csv, os, random, shlex, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sample, out = Path(sys.argv[1]), Path(sys.argv[2])
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
langs = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else None
max_rank = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
out.mkdir(parents=True, exist_ok=True)
YTDLP = shlex.split(os.environ.get("YTDLP", "yt-dlp"))
COOK = os.environ.get("YTDLP_COOKIES")
SLEEP_MIN = float(os.environ.get("YTDLP_SLEEP_MIN", "6"))
SLEEP_MAX = float(os.environ.get("YTDLP_SLEEP_MAX", "15"))
STOP_AFTER = int(os.environ.get("STOP_AFTER", "5"))   # consecutive rate-limit errors before stopping
RATE_MARKERS = ("sign in to confirm", "429", "too many requests", "rate-limit", "rate limit")
STOP = threading.Event()
_streak = [0]
_lock = threading.Lock()
EXTRA = (["--cookies", COOK] if COOK else []) + ["--js-runtimes", "node", "--remote-components", "ejs:github"]
if os.environ.get("YT_ANDROID") == "1":          # HPC login node: the android client works there (hpc_next/01_download.sh)
    EXTRA = ["--extractor-args", "youtube:player_client=android"]   # android client ignores cookies; worked on HPC without them
FMT = "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=720]+ba/b"
if os.environ.get("YT_ANDROID") == "1":
    FMT = "b[height<=720]/b"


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
    dst = out / f"{r['uid']}.mp4"
    if dst.exists() and dst.stat().st_size > 10_000:
        return r["uid"], 1, "", "", "", "", ""
    if STOP.is_set():
        return None
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.mp4"
        s, e = float(r["start"]), float(r["end"])
        p = subprocess.run([*YTDLP, *EXTRA, "-q", "--no-warnings", "-f", FMT, "--merge-output-format", "mp4",
                            "--download-sections", f"*{s:.3f}-{e + 1:.3f}", "--force-keyframes-at-cuts",
                            "-o", str(raw), f"https://www.youtube.com/watch?v={r['youtube_id']}"],
                           capture_output=True, text=True, timeout=300)
        if not raw.exists():
            return r["uid"], 0, (p.stderr.strip().splitlines() or ["no file"])[-1][:160], "", "", "", ""
        q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", str(raw)],
                           capture_output=True, text=True).stdout.strip().split(",")
        w, h = int(q[0]), int(q[1])
        x0, y0, x1, y1 = (float(r[k]) for k in ("x0", "y0", "x1", "y1"))
        # VoxBlink2 boxes live in its own <=720p frame; rescale if our stream is smaller.
        sc = 1.0 if (h >= 720 or (x1 <= w * 1.02 and y1 <= h * 1.02)) else h / 720
        x0, y0, x1, y1 = x0 * sc, y0 * sc, x1 * sc, y1 * sc
        oob = int(x1 > w * 1.02 or y1 > h * 1.02)
        side, t, l = square(y0 / h, y1 / h, x0 / w, x1 / w, h, w)
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-t", f"{e - s:.3f}",
                            "-vf", f"fps=25,crop={side}:{side}:{l}:{t},scale=512:512",
                            "-c:v", "libx264", "-crf", "23", "-preset", "fast",
                            "-ac", "1", "-ar", "16000", "-c:a", "aac", "-b:a", "128k", str(dst)],
                           capture_output=True, text=True)
        if p.returncode or not dst.exists():
            dst.unlink(missing_ok=True)
            return r["uid"], 0, ("ffmpeg: " + p.stderr.strip()[-150:]), w, h, sc, oob
    return r["uid"], 1, "", w, h, round(sc, 3), oob


def _safe(r):
    try:
        res = one(r)
    except Exception as e:
        res = r["uid"], 0, f"{type(e).__name__}: {e}"[:160], "", "", "", ""
    if res is None:
        return None
    with _lock:
        if res[1] == 0 and any(k in str(res[2]).lower() for k in RATE_MARKERS):
            _streak[0] += 1
            if _streak[0] >= STOP_AFTER:
                STOP.set()
        elif res[1] == 1:
            _streak[0] = 0
    return res


rows = [r for r in csv.DictReader(open(sample))
        if (langs is None or r["lang"] in langs) and int(r["spk_rank"]) < max_rank]
status = out / "_status.csv"
done = {}
if status.exists():
    done = {x["uid"]: x for x in csv.DictReader(open(status))}
PERMANENT = ("private", "no longer available", "removed", "terminated")   # do not retry these
todo = [r for r in rows if r["uid"] not in done or (done[r["uid"]]["ok"] != "1" and not any(
    k in done[r["uid"]]["error"] for k in PERMANENT))]
print(f"{len(rows)} candidates, {len(todo)} to fetch", flush=True)
t0 = time.time()
with open(status, "a", newline="") as f, ThreadPoolExecutor(workers) as ex:
    wr = csv.writer(f)
    if not done:
        wr.writerow(["uid", "ok", "error", "w", "h", "box_scale", "oob"])
    for i, res in enumerate(ex.map(_safe, todo), 1):
        if res is None:
            continue
        wr.writerow(res); f.flush()
        if i % 50 == 0:
            print(i, "fetched", f"{(time.time() - t0) / i:.1f} s/clip", flush=True)
if STOP.is_set():
    print(f"STOPPED: {STOP_AFTER} consecutive rate-limit errors; resume later (the run is resumable)", flush=True)
    sys.exit(3)
