"""Download the pilot's VoxBlink2 utterances as raw clips (login node; research/langpilot/PREREG.md).

usage: python download.py UTTS_CSV RAW_DIR SHARD(i/k) [N_WORKERS]

One yt-dlp call per video fetches every selected utterance of that video as its own section
(--download-sections, re-encoded at the cut so the first frame is at the utterance start), from
the android client at <=720p (360p on the HPC login node). Clips land in RAW_DIR/<uid>.mp4 with
their audio; cropping happens later on a CPU node (prep.py). Status per utterance in
RAW_DIR/_status_<i>of<k>.csv (uid, ok, error, w, h). Resumable; stops with exit 3 after
STOP_AFTER consecutive rate-limit errors. Videos are visited in a seeded order, Japanese and
evaluation videos first, so a stop leaves the scarce language complete.
Env: YTDLP (binary), YT_ANDROID=1, YT_CLIENTS (comma list, default android), YTDLP_SLEEP_MIN/MAX (s, default 4/10), STOP_AFTER (5).
"""
import collections, csv, glob, os, random, shlex, shutil, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

utts_csv, raw = Path(sys.argv[1]), Path(sys.argv[2])
si, sk = (int(x) for x in sys.argv[3].split("/"))
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
raw.mkdir(parents=True, exist_ok=True)
YTDLP = shlex.split(os.environ.get("YTDLP", "yt-dlp"))
SMIN, SMAX = float(os.environ.get("YTDLP_SLEEP_MIN", "4")), float(os.environ.get("YTDLP_SLEEP_MAX", "10"))
STOP_AFTER = int(os.environ.get("STOP_AFTER", "5"))
RATE = ("sign in to confirm", "429", "too many requests", "rate-limit", "rate limit")
PERMANENT = ("private", "no longer available", "removed", "terminated", "unavailable", "copyright")
EXTRA = ["--extractor-args", "youtube:player_client=" + os.environ.get("YT_CLIENTS", "android")] if os.environ.get("YT_ANDROID") == "1" else []
FMT = "b[height<=720]/bv*[height<=720]+ba/b/bv*+ba"
STOP, lock, streak = threading.Event(), threading.Lock(), [0]
DEADLINE = time.time() + 60 * float(os.environ.get("MAX_MIN", "220"))   # stop cleanly before the login cap

rows = list(csv.DictReader(open(utts_csv)))
done = {}
for f in glob.glob(str(raw / "_status_*.csv")):
    for r in csv.DictReader(open(f)):
        if r["ok"] == "1" or any(k in r["error"].lower() for k in PERMANENT):
            done[r["uid"]] = r
vids = collections.defaultdict(list)
for r in rows:
    if r["uid"] not in done:
        vids[r["youtube_id"]].append(r)
prio = lambda v: 0 if any(r["lang"] != "en" or r["role"] == "eval" for r in vids[v]) else 1
order = sorted(vids); random.Random("langpilot-dl-0").shuffle(order)
order = sorted(order, key=prio)
order = [v for j, v in enumerate(order) if j % sk == si]
print(f"{len(rows)} utterances listed, {len(done)} settled, {sum(len(vids[v]) for v in order)} to fetch "
      f"from {len(order)} videos in shard {si}/{sk}", flush=True)


def probe(p):
    q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip().split(",")
    return (int(q[0]), int(q[1])) if len(q) == 2 and q[0].isdigit() else ("", "")


def one_video(v):
    if time.time() > DEADLINE:
        return []
    if STOP.is_set():
        return []
    rs = vids[v]
    time.sleep(random.uniform(SMIN, SMAX))
    with tempfile.TemporaryDirectory() as td:
        # one section per distinct start time (VoxBlink2 sometimes gives several utterances one start);
        # it runs to the longest of them, and every uid that shares it gets its own copy
        ends, exact = collections.defaultdict(float), {}
        for r in rs:
            s = round(float(r["start"]), 1)
            ends[s] = max(ends[s], float(r["start"]) + float(r["dur"])); exact[s] = float(r["start"])
        secs = []
        for s, e in sorted(ends.items()):
            secs += ["--download-sections", f"*{exact[s]:.3f}-{e + 0.2:.3f}"]
        p = subprocess.run([*YTDLP, *EXTRA, "-q", "--no-warnings", "-f", FMT, "--merge-output-format", "mp4",
                            *secs, "--force-keyframes-at-cuts", "-o", f"{td}/%(section_start)s.%(ext)s",
                            f"https://www.youtube.com/watch?v={v}"], capture_output=True, text=True, timeout=1800)
        got = {}
        for f in Path(td).glob("*.mp4"):
            try:
                got[round(float(f.stem), 1)] = f
            except ValueError:
                pass
        err = (p.stderr.strip().splitlines() or ["no file"])[-1][:160]
        res = []
        for r in rs:
            f = got.get(round(float(r["start"]), 1))
            if f is None:
                res.append((r["uid"], 0, err, "", ""))
                continue
            w, h = probe(f)
            shutil.copyfile(str(f), str(raw / f"{r['uid']}.mp4"))
            res.append((r["uid"], 1, "", w, h))
        return res


def safe(v):
    try:
        res = one_video(v)
    except Exception as e:
        res = [(r["uid"], 0, f"{type(e).__name__}: {e}"[:160], "", "") for r in vids[v]]
    with lock:
        if res and all(x[1] == 0 for x in res) and any(k in str(res[0][2]).lower() for k in RATE):
            streak[0] += 1
            if streak[0] >= STOP_AFTER:
                STOP.set()
        elif any(x[1] == 1 for x in res):
            streak[0] = 0
    return res


st = raw / f"_status_{si}of{sk}.csv"
new = not st.exists()
t0, n = time.time(), 0
with open(st, "a", newline="") as f, ThreadPoolExecutor(workers) as ex:
    wr = csv.writer(f)
    if new:
        wr.writerow(["uid", "ok", "error", "w", "h"])
    for i, res in enumerate(ex.map(safe, order), 1):
        for x in res:
            wr.writerow(x); n += x[1]
        f.flush()
        if i % 25 == 0:
            print(f"{i} videos, {n} clips ok, {(time.time() - t0) / i:.1f} s/video", flush=True)
if STOP.is_set():
    print("STOPPED on rate limiting; rerun to resume", flush=True)
    sys.exit(3)
