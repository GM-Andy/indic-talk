"""YouTube metadata for one video per speaker (login node): channel, category, upload date, length.

Usage: python yt_meta.py OUT.csv SHARD(i/k) SPEC [SPEC ...]
SPEC = name:path.csv[:role]  CSV with columns spk (or cluster) and youtube_id (or a uid that embeds it:
MultiTalk uids mt_<lang>_<id>_<n>). Keeps one video per (name, speaker), seeded. Writes rows
(set, lang, spk, youtube_id, channel_id, channel_followers, category, upload_date, duration, yt_language,
was_live, error). Resumable. No titles or descriptions are stored.
"""
import csv, json, os, random, re, shlex, subprocess, sys, time

out, shard = sys.argv[1], sys.argv[2]
si, sk = (int(x) for x in shard.split("/"))
YTDLP = shlex.split(os.environ.get("YTDLP", "yt-dlp"))
DEADLINE = time.time() + 60 * float(os.environ.get("MAX_MIN", "220"))
todo = []
for spec in sys.argv[3:]:
    name, path, *role = spec.split(":")
    seen = {}
    rows = list(csv.DictReader(open(path)))
    random.Random(0).shuffle(rows)
    for r in rows:
        if role and r.get("role") != role[0]:
            continue
        spk = r.get("spk") or r.get("cluster") or r.get("speaker_id")
        vid = r.get("youtube_id")
        if not vid:
            m = re.match(r"mt_[a-z]+_(.+)_\d+$", r["uid"])
            vid = m.group(1) if m else None
        if vid and spk not in seen:
            seen[spk] = (name, r["lang"], spk, vid)
    todo += sorted(seen.values())
todo = todo[si::sk]
done = set()
if os.path.exists(out):
    done = {(r["set"], r["spk"]) for r in csv.DictReader(open(out))}
cols = ["set", "lang", "spk", "youtube_id", "channel_id", "channel_followers", "category", "upload_date",
        "duration", "yt_language", "was_live", "error"]
f = open(out, "a", newline="")
w = csv.DictWriter(f, fieldnames=cols)
if not done:
    w.writeheader()
print(len(todo), "videos,", len(done), "done", flush=True)
fails = 0
for n, (name, lang, spk, vid) in enumerate(todo):
    if (name, spk) in done:
        continue
    if time.time() > DEADLINE or fails >= 25:
        print("stopping: deadline or 25 failures in a row", flush=True); break
    row = dict(set=name, lang=lang, spk=spk, youtube_id=vid)
    try:
        p = subprocess.run([*YTDLP, "-J", "--skip-download", "-q", "--no-warnings", "--no-playlist",
                            f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True, timeout=120)
        j = json.loads(p.stdout) if p.stdout.strip() else None
        if j is None:
            raise RuntimeError((p.stderr.strip().splitlines() or ["no output"])[-1][:90])
        row.update(channel_id=j.get("channel_id"), channel_followers=j.get("channel_follower_count"),
                   category=";".join(j.get("categories") or []), upload_date=j.get("upload_date"),
                   duration=j.get("duration"), yt_language=j.get("language"), was_live=j.get("was_live"), error="")
        fails = 0
    except Exception as e:  # noqa: BLE001
        row["error"] = str(e).replace("\n", " ")[:90]
        perm = any(s in row["error"].lower() for s in ("private", "unavailable", "removed", "terminated", "copyright"))
        fails = 0 if perm else fails + 1
    w.writerow(row); f.flush()
    if n % 50 == 0:
        print(n, name, lang, row.get("category"), row["error"][:60], flush=True)
    time.sleep(random.uniform(float(os.environ.get("SLEEP_MIN", "1")), float(os.environ.get("SLEEP_MAX", "3"))))
print("done", flush=True)
