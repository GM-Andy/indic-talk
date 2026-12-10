"""TEDx stage talks as a second, non-vlog source for the judge audit (login node, yt-dlp).

Modes
  list  OUT.csv                     flat list of the TEDx Talks channel: youtube_id, duration, script
                                    (script of the title: kana, hangul, han, deva, latin, other). No titles kept.
  probe LIST.csv OUT.csv SHARD N    per video (seeded sample of N per script, all of kana/hangul/han/deva up to N):
                                    yt_language, the language of YouTube's own speech-recognition track
                                    ("<lang>-orig" automatic caption), manual subtitle languages, upload date,
                                    duration, max height. Resumable.
  caps  PROBE.csv OUTDIR SHARD LANGS K  download the original-language automatic captions (json3) for up to K
                                    talks per language, for segment times.
Env: YTDLP (path), MAX_MIN (deadline, default 220), SLEEP (seconds between requests, default 1.5).
"""
import csv, json, os, random, shlex, subprocess, sys, time, unicodedata

YTDLP = shlex.split(os.environ.get("YTDLP", "yt-dlp"))
DEADLINE = time.time() + 60 * float(os.environ.get("MAX_MIN", "220"))
SLEEP = float(os.environ.get("SLEEP", "1.5"))
CHANNEL = "https://www.youtube.com/channel/UCsT0YIqwnpJCM-mx7-gSA4Q/videos"


def script_of(title):
    c = {"kana": 0, "hangul": 0, "han": 0, "deva": 0, "latin": 0, "other": 0}
    for ch in title:
        if not ch.isalpha():
            continue
        n = unicodedata.name(ch, "")
        if "HIRAGANA" in n or "KATAKANA" in n:
            c["kana"] += 1
        elif "HANGUL" in n:
            c["hangul"] += 1
        elif "CJK" in n:
            c["han"] += 1
        elif "DEVANAGARI" in n:
            c["deva"] += 1
        elif "LATIN" in n:
            c["latin"] += 1
        else:
            c["other"] += 1
    if c["kana"]:
        return "kana"
    for k in ("hangul", "deva", "han"):
        if c[k] >= 2:
            return k
    return max(c, key=c.get) if any(c.values()) else "other"


def ytj(args, timeout=180):
    p = subprocess.run([*YTDLP, *args], capture_output=True, text=True, timeout=timeout)
    return p


def mode_list(out):
    """Streams the flat listing line by line (a JSON dump of ~200k entries only lands at the very end)."""
    w = csv.writer(open(out, "w", newline=""))
    w.writerow(["youtube_id", "duration", "script"])
    p = subprocess.Popen([*YTDLP, "--flat-playlist", "-q", "--no-warnings", "--print", "%(id)s\t%(duration)s\t%(title)s",
                          CHANNEL], stdout=subprocess.PIPE, text=True)
    n = 0
    for line in p.stdout:
        vid, dur, title = (line.rstrip("\n").split("\t", 2) + ["", ""])[:3]
        w.writerow([vid, "" if dur in ("NA", "None") else dur, script_of(title)]); n += 1
        if time.time() > DEADLINE:
            p.kill(); break
    print(n, "videos listed", flush=True)


def mode_probe(lst, out, shard, n):
    si, sk = (int(x) for x in shard.split("/"))
    rows = [r for r in csv.DictReader(open(lst)) if r["duration"] and 240 <= float(r["duration"]) <= 3600]
    by = {}
    for r in rows:
        by.setdefault(r["script"], []).append(r["youtube_id"])
    todo = []
    for s, v in sorted(by.items()):
        v = sorted(v); random.Random("tedx-" + s).shuffle(v)
        todo += [(s, x) for x in v[:n]]
    todo = todo[si::sk]
    done = {r["youtube_id"] for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    cols = ["youtube_id", "script", "yt_language", "asr_lang", "manual_subs", "upload_date", "duration",
            "max_height", "channel_id", "error"]
    f = open(out, "a", newline=""); w = csv.DictWriter(f, fieldnames=cols)
    if not done:
        w.writeheader()
    print(len(todo), "to probe,", len(done), "done", flush=True)
    fails = 0
    for s, vid in todo:
        if vid in done:
            continue
        if time.time() > DEADLINE or fails >= 25:
            print("stopping: deadline or 25 failures in a row", flush=True); break
        row = dict(youtube_id=vid, script=s)
        try:
            p = ytj(["-J", "--skip-download", "-q", "--no-warnings", "--no-playlist",
                     f"https://www.youtube.com/watch?v={vid}"])
            j = json.loads(p.stdout) if p.stdout.strip() else None
            if j is None:
                raise RuntimeError((p.stderr.strip().splitlines() or ["no output"])[-1][:90])
            ac = j.get("automatic_captions") or {}
            orig = [k[:-5] for k in ac if k.endswith("-orig")]
            hs = [fm.get("height") or 0 for fm in j.get("formats") or [] if fm.get("vcodec") not in (None, "none")]
            row.update(yt_language=j.get("language"), asr_lang=";".join(orig),
                       manual_subs=";".join(sorted((j.get("subtitles") or {}).keys()))[:200],
                       upload_date=j.get("upload_date"), duration=j.get("duration"),
                       max_height=max(hs) if hs else "", channel_id=j.get("channel_id"), error="")
            fails = 0
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)[:90]; fails += 1
        w.writerow(row); f.flush()
        time.sleep(SLEEP)


def mode_caps(probe, outdir, shard, langs, k):
    si, sk = (int(x) for x in shard.split("/"))
    os.makedirs(outdir, exist_ok=True)
    rows = [r for r in csv.DictReader(open(probe)) if not r["error"] and r["asr_lang"]]
    todo = []
    for lang in langs.split(","):
        v = sorted(r["youtube_id"] for r in rows if r["asr_lang"].split(";")[0].split("-")[0] == lang)
        random.Random("tedx-caps-" + lang).shuffle(v)
        todo += [(lang, x) for x in v[:int(k)]]
    todo = todo[si::sk]
    print(len(todo), "caption files to fetch", flush=True)
    for lang, vid in todo:
        if time.time() > DEADLINE:
            print("stopping: deadline", flush=True); break
        if any(fn.startswith(vid + ".") for fn in os.listdir(outdir)):
            continue
        p = ytj(["--skip-download", "-q", "--no-warnings", "--write-auto-subs", "--sub-format", "json3",
                 "--sub-langs", f"{lang}-orig,{lang}", "-o", f"{outdir}/%(id)s.%(ext)s",
                 f"https://www.youtube.com/watch?v={vid}"])
        if p.returncode:
            print(vid, (p.stderr.strip().splitlines() or ["?"])[-1][:90], flush=True)
        time.sleep(SLEEP)


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "list":
        mode_list(sys.argv[2])
    elif m == "probe":
        mode_probe(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    elif m == "caps":
        mode_caps(*sys.argv[2:7])
