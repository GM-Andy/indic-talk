"""Select TalkVid clips by language and download only those seconds from YouTube.

TalkVid (CC BY-NC 4.0) publishes YouTube links with start and end times, not the videos.
Default selection: every Hindi clip, plus category-matched English clips (same number per
"Video Category"), plus a sample of other non-English languages as a control.

Writes <dest>/<language>/<clip_id>.mp4 and a manifest. Resumable: existing files are skipped.
Pass --cookies only with a cookies file kept on the HPC (never in the repo).
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipaudit import media  # noqa: E402

FIELDS = ["clip_id", "language", "video", "start", "duration", "speaker", "source", "category",
          "youtube_id", "face_res", "dover"]


def select(clips, hindi_cap_per_speaker, en_cap_per_speaker, other_langs, other_n, seed):
    rnd = random.Random(seed)
    by_lang = defaultdict(list)
    for c in clips:
        by_lang[c["info"].get("Language")].append(c)

    def cap(rows, k):
        per, out = Counter(), []
        for r in sorted(rows, key=lambda r: rnd.random()):
            pid = r["info"]["Person ID"]
            if per[pid] < k:
                per[pid] += 1
                out.append(r)
        return out

    hindi = cap(by_lang["Hindi"], hindi_cap_per_speaker)
    want = Counter(c["info"].get("Video Category") for c in hindi)
    en_by_cat = defaultdict(list)
    for c in cap(by_lang["English"], en_cap_per_speaker):
        en_by_cat[c["info"].get("Video Category")].append(c)
    english = []
    for cat, n in want.items():
        pool = en_by_cat.get(cat, [])
        english += pool[:n]
        if len(pool) < n:  # top up from any category so the total matches
            english += [c for c in en_by_cat["Personal Experience"][n:] if c not in english][:n - len(pool)]
    others = []
    for lang in other_langs:
        others += cap(by_lang[lang], en_cap_per_speaker)[:other_n]
    # interleave Hindi and English so a partial download (--limit) is still balanced
    paired = [c for pair in zip(hindi, english) for c in pair]
    paired += hindi[len(english):] + english[len(hindi):]
    return paired + others


def row_for(c, dest, max_dur):
    info = c["info"]
    lang = info["Language"]
    yid = info["Video Link"].split("v=")[-1][:11]
    start = float(c["start-time"]) + 0.2
    dur = min(max_dur, float(c["end-time"]) - start - 0.2)
    return {"clip_id": c["id"], "language": lang, "video": os.path.join(dest, lang, c["id"] + ".mp4"),
            "start": "", "duration": "", "speaker": info["Person ID"], "source": "talkvid_youtube",
            "category": info.get("Video Category", ""), "youtube_id": yid,
            "face_res": c.get("head_detail", {}).get("scores", {}).get("avg_resolution", ""),
            "dover": c.get("dover_scores", "")}, yid, start, dur


def download(yid, start, dur, out, cookies):
    cmd = ["yt-dlp", "-q", "--no-warnings", "--no-playlist",
           "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b",
           "--download-sections", f"*{start:.2f}-{start + dur:.2f}", "--force-keyframes-at-cuts",
           "--merge-output-format", "mp4", "-o", out + ".part.%(ext)s", f"https://www.youtube.com/watch?v={yid}"]
    cmd[1:1] = ["--ffmpeg-location", media.ffmpeg_exe()]
    if cookies:
        cmd[1:1] = ["--cookies", cookies]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    part = out + ".part.mp4"
    if r.returncode == 0 and os.path.exists(part):
        os.replace(part, out)
        return None
    return (r.stderr or r.stdout).strip().splitlines()[-1:] or ["unknown error"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips-json", required=True, help="TalkVid data/filtered_video_clips.json")
    p.add_argument("--dest", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--max-dur", type=float, default=10.0)
    p.add_argument("--hindi-cap", type=int, default=20, help="max clips per Hindi speaker")
    p.add_argument("--en-cap", type=int, default=10, help="max clips per speaker, other languages")
    p.add_argument("--other-langs", default="Spanish,Japanese,Korean,Chinese")
    p.add_argument("--other-n", type=int, default=400)
    p.add_argument("--limit", type=int, default=0, help="stop after this many new downloads (0 = no limit)")
    p.add_argument("--sleep", type=float, default=2.0)
    p.add_argument("--cookies", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--select-only", action="store_true")
    args = p.parse_args()

    clips = json.load(open(args.clips_json))
    chosen = select(clips, args.hindi_cap, args.en_cap,
                    [x for x in args.other_langs.split(",") if x], args.other_n, args.seed)
    print("selected:", dict(Counter(c["info"]["Language"] for c in chosen)), flush=True)

    rows, new, failed = [], 0, Counter()
    log = open(args.manifest + ".download_log.jsonl", "a")
    for c in chosen:
        r, yid, start, dur = row_for(c, args.dest, args.max_dur)
        if dur < 3:
            continue
        if not os.path.exists(r["video"]) and not args.select_only:
            if args.limit and new >= args.limit:
                break
            os.makedirs(os.path.dirname(r["video"]), exist_ok=True)
            try:
                err = download(yid, start, dur, r["video"], args.cookies)
            except subprocess.TimeoutExpired:
                err = ["timeout"]
            new += 1
            log.write(json.dumps({"clip_id": r["clip_id"], "ok": err is None, "error": err}) + "\n")
            log.flush()
            if err:
                failed[str(err)[:80]] += 1
            time.sleep(args.sleep)
        if os.path.exists(r["video"]) or args.select_only:
            rows.append(r)
    with open(args.manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"manifest rows: {len(rows)}; new downloads tried: {new}; failures: {dict(failed.most_common(5))}")


if __name__ == "__main__":
    main()
