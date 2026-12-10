"""Audit clip windows for TEDx talks from caption timing (json3: YouTube speech recognition or the uploader's subtitles).

Speech intervals are the caption events that carry text, [start, start + duration]. A window is 5.4 s that the union
of intervals covers from 0.2 s before it to 0.2 s after it, with no hole over 0.6 s, at least 30 s into the talk and
not in its last 15 s. Two windows per talk, one per half of the eligible range, seeded. One talk = one speaker cluster.
Usage: python tedx_segments.py TALKS.csv CAPS_DIR OUT_utts.csv     (TALKS.csv: youtube_id, lang, kind)
Writes rows uid, youtube_id, start, dur, lang, role, spk.
"""
import csv, json, os, random, sys

talks, caps, out = sys.argv[1:4]
lang_of = {r["youtube_id"]: r["lang"] for r in csv.DictReader(open(talks))}
files = {}
for fn in os.listdir(caps):
    if fn.endswith(".json3"):
        files.setdefault(fn.split(".")[0], fn)
rows, n_t = [], 0
for vid, fn in sorted(files.items()):
    if vid not in lang_of:
        continue
    try:
        ev = json.load(open(os.path.join(caps, fn))).get("events", [])
    except Exception:  # noqa: BLE001
        continue
    iv = sorted((e["tStartMs"] / 1000, (e["tStartMs"] + e.get("dDurationMs", 0)) / 1000) for e in ev
                if "tStartMs" in e and any(s.get("utf8", "").strip() for s in e.get("segs") or []))
    merged = []
    for a, b in iv:                       # union, bridging holes of at most 0.6 s
        if merged and a - merged[-1][1] <= 0.6:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:
        continue
    end = merged[-1][1]
    cand = []
    for a, b in merged:
        s = max(a + 0.2, 30.0)
        while s + 5.6 <= min(b, end - 15):
            cand.append(round(s, 2)); s += 1.0
    if len(cand) < 2:
        continue
    n_t += 1
    mid = (cand[0] + cand[-1]) / 2
    rng = random.Random("tedx-seg-" + vid)
    L = lang_of[vid]
    for half, c in (("a", [x for x in cand if x < mid]), ("b", [x for x in cand if x >= mid])):
        if c:
            rows.append(dict(uid=f"tx_{L}_{vid}_{half}", youtube_id=vid, start=rng.choice(c), dur=5.4,
                             lang=L, role="eval", spk=vid))
w = csv.DictWriter(open(out, "w", newline=""), fieldnames=["uid", "youtube_id", "start", "dur", "lang", "role", "spk"])
w.writeheader(); w.writerows(rows)
print(len(rows), "windows from", n_t, "talks")
