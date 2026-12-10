"""Audit clip windows for TEDx talks from YouTube's original-language speech-recognition captions (json3).

A window is 5.4 s of continuous speech: word onsets with no silence gap over 0.6 s from 0.2 s before the window
to its end, at least 30 s into the talk (skips intros), not in the last 15 s. Two windows per talk, one per half,
seeded. One talk = one speaker cluster (TEDx talks have one speaker).
Usage: python tedx_segments.py PROBE.csv CAPS_DIR OUT_utts.csv
Writes rows uid, youtube_id, start, dur, lang, role, spk.
"""
import csv, json, os, random, sys

probe, caps, out = sys.argv[1:4]
lang_of = {}
for r in csv.DictReader(open(probe)):
    if not r["error"] and r["asr_lang"]:
        lang_of[r["youtube_id"]] = r["asr_lang"].split(";")[0].split("-")[0]
rows = []
for fn in sorted(os.listdir(caps)):
    if not fn.endswith(".json3"):
        continue
    vid = fn.split(".")[0]
    try:
        j = json.load(open(os.path.join(caps, fn)))
    except Exception:  # noqa: BLE001
        continue
    t = []
    for e in j.get("events", []):
        for s in e.get("segs") or []:
            if s.get("utf8", "").strip():
                t.append((e.get("tStartMs", 0) + s.get("tOffsetMs", 0)) / 1000)
    t = sorted(t)
    if len(t) < 50:
        continue
    end = t[-1]
    ok = []
    for i, s0 in enumerate(t):
        if s0 < 30 or s0 + 5.6 > end - 15:
            continue
        k = i
        while k + 1 < len(t) and t[k + 1] <= s0 + 5.4:
            k += 1
        if k + 1 >= len(t) or t[k + 1] - t[k] > 0.6:   # speech must continue past the window end
            continue
        if any(t[m + 1] - t[m] > 0.6 for m in range(i, k)) or (i and s0 - t[i - 1] > 0.6):
            continue
        ok.append(s0 - 0.2)
    if len(ok) < 2:
        continue
    mid = (ok[0] + ok[-1]) / 2
    rng = random.Random("tedx-seg-" + vid)
    for half, c in (("a", [x for x in ok if x < mid]), ("b", [x for x in ok if x >= mid])):
        if c:
            rows.append(dict(uid=f"tx_{lang_of.get(vid, 'xx')}_{vid}_{half}", youtube_id=vid,
                             start=round(rng.choice(c), 3), dur=5.4, lang=lang_of.get(vid, "xx"), role="eval", spk=vid))
w = csv.DictWriter(open(out, "w", newline=""), fieldnames=["uid", "youtube_id", "start", "dur", "lang", "role", "spk"])
w.writeheader(); w.writerows(rows)
print(len(rows), "windows from", len({r["spk"] for r in rows}), "talks")
