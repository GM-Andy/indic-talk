"""Draw the MultiTalk replication sample (PREREG_REPLICATION.md, section 3).

Usage: python mt_sample.py ANNOTATION_DIR OUT_CSV
Per language: clips >= 5.4 s, source videos shuffled with seed 0, then round robin over
videos (first one clip per video, then a second, ...). Candidates are taken in that
order up to 1.3 x N so download failures can be replaced in a fixed, prespecified order.
"""
import csv, json, random, sys
from collections import defaultdict
from pathlib import Path

TIER1 = {"english": "en", "japanese": "ja", "mandarin": "zh", "hindi": "hi"}
TIER2 = {"arabic": "ar", "catalan": "ca", "croatian": "hr", "czech": "cs", "dutch": "nl",
         "french": "fr", "german": "de", "greek": "el", "italian": "it", "polish": "pl",
         "portuguese": "pt", "russian": "ru", "spanish": "es", "thai": "th", "turkish": "tr",
         "ukrainian": "uk"}
N = {**{k: 150 for k in TIER1}, **{k: 50 for k in TIER2}}
MIN_DUR, SEG = 5.4, 5.2

ann, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for name, code in {**TIER1, **TIER2}.items():
    d = json.loads((ann / f"{name}.json").read_text())
    by_vid = defaultdict(list)
    for k in sorted(d):
        v = d[k]
        s, e = float(v["duration"]["start_sec"]), float(v["duration"]["end_sec"])
        if e - s >= MIN_DUR:
            by_vid[v["youtube_id"]].append((k, v, s))
    rng = random.Random(f"multitalk-{name}-0")
    vids = sorted(by_vid)
    rng.shuffle(vids)
    for vid in vids:
        rng.shuffle(by_vid[vid])
    order, depth = [], 0
    while len(order) < int(1.3 * N[name]) and any(len(by_vid[v]) > depth for v in vids):
        order += [by_vid[v][depth] for v in vids if len(by_vid[v]) > depth]
        depth += 1
    for rank, (k, v, s) in enumerate(order[: int(1.3 * N[name])]):
        b = v["bbox"]
        rows.append(dict(uid=f"mt_{code}_{k}", lang=code, tier=1 if name in TIER1 else 2,
                         rank=rank, n_target=N[name], youtube_id=v["youtube_id"],
                         start=round(s, 3), end=round(s + SEG, 3),
                         top=b["top"], bottom=b["bottom"], left=b["left"], right=b["right"],
                         n_words=len(v["transcript"].split())))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print("candidates:", len(rows))
