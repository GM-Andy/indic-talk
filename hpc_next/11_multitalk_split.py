"""MultiTalk sampling for the replication test set and the judge fine-tune set (21 Nov 2026).

Feedback from the 17 Nov review, addressed here:
  * "identical number of samples from both datasets": the test set takes N_TEST clips per
    language (default 127, the TalkVid count per language), so TalkVid and MultiTalk
    contribute the same N per language. 05_analyse then balances post-QC counts.
  * "find models trained on Japanese": no public sync judge trained on Japanese exists,
    so we fine-tune StableSyncNet on Japanese and, as the control, on the same number of
    English clips. This script writes that training table too.

Split is by YouTube video (a proxy for speaker): a video is either test or train, never
both. Videos are assigned by a stable hash, half to each side. Test clips are taken one
per video in round-robin order, so the test set has as many speakers as possible.
Test segments must be at least MIN_SEC seconds (Synchformer needs a 4.8 s window);
training segments at least MIN_TRAIN seconds (StableSyncNet samples 16 frames, 0.64 s).

Usage: python 11_multitalk_split.py META_DIR TEST_CSV TRAIN_CSV [N_TEST] [MIN_SEC] [MIN_TRAIN]
"""
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

meta, test_out, train_out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n_test = int(sys.argv[4]) if len(sys.argv) > 4 else 127
min_sec = float(sys.argv[5]) if len(sys.argv) > 5 else 5.2      # test: Synchformer window
min_train = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0    # train: StableSyncNet needs 0.64 s
LANGS = {"english": ("en", "English"), "japanese": ("ja", "Japanese"),
         "mandarin": ("zh", "Chinese"), "hindi": ("hi", "Hindi")}
COLS = ["clip_id", "uid", "language", "group", "speaker_id", "LSE-C", "LSE-D", "offset",
        "offset_rel", "rejected", "rejected_raw_offsets", "annotation", "annotation_note",
        "annotation_id", "in_annotation_random_sample", "url", "seg_start", "seg_end", "fps",
        "gender", "age", "ethnicity", "category", "dover", "face_size_rel", "speech_frac",
        "yt_start", "yt_end", "split", "dataset"]


def side(video_id):
    return "test" if int(hashlib.sha1(video_id.encode()).hexdigest(), 16) % 2 == 0 else "train"


rng = random.Random(0)
test_rows, train_by_lang = [], {}
for name, (grp, full) in LANGS.items():
    p = meta / f"{name}.json"
    if not p.exists():
        print("no metadata for", name)
        continue
    by_video = defaultdict(list)
    for k, v in json.loads(p.read_text()).items():
        s, e = float(v["duration"]["start_sec"]), float(v["duration"]["end_sec"])
        if e - s < min_train:
            continue
        by_video[v["youtube_id"]].append(dict(
            clip_id=k, uid=f"mt_{grp}_{k}", language=full, group=grp,
            speaker_id=f"mt_{v['youtube_id']}", url=f"https://www.youtube.com/watch?v={v['youtube_id']}",
            seg_start=round(s, 2), seg_end=round(e, 2), yt_start=s, yt_end=e, fps=25,
            rejected=False, dataset="multitalk"))
    vids = sorted(by_video)
    rng.shuffle(vids)
    for vid in vids:
        rng.shuffle(by_video[vid])
    test_v = [v for v in vids if side(v) == "test"]
    train_v = [v for v in vids if side(v) == "train"]
    picked, depth = [], 0
    long_ = {v: [r for r in by_video[v] if r["yt_end"] - r["yt_start"] >= min_sec] for v in test_v}
    while len(picked) < n_test and any(len(long_[v]) > depth for v in test_v):
        for v in test_v:
            if len(long_[v]) > depth and len(picked) < n_test:
                picked.append(long_[v][depth])
        depth += 1
    for r in picked:
        r["split"] = "test"
    test_rows += picked
    train = [dict(r, split="train") for v in train_v for r in by_video[v]]
    rng.shuffle(train)
    train_by_lang[grp] = train
    print(f"{full}: segments>={min_train}s in {len(vids)} videos | test {len(picked)} clips "
          f"from {len({r['speaker_id'] for r in picked})} videos | train pool {len(train)} "
          f"clips from {len(train_v)} videos")

# identical training N across languages: cap every language at the smallest pool
n_train = min(len(t) for t in train_by_lang.values())
train_rows = [r for t in train_by_lang.values() for r in t[:n_train]]
print(f"train: {n_train} clips per language (capped at the smallest pool)")

for path, rows in ((test_out, test_rows), (train_out, train_rows)):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLS})
    print("wrote", path, len(rows))
