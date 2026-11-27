"""Fix 2 data (research/course/PLAN_FIX.md): turn the MultiTalk fine-tune tracks (hpc_next/15_ft_prep.sbatch,
224 crops with 16 kHz audio, $WORK/mt_train/tracks/<uid>__t<i>.mp4) into what course/train_fix.py reads:
OUT/crops/<id>.mp4 (symlink) and <id>.wav, OUT/log.csv (uid, ok, roi_motion; the softmax arm does not use
roi_motion, so it is 1.0), and one manifest per arm with the same total number of training tracks:
  mt_en.csv    N English tracks
  mt_enja.csv  N/2 English + N/2 Japanese tracks
Tracks under MIN_FRAMES frames are dropped (the trainer needs L + 2*15 + 4 windows).
Speakers are MultiTalk videos (speaker_id), disjoint from the TalkVid study set.
Usage: python mt_prep.py --tracks DIR --lists DIR --out DIR [--min_frames 100]
"""
import argparse
import csv
import os
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", required=True)
ap.add_argument("--lists", required=True)
ap.add_argument("--meta", required=True, help="multitalk_train.csv (uid, group, speaker_id)")
ap.add_argument("--out", required=True)
ap.add_argument("--min_frames", type=int, default=100)
ap.add_argument("--limit", type=int, default=0)
A = ap.parse_args()
os.makedirs(f"{A.out}/crops", exist_ok=True)
spk = {r["uid"]: r["speaker_id"] for r in csv.DictReader(open(A.meta, newline=""))}


def nframes(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", p], capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 0


rows = {"en": [], "ja": []}
for lang in rows:
    paths = [p for p in open(f"{A.lists}/train_{lang}.txt").read().split() if os.path.exists(p)]
    if A.limit:
        paths = paths[:A.limit]
    for p in paths:
        base = os.path.basename(p)[:-4]
        uid = f"mt_{lang}_{base}"
        dst = f"{A.out}/crops/{uid}"
        if not os.path.exists(f"{dst}.wav"):
            if nframes(p) < A.min_frames:
                continue
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", p, "-vn", "-ac", "1", "-ar", "16000",
                            "-acodec", "pcm_s16le", f"{dst}.wav"], check=True)
            if os.path.lexists(f"{dst}.mp4"):
                os.remove(f"{dst}.mp4")
            os.symlink(p, f"{dst}.mp4")
        rows[lang].append(dict(uid=uid, source="multitalk", lang=lang, speaker=spk.get(base.split("__t")[0], base)))
    print(lang, "tracks kept", len(rows[lang]), flush=True)
n = min(len(rows["en"]), len(rows["ja"]))
cols = ["uid", "source", "lang", "speaker"]


def write(name, rs):
    with open(f"{A.out}/{name}", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rs)
    print(name, len(rs), flush=True)


write("mt_en.csv", rows["en"][:n])
write("mt_enja.csv", rows["en"][:n // 2] + rows["ja"][:n // 2])
with open(f"{A.out}/log.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["uid", "ok", "roi_motion"])
    for r in rows["en"][:n] + rows["ja"][:n // 2]:
        w.writerow([r["uid"], True, 1.0])
