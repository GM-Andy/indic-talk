"""Step 2: draw the speaker-balanced VoxBlink2 sample (PREREG_VOXBLINK2.md, section 3).

Usage:
  python vb2_sample.py order CANDIDATES_CSV OUT_LIST       # speaker ids whose meta to extract
  python vb2_sample.py draw  CANDIDATES_CSV META_DIR SPK_INFO_DIR OUT_CSV

Per language, eligible speakers are shuffled with seed "voxblink2-<lang>-0". A speaker is
usable if >= 2 of its videos hold an utterance >= 5.4 s. For a usable speaker, 2 videos are
drawn (seed "voxblink2-<spk>-0"), and in each, one utterance >= 5.4 s; the clip is its first
5.2 s. The face box is the union of VoxBlink2's per-frame track over the clip, in pixels of
VoxBlink2's <=720p, 25 fps download. Candidates are kept up to 1.4 x N usable speakers, in
order, so failures are replaced in a fixed order. Split A/B is fixed by sha1(spk) parity.
"""
import csv, hashlib, os, random, sys
from collections import defaultdict

N = {"ja": 400, "ko": 400, "zh": 400, "en": 400}
MIN_DUR, SEG, FPS, CLIPS_PER_SPK = 5.4, 5.2, 25, 2


def ordered(cands):
    by = defaultdict(list)
    for r in csv.DictReader(open(cands)):
        by[r["lang"]].append(r["spk"])
    out = {}
    for lang, spks in by.items():
        spks = sorted(spks)
        random.Random(f"voxblink2-{lang}-0").shuffle(spks)
        out[lang] = spks
    return out


def read_utt(path):
    with open(path) as f:
        lines = f.read().splitlines()
    start, dur = map(float, lines[2].split("\t")[1:3])
    kbps = float(lines[3].split("\t")[1])
    frames = [tuple(map(int, l.split("\t"))) for l in lines[7:] if l.strip()]
    return start, dur, kbps, frames


def themes(spk_info, spk):
    t = {}
    p = os.path.join(spk_info, spk)
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            q = line.rstrip("\n").split("\t")
            if len(q) >= 4:
                t[q[0]] = (q[2], q[3].strip("[]'\" ").split("'")[0])
    return t


if sys.argv[1] == "order":
    o = ordered(sys.argv[2])
    with open(sys.argv[3], "w") as f:
        for lang, spks in o.items():
            for s in spks[: int(4 * N[lang])]:      # ja/ko/zh: all; en: first 1,600
                f.write(s + "\n")
    sys.exit()

cands, meta, spk_info, out = sys.argv[2:6]
rows, log = [], defaultdict(lambda: defaultdict(int))
for lang, spks in ordered(cands).items():
    usable = 0
    for spk in spks:
        if usable >= int(1.4 * N[lang]):
            break
        d = os.path.join(meta, spk)
        if not os.path.isdir(d):
            log[lang]["no_meta"] += 1; continue
        long = {}
        for vid in sorted(os.listdir(d)):
            us = []
            for u in sorted(os.listdir(os.path.join(d, vid))):
                s, dur, kbps, fr = read_utt(os.path.join(d, vid, u))
                if dur >= MIN_DUR and len(fr) >= int(SEG * FPS):
                    us.append((u[:-4], s, dur, kbps, fr))
            if us:
                long[vid] = us
        if len(long) < CLIPS_PER_SPK:
            log[lang]["lt2_long_videos"] += 1; continue
        rng = random.Random(f"voxblink2-{spk}-0")
        vids = sorted(long); rng.shuffle(vids)
        th = themes(spk_info, spk)
        split = "A" if int(hashlib.sha1(spk.encode()).hexdigest(), 16) % 2 == 0 else "B"
        for k, vid in enumerate(vids[:CLIPS_PER_SPK]):
            utt, s, dur, kbps, fr = rng.choice(long[vid])
            f0 = fr[0][0]
            seg = [f for f in fr if f[0] < f0 + int(SEG * FPS)]
            x0 = min(f[1] for f in seg); y0 = min(f[2] for f in seg)
            x1 = max(f[1] + f[3] for f in seg); y1 = max(f[2] + f[4] for f in seg)
            msz = sorted(f[3] for f in seg)[len(seg) // 2]
            rows.append(dict(uid=f"vb2_{lang}_{spk}_{k}", lang=lang, spk=spk, split=split,
                             spk_rank=usable, clip_k=k, n_target=N[lang], youtube_id=vid,
                             utt=utt, start=round(f0 / FPS, 3), end=round(f0 / FPS + SEG, 3),
                             utt_dur=dur, kbps=kbps, x0=x0, y0=y0, x1=x1, y1=y1, face_w_med=msz,
                             upload=th.get(vid, ("", ""))[0], theme=th.get(vid, ("", ""))[1]))
        usable += 1
    log[lang]["usable_kept"] = usable
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
for lang in log:
    print(lang, dict(log[lang]))
print("clips:", len(rows))
