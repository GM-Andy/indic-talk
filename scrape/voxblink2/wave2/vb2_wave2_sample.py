"""Wave 2 of the VoxBlink2 sample: the confirmatory between-speaker set (PREREG_WAVE2.md).

usage: python vb2_wave2_sample.py ALL_SPK_LANG_CSV WAVE1_SAMPLE_CSV META_DIR SPK_INFO_DIR OUT_CSV
ALL_SPK_LANG_CSV: spk, lang, frac, n_utt, n_vid for every VoxBlink2 speaker (VoxBlink2's own Whisper labels).
Eligible: >= 90% of utterances in one of en, ja, zh, hi (ko: >= 80%, since ko has too few speakers at 90%),
utterances in >= 2 videos, and not in wave 1 (any split). Per language, speakers are shuffled with seed
"voxblink2-<lang>-0" and visited in that order; usable and clip rules are identical to vb2_sample.py
(2 videos with an utterance >= 5.4 s and >= 130 tracked frames; seed "voxblink2-<spk>-0"; clip = first 5.2 s;
box = union of the track). Candidates are kept up to CAP[lang] usable speakers, so failures are replaced in a
fixed order. uid = vb2w2_<lang>_<spk>_<k>.
"""
import csv, os, random, sys
from collections import defaultdict

CAP = {"ja": 10 ** 6, "ko": 10 ** 6, "hi": 1150, "zh": 820, "en": 820}
FRAC = {"ko": 0.8}
MIN_DUR, SEG, FPS, CLIPS_PER_SPK = 5.4, 5.2, 25, 2
allspk, wave1, meta, spk_info, out = sys.argv[1:6]


def read_utt(path):
    lines = open(path).read().splitlines()
    start, dur = map(float, lines[2].split("\t")[1:3])
    kbps = float(lines[3].split("\t")[1])
    frames = [tuple(map(int, l.split("\t"))) for l in lines[7:] if l.strip()]
    return start, dur, kbps, frames


def themes(spk):
    t, p = {}, os.path.join(spk_info, spk)
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            q = line.rstrip("\n").split("\t")
            if len(q) >= 4:
                t[q[0]] = (q[2], q[3].strip("[]'\" ").split("'")[0])
    return t


w1 = {r["spk"] for r in csv.DictReader(open(wave1))}
by = defaultdict(list)
for r in csv.DictReader(open(allspk)):
    L = r["lang"]
    if L in CAP and float(r["frac"]) >= FRAC.get(L, 0.9) and int(r["n_vid"]) >= 2:
        by[L].append(r["spk"])
rows, log = [], defaultdict(lambda: defaultdict(int))
for L in sorted(by):
    spks = sorted(by[L]); random.Random(f"voxblink2-{L}-0").shuffle(spks)
    spks = [s for s in spks if s not in w1]
    log[L]["eligible_new"] = len(spks)
    usable = 0
    for spk in spks:
        if usable >= CAP[L]:
            break
        d = os.path.join(meta, spk)
        if not os.path.isdir(d):
            log[L]["no_meta"] += 1; continue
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
            log[L]["lt2_long_videos"] += 1; continue
        rng = random.Random(f"voxblink2-{spk}-0")
        vids = sorted(long); rng.shuffle(vids)
        th = themes(spk)
        for k, vid in enumerate(vids[:CLIPS_PER_SPK]):
            utt, s, dur, kbps, fr = rng.choice(long[vid])
            f0 = fr[0][0]
            seg = [f for f in fr if f[0] < f0 + int(SEG * FPS)]
            x0 = min(f[1] for f in seg); y0 = min(f[2] for f in seg)
            x1 = max(f[1] + f[3] for f in seg); y1 = max(f[2] + f[4] for f in seg)
            msz = sorted(f[3] for f in seg)[len(seg) // 2]
            rows.append(dict(uid=f"vb2w2_{L}_{spk}_{k}", lang=L, spk=spk, split="W2", spk_rank=usable, clip_k=k,
                             n_target=600, youtube_id=vid, utt=utt, start=round(f0 / FPS, 3),
                             end=round(f0 / FPS + SEG, 3), utt_dur=dur, kbps=kbps, x0=x0, y0=y0, x1=x1, y1=y1,
                             face_w_med=msz, upload=th.get(vid, ("", ""))[0], theme=th.get(vid, ("", ""))[1]))
        usable += 1
    log[L]["usable_kept"] = usable
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for L in log:
    print(L, dict(log[L]))
print("clips:", len(rows))
