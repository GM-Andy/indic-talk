"""Bilingual VoxBlink2 speakers (en-ja, en-zh): draw 2 clips per language per speaker.

usage: python vb2_bilingual_sample.py CANDIDATES_CSV META_DIR ASR_RES_DIR SPK_INFO_DIR OUT_CSV
CANDIDATES_CSV: spk,pair,n_en,n_other,... (speakers with >= 10 utterances in each language of the pair by
VoxBlink2's own Whisper labels). A speaker-language is usable if >= 2 different videos hold an utterance of that
language with duration >= 5.4 s and >= 130 tracked frames. For each usable language, 2 videos are drawn
(seed "vb2bil-<spk>-<lang>"), one utterance each; the clip is its first 5.2 s. A speaker is kept for a pair
only if both languages are usable. Same box/columns as scrape/voxblink2/vb2_sample.py (uid = vb2b_<lang>_<spk>_<k>).
"""
import csv, os, random, sys
from collections import defaultdict
SEG, FPS, MIN_DUR = 5.2, 25, 5.4
cands, meta, asr, spk_info, out = sys.argv[1:6]


def read_utt(path):
    lines = open(path).read().splitlines()
    start, dur = map(float, lines[2].split("\t")[1:3])
    kbps = float(lines[3].split("\t")[1])
    frames = [tuple(map(int, l.split("\t"))) for l in lines[7:] if l.strip()]
    return start, dur, kbps, frames


rows, log = [], defaultdict(int)
for r in csv.DictReader(open(cands)):
    spk, pair = r["spk"], r["pair"]
    langs = pair.split("-")
    d = os.path.join(meta, spk)
    if not os.path.isdir(d):
        log[pair + " no_meta"] += 1; continue
    lab = {}
    for line in open(os.path.join(asr, spk), encoding="utf-8", errors="ignore"):
        p = line.split("\t")
        if len(p) >= 3:
            lab[p[0]] = p[1]
    pick = {}
    for lang in langs:
        long = {}
        for vid in sorted(os.listdir(d)):
            us = []
            for u in sorted(os.listdir(os.path.join(d, vid))):
                if lab.get(f"{spk}-{vid}-{u[:-4]}") != lang:
                    continue
                s, dur, kbps, fr = read_utt(os.path.join(d, vid, u))
                if dur >= MIN_DUR and len(fr) >= int(SEG * FPS):
                    us.append((u[:-4], s, dur, kbps, fr))
            if us:
                long[vid] = us
        if len(long) < 2:
            break
        rng = random.Random(f"vb2bil-{spk}-{lang}")
        vids = sorted(long); rng.shuffle(vids)
        pick[lang] = [(vid, rng.choice(long[vid])) for vid in vids[:2]]
    if len(pick) < 2:
        log[pair + " not_usable_in_both"] += 1; continue
    log[pair + " kept"] += 1
    th = {}
    p = os.path.join(spk_info, spk)
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="ignore"):
            q = line.rstrip("\n").split("\t")
            if len(q) >= 4:
                th[q[0]] = (q[2], q[3].strip("[]'\" ").split("'")[0])
    for lang, lst in pick.items():
        for k, (vid, (utt, s, dur, kbps, fr)) in enumerate(lst):
            f0 = fr[0][0]
            seg = [f for f in fr if f[0] < f0 + int(SEG * FPS)]
            rows.append(dict(uid=f"vb2b_{lang}_{spk}_{k}", lang=lang, spk=spk, pair=pair, clip_k=k, youtube_id=vid,
                             utt=utt, start=round(f0 / FPS, 3), end=round(f0 / FPS + SEG, 3), utt_dur=dur, kbps=kbps,
                             x0=min(f[1] for f in seg), y0=min(f[2] for f in seg),
                             x1=max(f[1] + f[3] for f in seg), y1=max(f[2] + f[4] for f in seg),
                             face_w_med=sorted(f[3] for f in seg)[len(seg) // 2],
                             upload=th.get(vid, ("", ""))[0], theme=th.get(vid, ("", ""))[1]))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(dict(log), "clips:", len(rows))
