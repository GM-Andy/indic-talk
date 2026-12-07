"""Add back the utterances whose VoxBlink2 start time is shared within a video (training rows only).

usage: python add_shared_start.py ASR_RES_DIR META_TAR_GZ UTTS_CSV OUT_DIR

Added 7 Dec, before any training: the 5-frame face check in prep.py now catches a start time that
does not match the face track (the crop then holds no face), so these utterances no longer need to be
dropped up front. Pairs and partners stay as they are; for each pair the Japanese speaker's and the
English partner's extra utterances (same language and length rules) are appended. Arms are still
matched per pair in build_arms.py. Writes OUT_DIR/utts.csv and OUT_DIR/tracks.npz (old + new rows).
"""
import collections, csv, os, sys, tarfile
import numpy as np

asr, meta_tgz, utts_csv, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
rows = list(csv.DictReader(open(utts_csv)))
have = {r["uid"] for r in rows}
pair_of = {(r["spk"], r["lang"]): r["pair"] for r in rows if r["role"] == "train"}
spks = {s for s, _ in pair_of}
utt_lang = {}
for s in spks:
    for line in open(os.path.join(asr, s), encoding="utf-8", errors="ignore"):
        p = line.split("\t")
        if len(p) >= 2:
            utt_lang[p[0]] = p[1]
meta = {}
with tarfile.open(meta_tgz, "r|gz") as tf:
    for m in tf:
        parts = m.name.split("/")
        if not m.isfile() or len(parts) != 4 or parts[1] not in spks:
            continue
        lines = tf.extractfile(m).read().decode().splitlines()
        st, du = map(float, lines[2].split("\t")[1:3])
        kb = float(lines[3].split("\t")[1])
        fr = np.array([list(map(int, l.split("\t")[1:5])) for l in lines[7:] if l.strip()], dtype=np.int16)
        meta[f"{parts[1]}-{parts[2]}-{parts[3][:-4]}"] = (st, du, kb, fr)
old = np.load(os.path.join(os.path.dirname(utts_csv), "tracks.npz"))
tracks = {k: old[k] for k in old.files}
new = []
for uid, v in sorted(meta.items()):
    spk = uid.split("-")[0]; L = utt_lang.get(uid)
    if uid in have or (spk, L) not in pair_of or v[1] < 1.6 or len(v[3]) < int(v[1] * 25) - 2:
        continue
    new.append(dict(uid=uid, spk=spk, lang=L, role="train", pair=pair_of[(spk, L)], youtube_id=uid[len(spk) + 1:-6],
                    utt=uid[-5:], start=f"{v[0]:.3f}", dur=f"{v[1]:.3f}", kbps=v[2], n_frames=len(v[3])))
    tracks[uid] = v[3]
with open(os.path.join(out, "utts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows + new)
np.savez_compressed(os.path.join(out, "tracks.npz"), **tracks)
c = collections.Counter(); h = collections.Counter()
for r in new:
    c[r["lang"]] += 1; h[r["lang"]] += float(r["dur"]) / 3600
print("added", dict(c), {k: round(v, 1) for k, v in h.items()})
