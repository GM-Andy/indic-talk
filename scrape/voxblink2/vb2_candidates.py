"""Step 1: per-speaker language from VoxBlink2's own Whisper-medium labels (asr_res/).

Usage: python vb2_candidates.py ASR_RES_DIR OUT_CSV
A speaker is eligible for language L if >= 90% of its ASR utterances are labelled L and it
has utterances in >= 2 distinct videos. Writes spk, lang, frac, n_utt, n_vid for every
eligible speaker of ja, ko, zh, en (PREREG_VOXBLINK2.md, section 3).
"""
import collections, csv, os, sys

LANGS = {"ja", "ko", "zh", "en"}
asr, out = sys.argv[1], sys.argv[2]
rows = []
for spk in sorted(os.listdir(asr)):
    langs, vids = collections.Counter(), set()
    for line in open(os.path.join(asr, spk), encoding="utf-8", errors="ignore"):
        p = line.split("\t")
        if len(p) < 3:
            continue
        uid = p[0]                       # <spk>-<youtube id, may contain '-'>-<5-digit utt>
        langs[p[1]] += 1
        vids.add(uid[len(spk) + 1:-6])
    if not langs:
        continue
    lang, n = langs.most_common(1)[0]
    tot = sum(langs.values())
    if lang in LANGS and n / tot >= 0.9 and len(vids) >= 2:
        rows.append(dict(spk=spk, lang=lang, frac=round(n / tot, 3), n_utt=tot, n_vid=len(vids)))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(collections.Counter(r["lang"] for r in rows))
