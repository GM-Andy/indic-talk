"""Pick the VoxBlink2 utterances for the training-language pilot (research/langpilot/PREREG.md).

usage: python select_utts.py ASR_RES_DIR META_TAR_GZ WAVE1_CSV WAVE2_CSV DEV_CSV EXCL_GLOB OUT_DIR

Runs once, in the cloud, from VoxBlink2's annotations (CC BY-NC-SA 4.0; never committed to the
public repo). Writes OUT_DIR/utts.csv (one row per utterance to download) and OUT_DIR/tracks.npz
(per-frame face boxes, int16 [n, 4] = x, y, w, h in VoxBlink2's frame, keyed by uid).

Rules, fixed before any download:
- Training speakers: sha1(spk) even (Split-A side, so Split-B and the B2 lockbox are never touched),
  not in wave 1 split B, wave 2, the dev set or any bilingual sample, >= 90% of their VoxBlink2
  Whisper labels in the language. Only utterances labelled with that language, >= 1.6 s long, whose
  start time is not shared with another utterance of the same video (VoxBlink2 timing errors).
- Japanese: every eligible speaker, every eligible utterance.
- English: one partner per Japanese speaker, in a seeded order, with at least 1.3x the partner's
  hours (if none has, the first with >= 0.8x); utterances drawn in a seeded order until 1.3x the
  partner's hours (the surplus covers download losses; arms are matched per pair after download,
  in build_arms.py).
- Evaluation: the 75 dev speakers per language (en, ja, ko, zh) of eval_vb2_dev.csv, up to 8
  utterances each, >= 3.0 s, labelled with the speaker's language, round-robin over videos.
"""
import collections, csv, glob, hashlib, os, random, sys, tarfile
import numpy as np

asr, meta_tgz, w1, w2, dev, excl_glob, out = sys.argv[1:8]
os.makedirs(out, exist_ok=True)
MIN_TRAIN, MIN_EVAL, EVAL_PER_SPK, EN_BUF = 1.6, 3.0, 8, 1.3


def even(s):
    return int(hashlib.sha1(s.encode()).hexdigest(), 16) % 2 == 0


def rd(p):
    return list(csv.DictReader(open(p)))


held = {r["spk"] for r in rd(w1) if r["split"] == "B"} | {r["spk"] for r in rd(w2)}
devrows = rd(dev)
dev_spk = {r["speaker_id"]: r["lang"] for r in devrows}
held |= set(dev_spk)
for f in glob.glob(excl_glob, recursive=True):
    for r in rd(f):
        for k in ("spk", "speaker_id"):
            if r.get(k):
                held.add(r[k])

# per speaker: language labels per utterance
utt_lang, spk_frac = {}, {}
for spk in os.listdir(asr):
    c = collections.Counter()
    for line in open(os.path.join(asr, spk), encoding="utf-8", errors="ignore"):
        p = line.split("\t")
        if len(p) >= 2:
            utt_lang[p[0]] = p[1]; c[p[1]] += 1
    n = sum(c.values())
    if n:
        L, k = c.most_common(1)[0]
        spk_frac[spk] = (L, k / n)


def eligible(spk, L):
    return spk not in held and even(spk) and spk_frac.get(spk, ("", 0))[0] == L and spk_frac[spk][1] >= 0.9


ja_spk = sorted(s for s in spk_frac if eligible(s, "ja"))
en_spk = sorted(s for s in spk_frac if eligible(s, "en"))
random.Random("langpilot-ja-0").shuffle(ja_spk)
random.Random("langpilot-en-0").shuffle(en_spk)
en_cand = en_spk[:6 * len(ja_spk)]
need = set(ja_spk) | set(en_cand) | set(dev_spk)
print(f"ja speakers {len(ja_spk)}, en candidates {len(en_cand)}, dev {len(dev_spk)}", flush=True)

# one streaming pass over the 10.6 GB meta archive
meta = {}          # uid -> (start, dur, kbps, frames int16)
with tarfile.open(meta_tgz, "r|gz") as tf:
    for m in tf:
        parts = m.name.split("/")
        if not m.isfile() or len(parts) != 4 or parts[1] not in need:
            continue
        spk, vid, fn = parts[1], parts[2], parts[3]
        lines = tf.extractfile(m).read().decode().splitlines()
        st, du = map(float, lines[2].split("\t")[1:3])
        kb = float(lines[3].split("\t")[1])
        fr = np.array([list(map(int, l.split("\t")[1:5])) for l in lines[7:] if l.strip()], dtype=np.int16)
        meta[f"{spk}-{vid}-{fn[:-4]}"] = (st, du, kb, fr)
print(f"meta utterances read: {len(meta)}", flush=True)

by_spk = collections.defaultdict(list)
for uid, v in meta.items():
    spk = uid.split("-")[0]
    by_spk[spk].append((uid, v))


# VoxBlink2 gives several utterances of one video the same start time (often 0.000) in about a third of
# videos; those starts cannot all be right, so every utterance that shares its start with another
# utterance of the same video is dropped.
nstart = collections.Counter((uid.rsplit("-", 1)[0], round(v[0], 2)) for uid, v in meta.items())


def utts(spk, L, min_dur):
    return sorted((u, v) for u, v in by_spk[spk] if utt_lang.get(u) == L and v[1] >= min_dur
                  and len(v[3]) >= int(v[1] * 25) - 2 and nstart[(u.rsplit("-", 1)[0], round(v[0], 2))] == 1)


rows = []


def add(uid, v, spk, L, role, pair):
    vid = uid[len(spk) + 1:-6]
    rows.append(dict(uid=uid, spk=spk, lang=L, role=role, pair=pair, youtube_id=vid, utt=uid[-5:],
                     start=f"{v[0]:.3f}", dur=f"{v[1]:.3f}", kbps=v[2], n_frames=len(v[3])))


used_en = set()
for i, js in enumerate(ja_spk):
    ju = utts(js, "ja", MIN_TRAIN)
    if not ju:
        continue
    h = sum(v[1] for _, v in ju)
    for u, v in ju:
        add(u, v, js, "ja", "train", i)
    partner = None
    for need_frac in (EN_BUF, 0.8):          # heavy Japanese speakers: fall back to >= 0.8x, all utterances
        for es in en_cand:
            if es in used_en:
                continue
            eu = utts(es, "en", MIN_TRAIN)
            if sum(v[1] for _, v in eu) >= need_frac * h:
                partner = (es, eu); break
        if partner:
            break
    if not partner:
        print("no English partner for", js); continue
    es, eu = partner
    random.Random(f"langpilot-{es}-0").shuffle(eu)
    acc = 0.0
    for u, v in eu:
        if acc >= EN_BUF * h:
            break
        add(u, v, es, "en", "train", i); acc += v[1]
    used_en.add(es)

for spk, L in sorted(dev_spk.items()):
    eu = utts(spk, L, MIN_EVAL)
    vids = collections.defaultdict(list)
    for u, v in eu:
        vids[u[len(spk) + 1:-6]].append((u, v))
    order = sorted(vids); random.Random(f"langpilot-eval-{spk}").shuffle(order)
    for lst in vids.values():
        random.Random(f"langpilot-eval-{spk}-{lst[0][0]}").shuffle(lst)
    pick = []
    while len(pick) < EVAL_PER_SPK and any(vids[o] for o in order):
        for o in order:
            if vids[o] and len(pick) < EVAL_PER_SPK:
                pick.append(vids[o].pop())
    for u, v in pick:
        add(u, v, spk, L, "eval", -1)

with open(os.path.join(out, "utts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
np.savez_compressed(os.path.join(out, "tracks.npz"), **{r["uid"]: meta[r["uid"]][3] for r in rows})
s = collections.defaultdict(lambda: [0, 0.0, set(), set()])
for r in rows:
    k = (r["role"], r["lang"]); s[k][0] += 1; s[k][1] += float(r["dur"]); s[k][2].add(r["spk"]); s[k][3].add(r["youtube_id"])
for k, (n, d, sp, vv) in sorted(s.items()):
    print(k, f"utts {n}, hours {d / 3600:.1f}, speakers {len(sp)}, videos {len(vv)}")
