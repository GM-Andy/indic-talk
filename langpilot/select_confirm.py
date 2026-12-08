"""Selection for the confirmation (research/langpilot/PREREG_CONFIRM.md): a third-language training arm
(Chinese) and the wave 2 evaluation clips.

usage: python select_confirm.py ASR_RES_DIR META_TAR_GZ WAVE1_CSV WAVE2_CSV DEV_CSV PILOT_UTTS ARMS_SUMMARY OUT_DIR [LANG]

LANG (default zh) is the third training language. Korean was tried first: only 64 of the 80 pairs found a
Korean partner (7.0 h listed), too few to match the other arms.

Rules, fixed before any download:
- Third-language (Chinese) training speakers follow the pilot's rule: sha1(spk) even, not in wave 1 split B, wave 2 or the
  dev set, not in the pilot selection, >= 90% of their VoxBlink2 Whisper labels in LANG. Utterances
  labelled LANG, >= 1.6 s, start time not shared within the video.
- Each of the pilot's matched pairs i (Japanese speaker, budget H_i seconds in arms_summary.csv) gets one
  LANG partner, in a seeded order, with >= 1.3 H_i of eligible speech (if none, the first with
  >= 0.8 H_i); utterances in a seeded order until 1.3 H_i (env BUF; 3.5 under amendment 1). The LANG arm is cut to H_i per pair after
  download, as the other arms were.
- Evaluation: every wave 2 speaker of en, ja, ko, zh (vb2_wave2_sample.csv), every listed clip (two per
  speaker), dropping clips whose start time is shared within the video.
"""
import collections, csv, hashlib, os, random, sys, tarfile
import numpy as np

asr, meta_tgz, w1, w2, dev, pilot_utts, arms_sum, out = sys.argv[1:9]
L3 = sys.argv[9] if len(sys.argv) > 9 else "zh"
os.makedirs(out, exist_ok=True)
MIN_TRAIN, N_EVAL_SPK = 1.6, 10 ** 6
# BUF: listed-speech buffer per partner. 1.3 at first; 3.5 from amendment 1 (download yield fell to about 40%).
BUF = float(os.environ.get("BUF", "1.3"))


def even(s):
    return int(hashlib.sha1(s.encode()).hexdigest(), 16) % 2 == 0


def rd(p):
    return list(csv.DictReader(open(p)))


wave2 = [r for r in rd(w2) if r["lang"] in ("en", "ja", "ko", "zh")]
pilot = rd(pilot_utts)
held = {r["spk"] for r in rd(w1) if r["split"] == "B"} | {r["spk"] for r in rd(w2)}
held |= {r["speaker_id"] for r in rd(dev)} | {r["spk"] for r in pilot}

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

l3_spk = sorted(s for s in spk_frac if s not in held and even(s) and spk_frac[s][0] == L3 and spk_frac[s][1] >= 0.9)
random.Random(f"confirm-{L3}-0").shuffle(l3_spk)

# eval speakers: 300 per language, seeded
by_lang = collections.defaultdict(set)
for r in wave2:
    by_lang[r["lang"]].add(r["spk"])
eval_spk = {}
for L, ss in sorted(by_lang.items()):
    ss = sorted(ss); random.Random(f"confirm-eval-{L}").shuffle(ss)
    for s in ss[:N_EVAL_SPK]:
        eval_spk[s] = L
need = set(l3_spk) | set(eval_spk)
print(f"{L3} eligible {len(l3_spk)}, eval speakers {len(eval_spk)}", flush=True)

meta = {}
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
nstart = collections.Counter((uid.rsplit("-", 1)[0], round(v[0], 2)) for uid, v in meta.items())
by_spk = collections.defaultdict(list)
for uid, v in meta.items():
    by_spk[uid.split("-")[0]].append((uid, v))


def ok_start(u, v):
    return nstart[(u.rsplit("-", 1)[0], round(v[0], 2))] == 1


def utts(spk, L, min_dur):
    return sorted((u, v) for u, v in by_spk[spk] if utt_lang.get(u) == L and v[1] >= min_dur
                  and len(v[3]) >= int(v[1] * 25) - 2 and ok_start(u, v))


rows = []


def add(uid, v, spk, L, role, pair):
    vid = uid[len(spk) + 1:-6]
    rows.append(dict(uid=uid, spk=spk, lang=L, role=role, pair=pair, youtube_id=vid, utt=uid[-5:],
                     start=f"{v[0]:.3f}", dur=f"{v[1]:.3f}", kbps=v[2], n_frames=len(v[3])))


used = set()
for r in rd(arms_sum):
    i, h = int(r["pair"]), float(r["H_s"])
    partner = None
    for frac in (BUF, 0.8):
        for s in l3_spk:
            if s in used:
                continue
            su = utts(s, L3, MIN_TRAIN)
            if sum(v[1] for _, v in su) >= frac * h:
                partner = (s, su); break
        if partner:
            break
    if not partner:
        print(f"no {L3} partner for pair", i); continue
    s, su = partner; used.add(s)
    random.Random(f"confirm-{s}-0").shuffle(su)
    acc = 0.0
    for u, v in su:
        if acc >= BUF * h:
            break
        add(u, v, s, L3, "train", i); acc += v[1]

miss = 0
for r in wave2:
    if r["spk"] not in eval_spk:
        continue
    uid = f"{r['spk']}-{r['youtube_id']}-{int(r['utt']):05d}"
    v = meta.get(uid)
    if v is None or not ok_start(uid, v) or len(v[3]) < int(v[1] * 25) - 2:
        miss += 1; continue
    add(uid, v, r["spk"], r["lang"], "eval", -1)
print("eval clips dropped (missing meta, shared start, short track):", miss)

with open(os.path.join(out, "utts.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
np.savez_compressed(os.path.join(out, "tracks.npz"), **{r["uid"]: meta[r["uid"]][3] for r in rows})
s = collections.defaultdict(lambda: [0, 0.0, set(), set()])
for r in rows:
    k = (r["role"], r["lang"]); s[k][0] += 1; s[k][1] += float(r["dur"]); s[k][2].add(r["spk"]); s[k][3].add(r["youtube_id"])
for k, (n, d, sp, vv) in sorted(s.items()):
    print(k, f"utts {n}, hours {d / 3600:.2f}, speakers {len(sp)}, videos {len(vv)}")
