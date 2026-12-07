"""Build the pilot's training arms from the clips that survived download and cropping.

usage: python build_arms.py UTTS_CSV CROP_DIR OUT_DIR

Pairs come from select_utts.py (Japanese speaker i, English partner i). Per pair, the matched
budget H_i = min(usable Japanese hours of speaker i, usable English hours of partner i). Each
speaker contributes clips in a seeded order until H_i (the last clip may overshoot by one clip).
Arms (each: one speaker per pair, the same number of speakers and the same hours):
  EN   : the English partner of every pair
  JA   : the Japanese speaker of every pair
  MIXa : Japanese speaker for pairs with sha1(pair) even, English partner otherwise
  MIXb : the complement of MIXa (null control: same language mix, other speakers)
Writes OUT_DIR/<ARM>.txt (uids) and OUT_DIR/arms_summary.csv. Pairs with H_i < 60 s are dropped.
"""
import collections, csv, glob, hashlib, os, random, sys

utts_csv, crop, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
ok = {}
for f in glob.glob(os.path.join(crop, os.environ.get("PREP_GLOB", "_prep_*of8.csv"))):  # smoke shards excluded
    for r in csv.DictReader(open(f)):
        if r["ok"] == "1":
            ok[r["uid"]] = int(r["n_frames"]) / 25
rows = [r for r in csv.DictReader(open(utts_csv)) if r["role"] == "train" and r["uid"] in ok]
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    by[int(r["pair"])][r["lang"]].append(r["uid"])
arms = collections.defaultdict(list); summ = []
for p in sorted(by):
    ja, en = sorted(by[p]["ja"]), sorted(by[p]["en"])
    H = min(sum(ok[u] for u in ja), sum(ok[u] for u in en))
    if H < 60:
        continue
    take = {}
    for L, us in (("ja", ja), ("en", en)):
        random.Random(f"langpilot-arm-{p}-{L}").shuffle(us)
        acc, sel = 0.0, []
        for u in us:
            if acc >= H:
                break
            sel.append(u); acc += ok[u]
        take[L] = (sel, acc)
    arms["EN"] += take["en"][0]; arms["JA"] += take["ja"][0]
    a = "ja" if int(hashlib.sha1(str(p).encode()).hexdigest(), 16) % 2 == 0 else "en"
    b = "en" if a == "ja" else "ja"
    arms["MIXa"] += take[a][0]; arms["MIXb"] += take[b][0]
    summ.append(dict(pair=p, H_s=round(H, 1), ja_s=round(take["ja"][1], 1), en_s=round(take["en"][1], 1), mixa=a))
for k, v in arms.items():
    open(os.path.join(out, f"{k}.txt"), "w").write("\n".join(v) + "\n")
    print(k, "clips", len(v), "hours", round(sum(ok[u] for u in v) / 3600, 2))
with open(os.path.join(out, "arms_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
print("pairs", len(summ))
