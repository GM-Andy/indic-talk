"""Build the confirmation's five training arms (research/langpilot/PREREG_CONFIRM.md).

usage: python build_arms_confirm.py PILOT_UTTS CONFIRM_UTTS CROP_DIR OUT_DIR

Same pairs as the pilot (Japanese speaker i, English partner i), plus the third-language partner of
pair i from select_confirm.py. Per pair, H_i = min(usable Japanese, English and third-language hours);
each speaker contributes clips in a seeded order until H_i. Pairs with H_i < 60 s are dropped, so all
five arms have the same pairs and the same hours per pair.
Arms: EN, JA, ZH (the third language), MIXa (Japanese for pairs with sha1(pair) even, English
otherwise), MIXb (the complement of MIXa). Writes OUT_DIR/<ARM>.txt and OUT_DIR/arms_summary.csv.
"""
import collections, csv, glob, hashlib, os, random, sys

pilot_csv, conf_csv, crop, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
ok = {}
for pat in ("_prep_*of8.csv", "_prep_*of6.csv"):          # pilot shards, confirmation shards
    for f in glob.glob(os.path.join(crop, pat)):
        for r in csv.DictReader(open(f)):
            if r["ok"] == "1":
                ok[r["uid"]] = int(r["n_frames"]) / 25
rows = [r for f in (pilot_csv, conf_csv) for r in csv.DictReader(open(f)) if r["role"] == "train" and r["uid"] in ok]
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    by[int(r["pair"])][r["lang"]].append(r["uid"])
L3 = sorted({r["lang"] for r in csv.DictReader(open(conf_csv)) if r["role"] == "train"})[0]
arms = collections.defaultdict(list); summ = []
for p in sorted(by):
    us = {L: sorted(by[p][L]) for L in ("ja", "en", L3)}
    H = min(sum(ok[u] for u in v) for v in us.values())
    if H < 60:
        continue
    take = {}
    for L, v in us.items():
        random.Random(f"confirm-arm-{p}-{L}").shuffle(v)
        acc, sel = 0.0, []
        for u in v:
            if acc >= H:
                break
            sel.append(u); acc += ok[u]
        take[L] = (sel, acc)
    arms["EN"] += take["en"][0]; arms["JA"] += take["ja"][0]; arms[L3.upper()] += take[L3][0]
    a = "ja" if int(hashlib.sha1(str(p).encode()).hexdigest(), 16) % 2 == 0 else "en"
    b = "en" if a == "ja" else "ja"
    arms["MIXa"] += take[a][0]; arms["MIXb"] += take[b][0]
    summ.append(dict(pair=p, H_s=round(H, 1), ja_s=round(take["ja"][1], 1), en_s=round(take["en"][1], 1),
                     l3_s=round(take[L3][1], 1), mixa=a))
for k, v in arms.items():
    open(os.path.join(out, f"{k}.txt"), "w").write("\n".join(v) + "\n")
    print(k, "clips", len(v), "hours", round(sum(ok[u] for u in v) / 3600, 2))
with open(os.path.join(out, "arms_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
print("pairs", len(summ))
