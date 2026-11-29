"""Is Synchformer-AudioSet blind to 5-frame shifts, or is our score blind?
Reads the existing eval_harness CSVs (no new model runs).
Columns: conf = max logit - median; conf_local = max over classes -1..+1 (= -0.2, 0, +0.2 s) - median;
conf_loc2 = zero-class logit - median; pred_offset = argmax class in frames; coherence = softmax p(zero class)."""
import csv, sys, collections

def auc(pos, neg):
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    r, i, n = 0.0, 0, len(allv)
    rank_sum = 0.0
    while i < n:
        j = i
        while j < n and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    P, N = len(pos), len(neg)
    return (rank_sum - P * (P + 1) / 2) / (P * N)

for path in sys.argv[1:]:
    rows = [r for r in csv.DictReader(open(path)) if r["cond"] == "v_null"]
    print(f"\n=== {path.split('/')[-1]}  (v_null, {len(rows)} rows)")
    off = collections.defaultdict(collections.Counter)
    for r in rows:
        k = r["pair"] if r["pair"] in ("pos", "swap") else "shift_" + r["shift_frames"]
        off[k][int(float(r["pred_offset"]))] += 1
    for k in sorted(off):
        tot = sum(off[k].values())
        top = ", ".join(f"{o:+d}f:{c/tot:.0%}" for o, c in off[k].most_common(4))
        print(f"  argmax offset  {k:9s} n={tot:6d}  {top}")
    for col, name in (("conf_local", "max of classes -1..+1 (what the benchmark used)"),
                      ("conf_loc2", "zero-class logit minus median"),
                      ("coherence", "softmax p(zero class)")):
        calib_swaps = sorted(float(r[col]) for r in rows if r["pair"] == "swap" and r["lang"] == "en" and r["calib"] == "1")
        tau = calib_swaps[int(0.99 * len(calib_swaps))]
        ev = [r for r in rows if r["calib"] != "1"]
        pos = [float(r[col]) for r in ev if r["pair"] == "pos"]
        sh5 = [float(r[col]) for r in ev if r["pair"].startswith("shift") and abs(int(r["shift_frames"])) == 5]
        sh3 = [float(r[col]) for r in ev if r["pair"].startswith("shift") and abs(int(r["shift_frames"])) == 3]
        swp = [float(r[col]) for r in ev if r["pair"] == "swap"]
        frr = sum(v < tau for v in pos) / len(pos)
        fa5 = sum(v >= tau for v in sh5) / len(sh5)
        fa3 = sum(v >= tau for v in sh3) / len(sh3)
        print(f"  score: {name}\n     1% swap threshold -> FRR {frr:.1%}, accepts 5-frame shifts {fa5:.1%}, 3-frame {fa3:.1%};"
              f"  AUC pos vs 5f shift {auc(pos, sh5):.3f}, vs 3f {auc(pos, sh3):.3f}, vs swaps {auc(pos, swp):.3f}")
    ev = [r for r in rows if r["calib"] != "1"]
    for k, sel in (("pos", lambda r: r["pair"] == "pos"),
                   ("5f shift", lambda r: r["pair"].startswith("shift") and abs(int(r["shift_frames"])) == 5),
                   ("3f shift", lambda r: r["pair"].startswith("shift") and abs(int(r["shift_frames"])) == 3),
                   ("swap", lambda r: r["pair"] == "swap")):
        s = [r for r in ev if sel(r)]
        print(f"  rule 'argmax class is zero': accepts {sum(int(float(r['pred_offset'])) == 0 for r in s)/len(s):.1%} of {k}")
