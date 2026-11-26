# Exploratory sensitivity (post hoc): hold each phone until the next one starts when the gap is < GAP s.
import sys, os, pandas as pd, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); import viseme
GAP = float(sys.argv[1]); src, dst = sys.argv[2], sys.argv[3]
w = pd.read_csv(f"{src}/viseme_windows.csv"); p = pd.read_csv(f"{src}/viseme_phones.csv")
out = []
for uid, g in w.groupby("uid", sort=False):
    ph = p[p.uid == uid].sort_values("start_s").to_dict("records")
    for a, b in zip(ph, ph[1:]):
        if 0 < b["start_s"] - a["end_s"] < GAP: a["end_s"] = b["start_s"]
    off = int(g.offset.iloc[0]); n = int(g.win.max()) + 1
    feats = viseme.window_features(ph, n + viseme.WIN + 50, off)
    g = g.copy()
    for i, r in g.iterrows():
        f = feats[int(r.win)] if int(r.win) < len(feats) else None
        if f is None: continue
        for k, v in f.items(): g.at[i, k] = v
    out.append(g)
os.makedirs(dst, exist_ok=True)
pd.concat(out).to_csv(f"{dst}/viseme_windows.csv", index=False); p.to_csv(f"{dst}/viseme_phones.csv", index=False)
