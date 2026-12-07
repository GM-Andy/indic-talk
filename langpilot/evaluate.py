"""Score the evaluation clips with trained pilot judges (research/langpilot/PREREG.md).

usage: python evaluate.py --crops DIR --utts UTTS_CSV --runs RUN_DIR[,RUN_DIR..] --out CSV
Per clip and run: the 31-point distance curve over audio offsets -15..+15 frames (video window t
against audio window t+k, averaged over t), then
  conf   = median(curve) - min(curve)   (SyncNet / LSE-C confidence)
  offset = argmin(curve) - 15           (0 = judged in sync)
  dist0  = curve at offset 0
Only role == eval rows are scored; clips that failed cropping are listed with ok = 0.
"""
import argparse, csv, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sync import SyncNet, clip_curve

ap = argparse.ArgumentParser()
ap.add_argument("--crops", required=True); ap.add_argument("--utts", required=True)
ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
rows = [r for r in csv.DictReader(open(a.utts)) if r["role"] == "eval"]
clips = {}
for r in rows:
    p = os.path.join(a.crops, f"{r['uid']}.npz")
    if os.path.exists(p):
        z = np.load(p); clips[r["uid"]] = (z["frames"], z["mel"])
print(f"{len(clips)} of {len(rows)} eval clips available", flush=True)
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "uid", "spk", "lang", "ok", "n_windows", "conf", "offset", "dist0", "dmin", "dmed"])
    for rd in a.runs.split(","):
        ck = torch.load(os.path.join(rd, "model.pt"), map_location=dev)
        m = SyncNet().to(dev); m.load_state_dict(ck["model"]); m.eval()
        name = os.path.basename(rd.rstrip("/"))
        for r in rows:
            if r["uid"] not in clips:
                w.writerow([name, r["uid"], r["spk"], r["lang"], 0, 0, "", "", "", "", ""]); continue
            d, n = clip_curve(m, *clips[r["uid"]], dev)
            if d is None:
                w.writerow([name, r["uid"], r["spk"], r["lang"], 0, n, "", "", "", "", ""]); continue
            w.writerow([name, r["uid"], r["spk"], r["lang"], 1, n, f"{np.median(d) - d.min():.5f}",
                        int(np.argmin(d)) - 15, f"{d[15]:.5f}", f"{d.min():.5f}", f"{np.median(d):.5f}"])
        print("scored", name, flush=True)
