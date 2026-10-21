"""Stage 2: per-language judge reliability from cached embeddings.

Outputs in --out:
  clips.csv      one row per clip: language, native lag, Sync-C, LSE-D, face size, voiced share
  windows.csv    one row per (clip, window width, shift, window): offset recovery
  disc.csv       one row per (clip, window, pair): confidence for true vs other-clip audio
  summary.json   per-language metrics with clip-level bootstrap 95% CIs and differences vs --ref
  summary.md     the same as a readable table
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipaudit import offsets, stats  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--emb", required=True, help="directory of <clip_id>.npz from embed_clips.py")
    p.add_argument("--out", required=True)
    p.add_argument("--ref", default="English")
    p.add_argument("--widths", default="13,25,50")
    p.add_argument("--min-clips", type=int, default=5, help="skip languages with fewer usable clips")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    widths = tuple(int(w) for w in args.widths.split(","))

    meta = {r["clip_id"]: r for r in csv.DictReader(open(args.manifest))}
    data = {}
    for f in sorted(glob.glob(os.path.join(args.emb, "*.npz"))):
        cid = os.path.basename(f)[:-4]
        if cid in meta:
            z = np.load(f)
            data[cid] = {k: z[k] for k in z.files}
    by_lang = {}
    for cid in data:
        by_lang.setdefault(meta[cid]["language"], []).append(cid)

    clip_rows, win_rows, disc_rows = [], [], []
    for lang, cids in sorted(by_lang.items()):
        for cid in cids:
            z = data[cid]
            v, a = z["v"].astype(np.float32), z["a"].astype(np.float32)
            d_native = -int(z["offset"])
            clip_rows.append({"clip_id": cid, "language": lang, "speaker": meta[cid].get("speaker", cid),
                              "d_native": d_native, "sync_c": float(z["sync_c"]), "lse_d": float(z["lse_d"]),
                              "face_px": float(z["face_px"]), "voiced": float(z["voiced"].mean()),
                              "mouth_motion": float(z["mouth_motion"]) if "mouth_motion" in z else float("nan"),
                              "n_emb": len(v)})
            for r in offsets.shift_test(v, a, d_native, z["voiced"], widths=widths):
                win_rows.append({"clip_id": cid, "language": lang, **r})
            others = [data[o]["a"].astype(np.float32) for o in cids if o != cid]
            if others:
                for r in offsets.discrimination_pairs(v, a, others, d_native, z["voiced"], rng):
                    disc_rows.append({"clip_id": cid, "language": lang, **r})

    for name, rows in (("clips", clip_rows), ("windows", win_rows), ("disc", disc_rows)):
        if rows:
            with open(os.path.join(args.out, f"{name}.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    summary = stats.summarize(clip_rows, win_rows, disc_rows, widths, args.ref, args.min_clips, rng)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    md = stats.to_markdown(summary, widths, args.ref)
    open(os.path.join(args.out, "summary.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
