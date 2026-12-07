"""Contact sheet of random crops for a visual check (no clip leaves the HPC except as this PNG of mouths).

usage: python contact.py CROP_DIR OUT_PNG [N=48] [STATUS_GLOB: only clips marked ok there]
"""
import glob, random, sys
import numpy as np
import cv2

import csv
fs = sorted(glob.glob(sys.argv[1] + "/*.npz"))
if len(sys.argv) > 4:
    ok = {r["uid"] for f in glob.glob(sys.argv[1] + "/" + sys.argv[4]) for r in csv.DictReader(open(f)) if r["ok"] == "1"}
    fs = [f for f in fs if f.rsplit("/", 1)[1][:-4] in ok]
random.Random(0).shuffle(fs)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 48
tiles = []
for f in fs[:n]:
    z = np.load(f)["frames"]
    tiles.append(np.concatenate([z[0], z[len(z) // 2], z[-1]], 1))      # 48 x 288
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]
cv2.imwrite(sys.argv[2], np.concatenate(rows, 0))
print("wrote", sys.argv[2], len(fs), "crops available")
