"""DESIGN human check: blind frame-step labelling sheet.

Usage: python 52_label_sheet.py MANIFEST OUT_DIR [N_PER_LANG=40]
Draws N clips per language (stratified over datasets, seeded hash only, so no judge score or reference value
influences the draw), shuffles them, gives each a blind id and writes
  OUT_DIR/label_sheet.csv   what the annotator fills in (blind id, clip file name, empty columns)
  OUT_DIR/label_key.csv     blind id -> uid, dataset, lang (keep away from the annotator until labels are in)
  OUT_DIR/INSTRUCTIONS.md   how to label
The clips themselves (design_versions/<uid>/r100.mp4 and r100.wav, merged into <blind>.mp4) are staged by
a separate step on the cluster and never committed.
"""
import hashlib, sys
from pathlib import Path
import pandas as pd

man, out = pd.read_csv(sys.argv[1], dtype=str), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
h = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
pick = []
for lg, g in man.groupby("lang"):
    g = g.assign(_k=[h("label:" + u) for u in g.uid]).sort_values("_k")
    per = max(1, n // g.dataset.nunique()); got = g.groupby("dataset").head(per)
    pick.append(pd.concat([got, g[~g.uid.isin(got.uid)]]).head(n))     # top up if a dataset is short
s = pd.concat(pick).assign(_k=lambda d: [h("order:" + u) for u in d.uid]).sort_values("_k").reset_index(drop=True)
s["blind"] = [f"L{i:03d}" for i in range(len(s))]
s[["blind", "uid", "dataset", "lang"]].to_csv(out / "label_key.csv", index=False)
sheet = pd.DataFrame(dict(blind=s.blind, file=s.blind + ".mp4"))
for c in ("closure1_frame", "sound1_frame", "offset_frames", "confidence_1to3", "notes"):
    sheet[c] = ""
sheet.to_csv(out / "label_sheet.csv", index=False)
(out / "INSTRUCTIONS.md").write_text("""# Frame-step sync labelling (about 3 hours for 200 clips)

You see short face clips with sound. For each clip in label_sheet.csv:
1. Open the clip in a player that steps one frame at a time (VLC: press E; mpv: the . and , keys). The clips run at 25 frames per second.
2. Find a clear lip closure, a p, b or m sound (lips pressed together). Write the frame number where the lips first touch in closure1_frame.
3. Play the same moment with sound and find the frame where you hear the burst or hum of that sound. Use the player's audio waveform, or Audacity on the wav, to find it. Write it in sound1_frame.
4. offset_frames = closure1_frame minus sound1_frame (positive: lips close after the sound). Repeat with a second closure if you can and write the average.
5. confidence_1to3: 1 = could not tell, 3 = sure. Skip clips with no visible closure (write nothing, add a note).
Rules: do not look at any model scores or the label key. Do not label the same clip twice in a row; take breaks. Label in order.
""")
print(len(s), "clips;", s.groupby("lang").size().to_dict())
