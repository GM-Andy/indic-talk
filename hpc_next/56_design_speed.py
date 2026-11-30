"""Speed edits of the design clips (articulation arm, PREREG_FRAMING D1).
Reads OUT_VERSIONS/<uid>/r100.{mp4,wav} (aligned crops), writes s<NNN>.{mp4,wav} where NNN = round(100*f):
video and audio sped by the same factor f (frame sampling plus ffmpeg atempo, pitch kept), so sync is preserved.
f < 1 is slower: the result is cut to 125 frames / 5.0 s. f > 1 is faster: the result is shorter (125/f frames).
Env: VERSIONS_DIR, SAMPLE (csv with uid), FACTORS (default 0.76,0.87,1.15,1.32), SHARD i/n, LIMIT. Resumable."""
import os, subprocess, sys
from pathlib import Path
import pandas as pd

V = Path(os.environ["VERSIONS_DIR"])
F = [float(x) for x in os.environ.get("FACTORS", "0.76,0.87,1.15,1.32").split(",")]
s = pd.read_csv(os.environ["SAMPLE"], dtype=str).drop_duplicates("uid").reset_index(drop=True)
if os.environ.get("SHARD"):
    i, n = (int(t) for t in os.environ["SHARD"].split("/")); s = s[s.index % n == i]
if int(os.environ.get("LIMIT", "0")):
    s = s.head(int(os.environ["LIMIT"]))
ok = bad = 0
for u in s.uid:
    d = V / u
    if not (d / "r100.mp4").exists() or not (d / "r100.wav").exists():
        bad += 1; continue
    for f in F:
        tag = f"s{int(round(100 * f)):03d}"
        if (d / f"{tag}.mp4").exists() and (d / f"{tag}.wav").exists():
            continue
        dur = min(5.0, 5.0 / f)
        a = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / "r100.mp4"), "-an",
                            "-vf", f"setpts=PTS/{f},fps=25", "-t", f"{dur:.3f}", "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", str(d / f"{tag}.mp4")], capture_output=True)
        b = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(d / "r100.wav"),
                            "-af", f"atempo={f}", "-t", f"{dur:.3f}", "-ar", "16000", "-ac", "1", str(d / f"{tag}.wav")],
                           capture_output=True)
        if a.returncode or b.returncode:
            print("FAIL", u, tag, (a.stderr + b.stderr)[-200:], file=sys.stderr); bad += 1
        else:
            ok += 1
print("edited", ok, "failed or missing", bad, "of", len(s), "clips")
