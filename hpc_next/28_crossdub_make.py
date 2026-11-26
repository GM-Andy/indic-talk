"""Cross-dub arm, step 1 (CPU): the 2x2 face-language x audio-language design list
(prereg research/backlog/PREREG_CROSSDUB.md).

usage: python 28_crossdub_make.py judge_sample.csv team_per_clip_hpc.csv VERSIONS_DIR CLIPS OUT_DIR [N_PER_LANG=60] [SEED=0]
For N_PER_LANG en and N_PER_LANG ja face clips (one per speaker, seeded), pick one en and one ja
donor audio (r100.wav of another speaker's clip, seeded). Every cell is generated, including
same-language cells, so no cell keeps its own original audio. Writes OUT_DIR/design.csv and the
5.2 s inputs: OUT_DIR/in/<face>.mp4 (25 fps, <= 720p, no audio) and OUT_DIR/in/<donor>.wav.
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

samp, team, VER, CLIPS, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
N = int(sys.argv[6]) if len(sys.argv) > 6 else 60
SEED = int(sys.argv[7]) if len(sys.argv) > 7 else 0
DUR = 5.2
(OUT / "in").mkdir(parents=True, exist_ok=True)
s = pd.read_csv(samp, dtype={"uid": str, "speaker_id": str})
t = pd.read_csv(team, dtype={"uid": str})
yid = dict(zip(t.uid, t.url.astype(str).str.extract(r"v=([\w-]{11})")[0].fillna(t.uid)))
s = s[s.group.isin(["en", "ja"])]
s = s[[(VER / u / "r100.wav").exists() and (CLIPS / f"{u}.mp4").exists() for u in s.uid]]
rng = np.random.default_rng(SEED)
faces = pd.concat([g.groupby("speaker_id").head(1).sample(frac=1, random_state=SEED).head(N)
                   for _, g in s.groupby("group")])
rows = []
for f in faces.itertuples():
    for L in ("en", "ja"):
        pool = s[(s.group == L) & (s.speaker_id != f.speaker_id)]
        d = pool.iloc[int(rng.integers(len(pool)))]
        rows.append(dict(uid=f"x{f.group}{L}_{f.uid}__{d.uid}", face=f.uid, face_lang=f.group,
                         face_speaker=f.speaker_id, donor=d.uid, audio_lang=L, audio_speaker=d.speaker_id,
                         cell=f"F{f.group}_A{L}", youtube_id=str(yid.get(f.uid, f.uid))))
d = pd.DataFrame(rows)
d.to_csv(OUT / "design.csv", index=False)
for u in d.face.unique():
    o = OUT / "in" / f"{u}.mp4"
    if not o.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(CLIPS / f"{u}.mp4"), "-t", str(DUR + 0.4),
                        "-r", "25", "-an", "-vf", "scale=-2:'min(720,ih)'", "-c:v", "libx264", "-crf", "16", str(o)], check=True)
for u in d.donor.unique():
    o = OUT / "in" / f"{u}.wav"
    if not o.exists():
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(VER / u / "r100.wav"), "-t", str(DUR),
                        "-ac", "1", "-ar", "16000", str(o)], check=True)
print(d.groupby("cell").size().to_dict(), "faces", d.face.nunique(), "donors", d.donor.nunique())
