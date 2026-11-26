"""New-language arm (research/backlog/PREREG_LANGS.md): speaker-balanced TalkVid sample of the
languages the 577-clip run did not cover (es, pt, ru, fr, ar) plus a fresh English reference.
Same rules as 23_yield_sample.py, plus at most MAX_PER_SPK clips per speaker.

usage: python 26_lang_sample.py filtered_video_clips.json out.csv [N_PER_LANG=300] [SEED=1] [MAX_PER_SPK=4]
Input: data/filtered_video_clips.json from huggingface.co/datasets/FreedomIntelligence/TalkVid.
Clips of at least 8.5 s. Speakers are visited round robin in a seeded random order, with a
seeded random clip order inside each speaker, so the sample spreads over as many speakers as
the language has. Segment rule as team_per_clip.csv: [start + 0.25 s, start + 8.25 s].
Output columns match replication/rep_judges.py (uid, lang, tier, n_target, youtube_id, rank)
plus clip_id, speaker_id, url, seg_start, seg_end, in_team_table.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

src, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1
MAXS = int(sys.argv[5]) if len(sys.argv) > 5 else 4
LANGS = {"English": "en", "Spanish": "es", "Portuguese": "pt", "Russian": "ru", "French": "fr", "Arabic": "ar"}
team = Path(__file__).resolve().parent.parent / "team_per_clip.csv"
known = set(pd.read_csv(team).clip_id) if team.exists() else set()

rows = []
for x in json.load(open(src)):
    lang = LANGS.get(x["info"].get("Language"))
    if not lang or x["end-time"] - x["start-time"] < 8.5:
        continue
    url = x["info"]["Video Link"]
    yid = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", url)
    rows.append(dict(clip_id=x["id"], lang=lang, speaker_id=str(x["info"]["Person ID"]),
                     youtube_id=yid.group(1) if yid else "", url=url,
                     seg_start=x["start-time"] + 0.25, seg_end=x["start-time"] + 8.25))
d = pd.DataFrame(rows)
d = d[d.youtube_id != ""]
rng = np.random.default_rng(SEED)
picked = []
for lang, g in sorted(d.groupby("lang")):
    spk = list(g.speaker_id.unique()); rng.shuffle(spk)
    pools = {s: list(rng.permutation(g.index[g.speaker_id == s].values))[:MAXS] for s in spk}
    take = []
    while len(take) < N and any(pools.values()):
        for s in spk:
            if pools[s] and len(take) < N:
                take.append(pools[s].pop())
    t = d.loc[take].copy()
    t["rank"] = range(len(t))
    t["uid"] = [f"n{lang}_{i:04d}" for i in range(len(t))]
    picked.append(t)
    print(lang, "clips", len(g), "speakers", len(spk), "-> sampled", len(t),
          "speakers", t.speaker_id.nunique(), flush=True)
s = pd.concat(picked)
s["tier"], s["n_target"], s["in_team_table"] = 1, N, s.clip_id.isin(known)
cols = ["uid", "lang", "tier", "n_target", "youtube_id", "rank", "clip_id", "speaker_id", "url",
        "seg_start", "seg_end", "in_team_table"]
s[cols].to_csv(out, index=False, float_format="%.3f")
