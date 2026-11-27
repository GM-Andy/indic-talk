"""DESIGN step 0 (CPU, research/backlog/DESIGN.md): freeze one pooled clip manifest.

Pools TalkVid (judge_sample.csv), MultiTalk (multitalk_clips.csv) and VoxBlink2 split A
(vb2_splitA_sample.csv) into one table: uid, dataset, lang, speaker_id, video_id, split.
split = dev if md5(dataset:speaker_id) is even else test (speaker-level, as everywhere else).
At most PER_SPK clips per speaker and N_SPK speakers per (dataset, lang), chosen by a seeded hash,
so the choice does not depend on any score. Only dev is scored while the design is being built;
test and the confirmation set are scored once, after the freeze commit.
Usage: python 50_design_manifest.py [OUT]
"""
import hashlib, sys
from pathlib import Path
import pandas as pd

R = Path(__file__).parent / "results_hpc"
PER_SPK, N_SPK = 2, 150
LANGS = ["en", "ja", "ko", "zh", "hi"]
h = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16)

tv = pd.read_csv(R / "judge_sample.csv", dtype=str)
tv = pd.DataFrame(dict(uid=tv.uid, dataset="talkvid", lang=tv.group, speaker_id=tv.speaker_id, video_id=tv.uid))
mt = pd.read_csv(R / "multitalk_clips.csv", dtype=str)
mt = pd.DataFrame(dict(uid=mt.uid, dataset="multitalk", lang=mt.group, speaker_id=mt.speaker_id,
                       video_id=mt.url.str.extract(r"v=([\w-]+)")[0]))
vb = pd.read_csv(R / "vb2_splitA_sample.csv", dtype=str)
vb = pd.DataFrame(dict(uid=vb.uid, dataset="voxblink2", lang=vb.lang, speaker_id=vb.uid.str.split("_").str[2],
                       video_id=vb.youtube_id))
m = pd.concat([tv, mt, vb], ignore_index=True)
m = m[m.lang.isin(LANGS)].dropna(subset=["speaker_id"]).drop_duplicates("uid")
m["speaker_id"] = m.speaker_id.str.replace(r"\.0$", "", regex=True)
m["split"] = ["dev" if h(f"{d}:{s}") % 2 == 0 else "test" for d, s in zip(m.dataset, m.speaker_id)]
m["_k"] = [h(f"clip:{u}") for u in m.uid]
m = m.sort_values("_k").groupby(["dataset", "speaker_id"]).head(PER_SPK)
spk = m.drop_duplicates(["dataset", "lang", "speaker_id"]).assign(_s=lambda d: [h(f"spk:{a}:{b}") for a, b in zip(d.dataset, d.speaker_id)])
keep = spk.sort_values("_s").groupby(["dataset", "lang", "split"]).head(N_SPK // 2)[["dataset", "lang", "speaker_id"]]
m = m.merge(keep, on=["dataset", "lang", "speaker_id"]).drop(columns="_k").sort_values(["dataset", "lang", "uid"])
out = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "design_manifest.csv"
m.to_csv(out, index=False)
print(out, len(m), "clips")
print(m[m.split == "dev"].groupby(["dataset", "lang"]).agg(clips=("uid", "size"), speakers=("speaker_id", "nunique")).unstack("lang").to_string())
