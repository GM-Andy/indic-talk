"""Build test_bilingual_a.csv: bilingual VoxBlink2 speakers (same person in English and another language) from
hash buckets 0 and 2, who are in neither the training manifest nor the VoxBlink2 dev set.

Bucket-1 bilingual speakers are test_bilingual_b1.csv; bucket 3 (Split-B2) stays sealed. Bucket 0 and 2 hold the
Split-A pool, but scripts/train.py never saw these speakers: articsync/data.py removes every bilingual speaker from
training (bil_spks), and this script asserts that again against the pinned training and dev manifests.
Same recipe as test_bilingual_b1: every downloaded clip, speakers with English and at least one other language,
20 deterministic same-language donors. The language check (lid.csv) is applied at analysis time.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from articsync.data import deterministic_donors, raw_speaker_id, split_bucket

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
args = ap.parse_args()
W = Path(args.work)
man = W / "articsync_v3/manifests"
train_spk = {raw_speaker_id(s) for s in pd.read_csv(man / "train_split_a.csv", dtype=str)["speaker_id"]}
dev_spk = {raw_speaker_id(s) for s in pd.read_csv(W / "factorsync/manifests/eval_vb2_dev.csv", dtype=str)["speaker_id"]}

rows = []
for src in ("bil1_clips", "bil2_clips"):
    for p in sorted((W / src).glob("*.mp4")):
        parts = p.stem.split("_")
        if len(parts) < 3:
            continue
        lang, spk = parts[1], parts[2]
        if split_bucket(spk) not in (0, 2):
            continue
        rows.append(dict(uid=p.stem, source=src, lang=lang, speaker_id=spk, mp4_path=str(p)))
df = pd.DataFrame(rows)
keep = {s for s, g in df.groupby("speaker_id") if "en" in set(g["lang"]) and g["lang"].nunique() >= 2}
df = df[df["speaker_id"].isin(keep)].reset_index(drop=True)
leak = (set(df["speaker_id"]) & train_spk) | (set(df["speaker_id"]) & dev_spk)
assert not leak, f"bilingual-A speakers seen in training or dev: {sorted(leak)[:5]}"
df["calib"] = "0"
df["donors"] = deterministic_donors(df)
df.to_csv(man / "test_bilingual_a.csv", index=False)
print(f"test_bilingual_a.csv: {len(df)} clips, {df['speaker_id'].nunique()} speakers, {df['lang'].value_counts().to_dict()}")
