"""Generator-ranking experiment, step 0 (CPU, run once before any generation): the face x donor design.

usage: python make_design.py SPLIT_A_TABLE DEV_SPEAKERS_CSV OUT_CSV [SEED=20261209]

Faces: one VoxBlink2 Split-A clip per dev speaker (the 75 per language that no judge in the study was
trained on), chosen by a seeded hash. Donors: within each language, speakers are put in a seeded order
and each face gets the audio of the next speaker's face clip (a cyclic shift, so every donor is another
speaker of the same language and every clip is used once as a face and once as a donor).
DEV_SPEAKERS_CSV: columns spk, lang (the pilot's role == eval speakers).
"""
import hashlib, sys
import pandas as pd

tab, devp, out = sys.argv[1:4]
seed = sys.argv[4] if len(sys.argv) > 4 else "20261209"
h = lambda s: int(hashlib.sha1(f"{seed}:{s}".encode()).hexdigest(), 16)
a = pd.read_csv(tab, dtype=str)
a["spk"] = a.cluster.str.replace("vb_spk", "", regex=False)
dev = pd.read_csv(devp, dtype=str)[["spk", "lang"]].drop_duplicates()
a = a.merge(dev, on=["spk", "lang"])
a["h"] = a.uid.map(h)
faces = a.sort_values("h").groupby("spk", as_index=False).head(1)
rows = []
for L, g in faces.groupby("lang"):
    g = g.assign(o=g.spk.map(h)).sort_values("o").reset_index(drop=True)
    for i, r in g.iterrows():
        d = g.iloc[(i + 1) % len(g)]
        rows.append(dict(face_uid=r.uid, lang=L, spk=r.spk, face_path=r.path,
                         donor_uid=d.uid, donor_spk=d.spk, donor_path=d.path))
D = pd.DataFrame(rows).sort_values(["lang", "face_uid"])
assert (D.spk != D.donor_spk).all() and D.face_uid.is_unique and D.donor_uid.is_unique
D.to_csv(out, index=False)
print(D.groupby("lang").size().to_dict())
