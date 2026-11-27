"""Turn 20_more_judges.py output (judges_extra*.csv: uid, version, audio_shift, judge, score, ...) into the
rep_judges layout that vb2_analyse.py reads. r100 at shift 0 -> pair true, swap at shift 0 -> pair swap.
Clips with no scored true row are dropped; a 'timing' row per clip gives face_rate (min over judges that report it) and n_frames=999
(the clip passed the face track in colab/vb2_versions.py, the same rule as rep_judges).
usage: python vb2_extra_adapt.py SAMPLE_CSV OUT_CSV judges_extra_s0.csv ..."""
import sys
import pandas as pd
s = pd.read_csv(sys.argv[1], dtype={"uid": str})[["uid", "lang"]]
d = pd.concat([pd.read_csv(f, dtype={"uid": str}) for f in sys.argv[3:]])
d = d[d.audio_shift.astype(float) == 0].copy()
d["score"] = pd.to_numeric(d.score, errors="coerce")
d["pair"] = d.version.map({"r100": "true", "swap": "swap"})
d = d.dropna(subset=["pair"]).merge(s, on="uid")
t = d.groupby("uid").agg(face_rate=("face_rate", "min")).reset_index()
t["face_rate"] = t.face_rate.fillna(1.0)
t = t.assign(judge="timing", pair="true", n_frames=999, score=0.0).merge(s, on="uid")
out = pd.concat([d[["uid", "lang", "pair", "judge", "score"]], t[["uid", "lang", "pair", "judge", "score", "face_rate", "n_frames"]]])
out.to_csv(sys.argv[2], index=False)
print(d.groupby(["judge", "pair"]).score.agg(["count", lambda x: x.notna().sum()]).rename(columns={"<lambda_0>": "valid"}))
