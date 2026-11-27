"""Build the rep_judges inputs for the VoxBlink2 sample (PREREG_VOXBLINK2.md), split A only.

usage: vb2_prep.py DATASET_DIR WAVE1_SAMPLE.csv CLIPS_OUT SAMPLE_OUT [FIXED_SAMPLE.csv]
With FIXED_SAMPLE (the committed hpc_next/results_hpc/vb2_splitA_sample.csv) the sample is taken as is, so
shards match the HPC's; clips are only linked. Keeps split A clips that downloaded (ok = 1), pass the language check (p_target >= 0.5) and have the face
box in frame (oob = 0). Split B clips are never read, linked or listed. youtube_id is set to the speaker id,
so rep_judges' swapped-audio partner is the next clip of the same language from a different speaker
(the prereg's "next speaker of the same language"). Rows are ordered by (lang, spk_rank, clip_k).
"""
import glob, os, sys
import pandas as pd

ds, wave1, clips, out = sys.argv[1:5]
if len(sys.argv) > 5:
    fx = pd.read_csv(sys.argv[5])
    assert fx.uid.str.startswith("vb2_").all()
    path = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{ds}/**/vb2_*.mp4", recursive=True)}
    miss = [u for u in fx.uid if u not in path]
    os.makedirs(clips, exist_ok=True)
    for u in fx.uid:
        if u in path and not os.path.lexists(f"{clips}/{u}.mp4"):
            os.symlink(path[u], f"{clips}/{u}.mp4")
    fx[~fx.uid.isin(miss)].to_csv(out, index=False)   # rep_judges also skips missing files, but partners must exist
    print("fixed sample:", len(fx), "missing clips:", len(miss), "per language:", fx.groupby("lang").size().to_dict())
    sys.exit(0)
s = pd.read_csv(wave1)
st = pd.read_csv(glob.glob(f"{ds}/**/download_status.csv", recursive=True)[0])
lid = pd.read_csv(glob.glob(f"{ds}/**/lid.csv", recursive=True)[0])
# the status file is appended to across retries: one row per clip, a success wins over earlier failures
st = st.sort_values(["uid", "ok"]).drop_duplicates("uid", keep="last")
lid = lid.drop_duplicates("uid", keep="last")
s = s[s.split == "A"].drop_duplicates("uid").merge(st[["uid", "ok", "oob"]], on="uid", how="left").merge(lid[["uid", "p_target"]], on="uid", how="left")
n0 = s.groupby("lang").size()
s = s[(s.ok == 1) & (s.p_target >= 0.5) & (s.oob == 0)].sort_values(["lang", "spk_rank", "clip_k"]).reset_index(drop=True)
path = {os.path.basename(p)[:-4]: p for p in glob.glob(f"{ds}/**/vb2_*.mp4", recursive=True)}
if os.environ.get("VB2_NO_FILE_CHECK") != "1":      # =1: list only (no clips on this machine)
    s = s[s.uid.isin(path)].reset_index(drop=True)
    os.makedirs(clips, exist_ok=True)
    for u in s.uid:
        d = f"{clips}/{u}.mp4"
        if not os.path.lexists(d):
            os.symlink(path[u], d)
r = pd.DataFrame(dict(uid=s.uid, lang=s.lang, tier=1, n_target=9999, youtube_id=s.spk))
r["rank"] = r.groupby("lang").cumcount()
r.to_csv(out, index=False)
print("split A listed per language:", n0.to_dict())
print("kept:", r.groupby("lang").size().to_dict(), "speakers:", s.groupby("lang").spk.nunique().to_dict())
assert not (s.split == "B").any()
