"""Build pinned, Split-B-safe dev evaluation manifests (20 donors/clip) and matched MultiTalk train/val manifests."""
import argparse
import glob
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorsync.common import assert_no_split_b, seed_of, work_dir


def _assign_20_donors(df: pd.DataFrame, lang_col: str, spk_col: str, n_donors: int = 20) -> pd.DataFrame:
    df = df.copy()
    donors_list = []
    for r in df.itertuples():
        lang = getattr(r, lang_col)
        spk = str(getattr(r, spk_col))
        pool = df[(df[lang_col] == lang) & (df[spk_col].astype(str) != spk)]["uid"].tolist()
        if len(pool) < n_donors:
            raise RuntimeError(f"Not enough cross-speaker donors in {lang}: {len(pool)} < {n_donors}")
        rng = np.random.default_rng(seed_of("fs_donor20", r.uid))
        picks = rng.choice(pool, size=n_donors, replace=False)
        donors_list.append(";".join(picks))
    df["donors"] = donors_list
    return df


def _assign_calib_half(df: pd.DataFrame, lang_col: str, spk_col: str) -> pd.DataFrame:
    """Assign 50% of English speakers to calib=1 (for threshold fitting), rest to calib=0."""
    df = df.copy()
    en_spks = sorted(df[df[lang_col] == "en"][spk_col].astype(str).unique())
    rng = np.random.default_rng(0)
    cal_spks = set(rng.choice(en_spks, size=len(en_spks) // 2, replace=False))
    df["calib"] = np.where((df[lang_col] == "en") & (df[spk_col].astype(str).isin(cal_spks)), 1, 0)
    return df


def build_talkvid_eval(repo_root: Path, wdir: Path, out_dir: Path):
    js = pd.read_csv(repo_root / "hpc_next/results_hpc/judge_sample.csv", dtype=str)
    asd = pd.read_csv(repo_root / "hpc_next/results_hpc/asd.csv", dtype=str)
    pp = pd.read_csv(repo_root / "hpc_next/results_hpc/preprocess.csv", dtype=str)
    bad = set(asd[asd.label_ai == "not_talking"].uid) | set(pp[pp.face_rate.astype(float) < 0.6].uid)
    df = js[~js.uid.isin(bad)].copy()
    df["speaker_id"] = df["speaker_id"].str.replace(r"\.0$", "", regex=True)
    # Keep only clips present in both bk_versions (v_null, v_crf40) and bk_versions_dose (v_fps8, v_crf34, v_occ75, v_occfh50)
    keep = []
    for u in df.uid:
        ok = (
            (wdir / "versions" / u / "r100.mp4").exists()
            and (wdir / "bk_versions" / u / "v_null.mp4").exists()
            and (wdir / "bk_versions" / u / "v_crf40.mp4").exists()
            and (wdir / "bk_versions_dose" / u / "v_fps8.mp4").exists()
            and (wdir / "bk_versions_dose" / u / "v_crf34.mp4").exists()
            and (wdir / "bk_versions_dose" / u / "v_occ75.mp4").exists()
            and (wdir / "bk_versions_dose" / u / "v_occfh50.mp4").exists()
        )
        keep.append(ok)
    df = df[keep].reset_index(drop=True)
    df = df.rename(columns={"group": "lang"})
    df = _assign_calib_half(df, "lang", "speaker_id")
    df = _assign_20_donors(df, "lang", "speaker_id", n_donors=20)
    out = out_dir / "eval_talkvid.csv"
    df.to_csv(out, index=False)
    print(f"TalkVid eval: {len(df)} clips, langs={df.lang.value_counts().to_dict()}, calib={df.calib.value_counts().to_dict()}")
    return out


def build_vb2_eval(repo_root: Path, wdir: Path, out_dir: Path):
    vb2 = pd.read_csv(repo_root / "hpc_next/results_hpc/vb2_splitA_sample.csv", dtype=str)
    vb2 = vb2.rename(columns={"youtube_id": "speaker_id"})
    assert_no_split_b(vb2["speaker_id"].tolist(), "vb2")
    # Also cross-check against wave1_sample.csv if present on HPC
    w1_path = wdir / "vb2/dl/wave1_sample.csv"
    if w1_path.exists():
        w1 = pd.read_csv(w1_path, dtype=str)
        split_b = set(w1[w1["split"] == "B"]["uid"])
        if set(vb2["uid"]) & split_b:
            raise RuntimeError("Split B uid detected in vb2_splitA_sample!")
    keep = []
    for u in vb2.uid:
        d = wdir / "bk_versions_vb2dose" / u
        ok = all((d / f"{c}.mp4").exists() and (d / f"{c}.wav").exists() for c in ("v_null", "v_fps8", "v_crf34", "v_occ75", "v_occfh50"))
        keep.append(ok)
    df = vb2[keep].reset_index(drop=True)
    assert_no_split_b(df["speaker_id"].tolist(), "vb2")
    df = _assign_calib_half(df, "lang", "speaker_id")
    df = _assign_20_donors(df, "lang", "speaker_id", n_donors=20)
    out = out_dir / "eval_vb2_dev.csv"
    df.to_csv(out, index=False)
    print(f"VB2 Split-A Dev eval: {len(df)} clips, langs={df.lang.value_counts().to_dict()}, calib={df.calib.value_counts().to_dict()}")
    return out


def _probe_track(args):
    p, crop_dir = args
    bn = os.path.basename(p)
    stem = bn[:-4]  # mt_en_<ytid>_<clipidx>__t0
    lang = "en" if stem.startswith("mt_en_") else "ja"
    # Speaker proxy = YouTube video ID (e.g. mt_en_09UdFZcPdqs_0__t0 -> 09UdFZcPdqs)
    parts = stem.split("_")
    # Remove prefix mt, lang and suffix clipidx, "", tK
    # Format: mt_<lang>_<ytid_may_have_underscores>_<seg>__t<track>
    before_t = stem.rsplit("__t", 1)[0]
    yt_id = "_".join(before_t.split("_")[2:-1])
    # Prefer already-extracted course/mt/crops/mt_<lang>_<stem>.mp4 + .wav if present
    c_stem = os.path.join(crop_dir, f"mt_{lang}_{stem}")
    if os.path.exists(c_stem + ".mp4") and os.path.exists(c_stem + ".wav"):
        cap = cv2.VideoCapture(c_stem + ".mp4")
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return (stem, lang, yt_id, nf, c_stem + ".mp4", c_stem + ".wav")
    cap = cv2.VideoCapture(p)
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return (stem, lang, yt_id, nf, p, "")


def build_mt_train(wdir: Path, out_dir: Path, n_train_per_lang: int = 2000, n_val_per_lang: int = 200, min_frames: int = 56):
    tdir = wdir / "mt_train/tracks"
    crop_dir = str(wdir / "course/mt/crops")
    mp4s = sorted(glob.glob(str(tdir / "mt_en_*.mp4")) + glob.glob(str(tdir / "mt_ja_*.mp4")))
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = list(ex.map(_probe_track, [(p, crop_dir) for p in mp4s], chunksize=64))
    df = pd.DataFrame(rows, columns=["uid", "lang", "speaker_id", "frames", "video_path", "wav_path"])
    df = df[df.frames >= min_frames].reset_index(drop=True)
    print(f"MT eligible tracks (>= {min_frames} frames): {df.lang.value_counts().to_dict()}")

    # Speaker-disjoint val & matched-size train per language
    rng = np.random.default_rng(42)
    parts = []
    for lang in ("en", "ja"):
        sub = df[df.lang == lang].copy()
        spks = np.array(sorted(sub.speaker_id.unique()))
        rng.shuffle(spks)
        val_rows, tr_rows = [], []
        n_val, n_tr = 0, 0
        for spk in spks:
            s_df = sub[sub.speaker_id == spk]
            if n_val < n_val_per_lang:
                val_rows.append(s_df)
                n_val += len(s_df)
            elif n_tr < n_train_per_lang:
                tr_rows.append(s_df)
                n_tr += len(s_df)
            else:
                break
        v_df = pd.concat(val_rows, ignore_index=True).iloc[:n_val_per_lang].copy()
        t_df = pd.concat(tr_rows, ignore_index=True).iloc[:n_train_per_lang].copy()
        assert set(v_df.speaker_id).isdisjoint(set(t_df.speaker_id))
        v_df["split"] = "val"
        t_df["split"] = "train"
        parts.extend([t_df, v_df])
    full = pd.concat(parts, ignore_index=True)
    out = out_dir / "train_mt.csv"
    full.to_csv(out, index=False)
    print(full.groupby(["lang", "split"]).agg(clips=("uid", "count"), speakers=("speaker_id", "nunique")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "research/factorsync/manifests"))
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=200)
    ap.add_argument("--min_frames", type=int, default=56)
    a = ap.parse_args()
    wdir = work_dir()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo = Path(a.repo)
    files = [
        build_talkvid_eval(repo, wdir, out_dir),
        build_vb2_eval(repo, wdir, out_dir),
        build_mt_train(wdir, out_dir, a.n_train, a.n_val, a.min_frames),
    ]
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (out_dir / "checksums.json").write_text(json.dumps(hashes, indent=2))
    print("Checksums saved:", hashes)


if __name__ == "__main__":
    main()
