"""Dataset hygiene, Split-B1/B2 partitioning, and clean manifest builders."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def raw_speaker_id(spk: str) -> str:
    s = str(spk)
    for pref in ("voxblink2:", "vb2:", "vb2w2:", "vb2b:"):
        if s.startswith(pref):
            s = s[len(pref):]
    return s


def split_bucket(spk: str) -> int:
    """Deterministic 4-way hash bucket on raw VoxBlink2 speaker ID.

    Buckets 0, 2 -> Split-A (even parity, training + Split-A dev)
    Bucket  1    -> Split-B1 (confirmatory held-out test set for this paper)
    Bucket  3    -> Split-B2 (100% SEALED lockbox, never touched)
    """
    raw = raw_speaker_id(spk)
    return int(hashlib.sha1(raw.encode()).hexdigest(), 16) % 4


def is_vb2_id(s: str) -> bool:
    raw = raw_speaker_id(s)
    return raw.startswith("id") and raw[2:].isdigit()


def assert_no_split_b2(speakers, context: str = ""):
    """Fail immediately if any VoxBlink2 Split-B2 speaker (bucket == 3) appears."""
    leaks = [str(s) for s in set(speakers) if is_vb2_id(str(s)) and split_bucket(str(s)) == 3]
    assert not leaks, f"SPLIT-B2 LOCKBOX LEAK DETECTED ({context}): {leaks[:5]}"


def assert_split_a_only(speakers, context: str = ""):
    """Fail immediately if any Split-B speaker (bucket in {1, 3}) appears in training or dev."""
    leaks = [str(s) for s in set(speakers) if is_vb2_id(str(s)) and (split_bucket(str(s)) % 2 == 1)]
    assert not leaks, f"SPLIT-B LEAK DETECTED ({context}): {leaks[:5]}"


def deterministic_donors(df: pd.DataFrame, uid_col: str = "uid", spk_col: str = "speaker_id", lang_col: str = "lang", n_donors: int = 20) -> list[str]:
    by_ls: dict[str, dict[str, list[str]]] = {}
    for r in df.itertuples():
        u = getattr(r, uid_col)
        s = getattr(r, spk_col)
        lg = getattr(r, lang_col)
        by_ls.setdefault(lg, {}).setdefault(s, []).append(u)

    donors_col = []
    for r in df.itertuples():
        u = getattr(r, uid_col)
        s = getattr(r, spk_col)
        lg = getattr(r, lang_col)
        rng = np.random.default_rng(int(hashlib.md5(f"{u}:donors".encode()).hexdigest()[:8], 16))
        spks = sorted(sp for sp in by_ls[lg] if sp != s)
        if not spks:
            donors_col.append("")
            continue
        picks = rng.choice(spks, size=n_donors, replace=(len(spks) < n_donors))
        donors_col.append(";".join(str(rng.choice(sorted(by_ls[lg][sp]))) for sp in picks))
    return donors_col


def same_speaker_donors(df: pd.DataFrame, uid_col: str = "uid", spk_col: str = "speaker_id", lang_col: str = "lang", n_donors: int = 20) -> list[str]:
    """Donors from the same speaker's other clips in the same language (voice always matches the face).

    Used to test whether a judge rejects wrong audio by checking sync or by matching identity.
    Clips whose speaker has no other clip get an empty string.
    """
    by_sl: dict[tuple, list[str]] = {}
    for r in df.itertuples():
        by_sl.setdefault((getattr(r, spk_col), getattr(r, lang_col)), []).append(getattr(r, uid_col))
    out = []
    for r in df.itertuples():
        u = getattr(r, uid_col)
        pool = sorted(x for x in by_sl[(getattr(r, spk_col), getattr(r, lang_col))] if x != u)
        if not pool:
            out.append("")
            continue
        rng = np.random.default_rng(int(hashlib.md5(f"{u}:ssdonors".encode()).hexdigest()[:8], 16))
        out.append(";".join(str(x) for x in rng.choice(pool, size=n_donors, replace=(len(pool) < n_donors))))
    return out


def build_all_manifests(work_dir: Path, out_dir: Path) -> dict[str, Path]:
    """Create pinned manifests for Split-A training, Split-B1 holdout, Bilingual-B1, and ZeroShot-6Lang."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vb2_dev = pd.read_csv(work_dir / "factorsync/manifests/eval_vb2_dev.csv", dtype=str)
    dev_spks = {raw_speaker_id(s) for s in vb2_dev["speaker_id"]}

    # Also keep Split-A bilingual speakers disjoint from training just in case
    bil_spks = set()
    for bdir in (work_dir / "bil1_clips", work_dir / "bil2_clips"):
        if bdir.exists():
            for p in bdir.glob("*.mp4"):
                parts = p.stem.split("_")
                if len(parts) >= 3:
                    bil_spks.add(parts[2])

    # 1. train_split_a.csv: MultiTalk (EN+JA) + Split-A VoxBlink2 Wave-1/2 (EN, HI, JA)
    mt_df = pd.read_csv(work_dir / "factorsync/manifests/train_mt.csv", dtype=str)
    tr_rows = []
    for r in mt_df.itertuples():
        tr_rows.append(dict(
            uid=r.uid, source="multitalk", lang=r.lang, speaker_id=r.speaker_id,
            split=r.split, mp4_path=str(work_dir / "mt_train/clips" / f"{r.uid}.mp4"),
            cache_dir="mt",
        ))

    seen_vb2_spks = set()
    # Wave 1 EN + JA (exclude dev_spks and bil_spks)
    w1_dir = work_dir / "vb2/clips_flat"
    for p in sorted(w1_dir.glob("*.mp4")):
        _, lang, spk, _ = p.stem.split("_")
        if lang not in ("en", "ja") or spk in dev_spks or spk in bil_spks:
            continue
        if split_bucket(spk) % 2 != 0:
            continue
        seen_vb2_spks.add(spk)
        tr_rows.append(dict(
            uid=p.stem, source="vb2_w1", lang=lang, speaker_id=spk,
            split="val" if (hashlib.md5(spk.encode()).digest()[0] % 10 == 0) else "train",
            mp4_path=str(p), cache_dir="vb2_train_a",
        ))

    # Wave 2 EN + HI + JA (exclude dev_spks, bil_spks, keep Split-A only)
    w2_lid = pd.read_csv(work_dir / "vb2w2_lid.csv", dtype=str)
    for r in w2_lid.itertuples():
        if r.lid not in ("en", "hi", "ja"):
            continue
        mp4 = work_dir / "vb2w2_clips" / f"{r.uid}.mp4"
        if not mp4.exists():
            continue
        spk = next(x for x in r.uid.split("_") if x.startswith("id"))
        if spk in dev_spks or spk in bil_spks or split_bucket(spk) % 2 != 0:
            continue
        tr_rows.append(dict(
            uid=r.uid, source="vb2_w2", lang=r.lid, speaker_id=spk,
            split="val" if (hashlib.md5(spk.encode()).digest()[0] % 10 == 0) else "train",
            mp4_path=str(mp4), cache_dir="vb2_train_a",
        ))

    tr_df = pd.DataFrame(tr_rows)
    assert_split_a_only(tr_df["speaker_id"].unique(), "train_split_a")
    assert set(tr_df["speaker_id"].map(raw_speaker_id)).isdisjoint(dev_spks)
    p_train = out_dir / "train_split_a.csv"
    tr_df.to_csv(p_train, index=False)

    # 2. test_vb2_split_b1.csv: Wave 1 + Wave 2 bucket == 1 ONLY (strictly zero bucket 3)
    b1_rows = []
    seen_uids = set()
    for p in sorted(w1_dir.glob("*.mp4")):
        _, lang, spk, _ = p.stem.split("_")
        if split_bucket(spk) != 1 or p.stem in seen_uids:
            continue
        seen_uids.add(p.stem)
        b1_rows.append(dict(uid=p.stem, source="vb2_w1", lang=lang, speaker_id=spk, mp4_path=str(p)))

    for r in w2_lid.itertuples():
        if r.lid not in ("en", "hi", "ja", "ko"):
            continue
        uid = r.uid
        mp4 = work_dir / "vb2w2_clips" / f"{uid}.mp4"
        if not mp4.exists() or uid in seen_uids:
            continue
        spk = next(x for x in uid.split("_") if x.startswith("id"))
        if split_bucket(spk) != 1:
            continue
        seen_uids.add(uid)
        b1_rows.append(dict(uid=uid, source="vb2_w2", lang=r.lid, speaker_id=spk, mp4_path=str(mp4)))

    b1_df = pd.DataFrame(b1_rows)
    assert_no_split_b2(b1_df["speaker_id"].unique(), "test_vb2_split_b1")
    en_spks = sorted(b1_df[b1_df["lang"] == "en"]["speaker_id"].unique())
    cal_spks = set(en_spks[::3])  # 33% EN calibration speakers, 67% EN held-out
    b1_df["calib"] = np.where((b1_df["lang"] == "en") & (b1_df["speaker_id"].isin(cal_spks)), "1", "0")
    b1_df["donors"] = deterministic_donors(b1_df)
    p_b1 = out_dir / "test_vb2_split_b1.csv"
    b1_df.to_csv(p_b1, index=False)

    # 3. test_bilingual_b1.csv: same-speaker bilingual EN + non-EN pairs (bucket == 1 only)
    bil_rows = []
    for src_name in ("bil1_clips", "bil2_clips"):
        for p in sorted((work_dir / src_name).glob("*.mp4")):
            parts = p.stem.split("_")
            if len(parts) < 3:
                continue
            lang, spk = parts[1], parts[2]
            if split_bucket(spk) != 1:
                continue
            bil_rows.append(dict(uid=p.stem, source=src_name, lang=lang, speaker_id=spk, mp4_path=str(p)))
    bil_tmp = pd.DataFrame(bil_rows)
    # Retain speakers who actually appear in both EN and at least one non-EN language
    keep_spks = set()
    for spk, grp in bil_tmp.groupby("speaker_id"):
        lgs = set(grp["lang"])
        if "en" in lgs and len(lgs) >= 2:
            keep_spks.add(spk)
    bil_df = bil_tmp[bil_tmp["speaker_id"].isin(keep_spks)].reset_index(drop=True)
    assert_no_split_b2(bil_df["speaker_id"].unique(), "test_bilingual_b1")
    bil_df["calib"] = "0"
    bil_df["donors"] = deterministic_donors(bil_df)
    p_bil = out_dir / "test_bilingual_b1.csv"
    bil_df.to_csv(p_bil, index=False)

    # 4. test_zeroshot_6lang.csv: lang_clips (es, pt, ru, ar, fr, en) grouped by YouTube URL ID
    lang_map = {"nes": "es", "nen": "en", "npt": "pt", "nru": "ru", "nar": "ar", "nfr": "fr"}
    vid_by_uid = {}
    tsv = work_dir / "lang_list.tsv"
    if tsv.exists():
        for line in tsv.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                vid_by_uid[parts[0]] = parts[1].split("v=")[-1].split("&")[0]
    zs_rows = []
    for p in sorted((work_dir / "lang_clips").glob("*.mp4")):
        pref = p.stem.split("_")[0]
        if pref not in lang_map:
            continue
        lang = lang_map[pref]
        spk = vid_by_uid.get(p.stem, p.stem)
        zs_rows.append(dict(uid=p.stem, source="youtube_6lang", lang=lang, speaker_id=spk, mp4_path=str(p)))
    zs_df = pd.DataFrame(zs_rows)
    en_zs_spks = sorted(zs_df[zs_df["lang"] == "en"]["speaker_id"].unique())
    cal_zs = set(en_zs_spks[::3])
    zs_df["calib"] = np.where((zs_df["lang"] == "en") & (zs_df["speaker_id"].isin(cal_zs)), "1", "0")
    zs_df["donors"] = deterministic_donors(zs_df)
    p_zs = out_dir / "test_zeroshot_6lang.csv"
    zs_df.to_csv(p_zs, index=False)

    return {
        "train_split_a": p_train,
        "test_vb2_split_b1": p_b1,
        "test_bilingual_b1": p_bil,
        "test_zeroshot_6lang": p_zs,
    }
