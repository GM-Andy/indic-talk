"""Make a tiny fake dataset in the exact input schema of 05_analyse.py.

Used only to smoke-test the analysis on a laptop. No real clip or judge is involved;
every number is generated from a simple model so the tables and plots can be checked
for shape and for obvious bugs.

Usage: python make_fake_data.py [--out DIR] [--clips-per-lang 8]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ["en", "ja", "ko", "zh", "hi"]
JUDGES = ["syncnet_v2", "stable_syncnet", "synchformer"]
VERSIONS = ["r076", "r087", "r100", "r115", "r132", "r1null",
            "k070", "k100", "k140", "k1null"]
SHIFTS = [0, -1, -2, -5, 1, 2, 5]
BASE = {"en": 0.62, "ja": 0.47, "ko": 0.55, "zh": 0.54, "hi": 0.52}
COUP = {"en": 0.30, "ja": 0.20, "ko": 0.26, "zh": 0.25, "hi": 0.24}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "fake"))
    ap.add_argument("--clips-per-lang", type=int, default=8)
    a = ap.parse_args()
    R = Path(a.out)
    (R / "results").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    rows, clips = [], []
    for lang in LANGS:
        for i in range(a.clips_per_lang):
            spk = f"{lang}_spk{i // 2}"          # two clips per speaker
            uid = f"{lang}_{i:03d}"
            base = BASE[lang] * rng.lognormal(0, 0.10)
            cou = COUP[lang] + rng.normal(0, 0.03)
            clips.append(dict(
                clip_id=uid, uid=uid, language=lang, group=lang, speaker_id=spk,
                **{"LSE-C": 4.5 + (base - 0.5) * 8 + rng.normal(0, 0.8),
                   "LSE-D": 8.5 - (base - 0.5) * 3},
                offset=float(rng.choice([0, 1, 2, 3, 5, 8])),
                offset_rel=0.0, rejected=False, annotation="",
                url=f"https://youtu.be/fake{uid}", seg_start=0.0, seg_end=8.0,
                fps=float(rng.choice([25, 30, 60])), gender=rng.choice(["Male", "Female"]),
                age=rng.choice(["19-30", "31-45"]), dover=float(rng.uniform(5, 10)),
                face_size_rel=float(rng.uniform(0.08, 0.3)), speech_frac=0.95,
                base_lip=base, base_cou=cou))
    meta = pd.DataFrame(clips)
    mcols = ["clip_id", "uid", "language", "group", "speaker_id", "LSE-C", "LSE-D", "offset",
             "offset_rel", "rejected", "annotation", "url", "seg_start", "seg_end", "fps",
             "gender", "age", "dover", "face_size_rel", "speech_frac"]
    meta[mcols].to_csv(R / "team_per_clip.csv", index=False)

    for r in meta.itertuples():
        for v in VERSIONS:
            kind = "T1" if v.startswith("r") else "T2"
            lvl = 1.0 if v.endswith("null") else int(v[1:]) / 100
            null = v.endswith("null")
            speed = r.base_lip * (1.0 if kind == "T2" else lvl) * \
                (1.0 if kind == "T2" else 1.0)
            if kind == "T2":
                speed = r.base_lip * lvl
            cou = np.clip(r.base_cou + 0.15 * np.log(max(speed, 0.05) / 0.55), -0.2, 0.95)
            for shift in SHIFTS:
                for judge in JUDGES:
                    if judge == "synchformer":
                        s = 0.55 + 0.25 * (speed - 0.55) - 0.02 * abs(shift) + rng.normal(0, .04)
                        s = float(np.clip(s, 0.001, 0.999))
                    else:
                        s = (3.0 + 6.0 * (speed - 0.55) + (cou - 0.25) * 2
                             - 0.05 * abs(shift) + rng.normal(0, 0.35)
                             - (0.4 if r.group == "ja" else 0.0))
                    rows.append(dict(uid=r.uid, version=v, audio_shift=shift, judge=judge,
                                     score=s,
                                     pred_offset=shift + (rng.normal(0, 1.2) if shift == 0
                                                          else rng.normal(0, 0.8)),
                                     p_true=s if judge == "synchformer" else np.nan,
                                     lip_speed_mp=speed, coupling_mp=cou,
                                     lip_speed_fan=speed * rng.lognormal(0, 0.08),
                                     coupling_fan=cou + rng.normal(0, 0.05)))
    pd.DataFrame(rows).to_csv(R / "results" / "judges.csv", index=False)

    ph = meta[["uid", "language"]].copy()
    ph["syll_rate"] = rng.normal(5.0, 0.6, len(ph))
    ph["labial_share"] = rng.uniform(0.05, 0.25, len(ph))
    ph["rounding_share"] = rng.uniform(0.10, 0.40, len(ph))
    ph.to_csv(R / "results" / "phonetic.csv", index=False)

    asd = meta[["uid", "language"]].copy()
    asd["active_share"] = rng.uniform(0.6, 0.99, len(asd))
    asd.loc[asd.index[:2], "active_share"] = 0.2            # two clips get excluded
    asd["label_ai"] = np.where(asd.active_share >= 0.5, "talking", "not_talking")
    asd.to_csv(R / "results" / "asd.csv", index=False)

    pre = meta[["uid"]].copy()
    pre["fps"] = meta.fps.values
    pre["frames"] = 200
    pre["face_rate"] = rng.uniform(0.75, 0.99, len(pre))
    pre["bitrate"] = rng.uniform(3e5, 2e6, len(pre))
    pre.to_csv(R / "results" / "preprocess.csv", index=False)
    print(f"fake data in {R}: {len(rows)} judge rows, {len(meta)} clips")


if __name__ == "__main__":
    main()
