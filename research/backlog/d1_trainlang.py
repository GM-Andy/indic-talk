"""D1 training-language part T for StableSyncNet (PREREG_FRAMING.md, D1), dev split.

T_L = gap_L(en-FT) - gap_L(ja-FT), paired by seed, averaged over seeds.
gap_L = (mean English score - mean L score) / English SD, in-sync clips (r100, shift 0).
Positive T: fine-tuning on Japanese leaves a smaller gap than fine-tuning on English,
i.e. part of the gap tracks the judge's training language. Share = T / public gap.
CIs: speaker bootstrap within language (B = 2000, seed 0), the same draw for every judge,
so the seed pairing and the judge contrast stay paired. Dev = speakers in judge_sample_devA.csv.

Usage: python d1_trainlang.py <dir with judges.csv, judges_ft_*.csv, asd.csv, preprocess.csv,
       judge_sample.csv, judge_sample_devA.csv> <out dir> [--split dev|all]
Seed 42 files: judges_ft_ja.csv (ja) and judges_ft_en.csv (en). Others: judges_ft_<lang>_s<seed>.csv.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SPLIT = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "dev"
OUT.mkdir(parents=True, exist_ok=True)
B, RNG = 2000, np.random.default_rng(0)
LANGS = ["ja", "hi", "ko", "zh"]


def load(path):
    j = pd.read_csv(path, dtype={"uid": str})
    j["score"] = pd.to_numeric(j.score, errors="coerce")
    j = j[(j.judge == "stable_syncnet") & (j.version == "r100") & (j.audio_shift == 0) & j.score.notna()]
    return j[["uid", "score"]]


judges = {"public": load(R / "judges.csv")}
for p in sorted(R.glob("judges_ft_*.csv")):
    m = re.fullmatch(r"judges_ft_(ja|en)(?:_s(\d+))?\.csv", p.name)
    if m:
        judges[f"{m[1]}_s{m[2] or 42}"] = load(p)
seeds = sorted({int(k.split("_s")[1]) for k in judges if k != "public"
                if f"ja_s{k.split('_s')[1]}" in judges and f"en_s{k.split('_s')[1]}" in judges})
print("judges:", {k: len(v) for k, v in judges.items()}, "| paired seeds:", seeds)
if not seeds:
    sys.exit("no seed has both ja-FT and en-FT scores")

asd = pd.read_csv(R / "asd.csv", dtype={"uid": str})
pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str})
drop = set(asd[asd.label_ai == "not_talking"].uid) | set(pre[pre.face_rate < 0.6].uid)
meta = pd.read_csv(R / "judge_sample.csv", dtype={"uid": str})
meta = meta[~meta.uid.isin(drop)].copy()
meta["speaker_id"] = meta.speaker_id.astype(str)
if SPLIT == "dev":
    dev = pd.read_csv(R / "judge_sample_devA.csv", dtype={"uid": str})
    meta = meta[meta.speaker_id.isin(set(dev.speaker_id.astype(str)))]
# keep clips scored by every judge, so all judges see the same clips
common = set(meta.uid)
for v in judges.values():
    common &= set(v.uid)
meta = meta[meta.uid.isin(common)]
wide = meta[["uid", "group", "speaker_id"]].copy()
for k, v in judges.items():
    wide = wide.merge(v.rename(columns={"score": k}), on="uid")
print(SPLIT, "clips:", len(wide), wide.group.value_counts().to_dict(),
      "speakers:", wide.speaker_id.nunique())


def gaps(df):
    en = df[df.group == "en"]
    out = {}
    for k in judges:
        mu, sd = en[k].mean(), en[k].std(ddof=1)
        for L in LANGS:
            out[(k, L)] = (mu - df.loc[df.group == L, k].mean()) / sd
    return out


def summarise(g):
    res = {}
    for L in LANGS:
        pub = g[("public", L)]
        per = [g[(f"en_s{s}", L)] - g[(f"ja_s{s}", L)] for s in seeds]
        res[L] = dict(gap_public=pub,
                      gap_jaFT=np.mean([g[(f"ja_s{s}", L)] for s in seeds]),
                      gap_enFT=np.mean([g[(f"en_s{s}", L)] for s in seeds]),
                      T=np.mean(per), share=np.mean(per) / pub if pub else np.nan,
                      **{f"T_s{s}": t for s, t in zip(seeds, per)})
    return res


pt = summarise(gaps(wide))
by = {s: g for s, g in wide.groupby("speaker_id")}
spk = {L: wide.loc[wide.group == L, "speaker_id"].unique() for L in ["en"] + LANGS}
draws = []
for _ in range(B):
    idx = [by[s] for L in spk for s in RNG.choice(spk[L], len(spk[L]))]
    draws.append(summarise(gaps(pd.concat(idx))))
rows = []
for L in LANGS:
    r = dict(split=SPLIT, lang=L, seeds=",".join(map(str, seeds)),
             n_clips=int((wide.group == L).sum()), n_speakers=len(spk[L]))
    for key, val in pt[L].items():
        d = np.array([x[L][key] for x in draws])
        r[key], r[key + "_lo"], r[key + "_hi"] = val, np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
    r["p_T_le_0"] = float(np.mean(np.array([x[L]["T"] for x in draws]) <= 0))
    rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(OUT / f"d1_trainlang_{SPLIT}.csv", index=False)
pd.set_option("display.width", 220)
cols = ["lang", "n_speakers", "gap_public", "gap_jaFT", "gap_enFT", "T", "T_lo", "T_hi", "share", "share_lo", "share_hi", "p_T_le_0"]
print(res[cols].round(3).to_string(index=False))
