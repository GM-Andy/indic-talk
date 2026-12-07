"""Head, objective and scoring ladder on the same encoders (PREREG_ENCODER_DESIGN.md, amendment).

Reads clip_scores_<ds>_<arm>.csv written by scripts/evaluate.py --save_clip_scores. For each arm, scores
are averaged over seeds per clip; the threshold accepts 1% of held-out English wrong-speaker pairs in the
same condition; false rejection (FRR) is the share of held-out in-sync clips below it. G = FRR on
non-English clips minus FRR on English clips. Intervals: speaker-clustered bootstrap (1,000 resamples),
paired across arms (the same speakers in each resample), with the threshold recomputed in each resample.

Outputs ladder_<ds>_<cond>.csv (one row per arm) and ladder_steps_<ds>_<cond>.csv (paired differences).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LADDER = [  # (step name, from arm, to arm): positive = the step lowers false rejection
    ("scoring (Synchformer head)", "SF-ML", "SF-ML+LO"),
    ("objective (Synchformer head)", "SF-ML+LO", "SF-ML-Obj"),
    ("architecture", "SF-ML-Obj", "BiEncoder-1D"),
    ("all of ArticSync vs Synchformer head", "SF-ML", "BiEncoder-1D"),
    ("scoring (SyncNet head)", "SN-ML", "SN-ML+LO"),
    ("all of ArticSync vs SyncNet head", "SN-ML", "BiEncoder-1D"),
    ("scoring (Synchformer head, shift-then-encode)", "SF-ML-WS", "SF-ML-WS+LO"),
    ("objective (Synchformer head, shift-then-encode)", "SF-ML-WS+LO", "SF-ML-Obj-WS"),
    ("architecture (shift-then-encode baseline)", "SF-ML-Obj-WS", "BiEncoder-1D"),
    ("all of ArticSync vs Synchformer head, shift-then-encode", "SF-ML-WS", "BiEncoder-1D"),
    ("all of ArticSync vs SyncNet head, shift-then-encode", "SN-ML-WS", "BiEncoder-1D"),
    ("objective (Synchformer two-stage recipe)", "SF-ML-WS2", "SF-ML-Obj-WS"),
    ("all of ArticSync vs Synchformer two-stage recipe", "SF-ML-WS2", "BiEncoder-1D"),
    ("stage-1 alignment (Synchformer head)", "SF-ML-WS", "SF-ML-WS2"),
    ("architecture, both shift-then-encode", "SF-ML-Obj-WS", "BiEncoder-1D-WS"),
    ("all of ArticSync vs Synchformer head, both shift-then-encode", "SF-ML-WS", "BiEncoder-1D-WS"),
    ("all of ArticSync vs SyncNet head, both shift-then-encode", "SN-ML-WS", "BiEncoder-1D-WS"),
    ("ArticSync: shift-then-encode vs slicing", "BiEncoder-1D", "BiEncoder-1D-WS"),
    ("ArticSync head vs released Synchformer, Synchformer LRS3 encoders", "synchformer_lrs3_p0", "BiEncoder-1D-SFEnc-LRS3"),
    ("ArticSync head vs released Synchformer, Synchformer AudioSet encoders", "synchformer_as_p0", "BiEncoder-1D-SFEnc-AS"),
    ("Synchformer head vs ArticSync head, Synchformer LRS3 encoders", "SF-SFEnc-LRS3", "BiEncoder-1D-SFEnc-LRS3"),
    ("Synchformer head vs ArticSync head, Synchformer AudioSet encoders", "SF-SFEnc-AS", "BiEncoder-1D-SFEnc-AS"),
    ("shift-then-encode vs slicing (Synchformer head)", "SF-ML", "SF-ML-WS"),
    ("shift-then-encode vs slicing (SyncNet head)", "SN-ML", "SN-ML-WS"),
    ("retrained vs released Synchformer (LRS3)", "synchformer_lrs3_p0", "SF-ML"),
    ("retrained vs released SyncNet", "stock_syncnet", "SN-ML"),
    # Encoder swap (ArticSync head): one encoder at a time from multilingual to English-only
    ("speech encoder to English-only (lips: VTP + MultiVSR)", "BiEncoder-1D", "BiEncoder-1D-SpEN"),
    ("lip encoder to English-only VTP (speech: MMS)", "BiEncoder-1D", "BiEncoder-1D-VTPOnly"),
    ("speech encoder to English-only (lips: VTP only)", "BiEncoder-1D-VTPOnly", "BiEncoder-1D-AllEN"),
    ("lip encoder to English-only VTP (speech: English-only)", "BiEncoder-1D-SpEN", "BiEncoder-1D-AllEN"),
    ("both encoders to English-only", "BiEncoder-1D", "BiEncoder-1D-AllEN"),
    ("English speech encoder: wav2vec 2.0 vs HuBERT", "BiEncoder-1D-AllEN", "BiEncoder-1D-AllEN-HuBERT"),
    ("lip encoder: drop English-only VTP (speech: MMS)", "BiEncoder-1D", "BiEncoder-1D-NoVTP"),
]


def load_arm(d: Path, ds: str, arm: str, cond: str) -> pd.DataFrame | None:
    p = d / f"clip_scores_{ds}_{arm}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"uid": str, "speaker_id": str, "lang": str, "calib": str, "swp": str})
    df = df[df["cond"] == cond]
    if df.empty:
        return None
    pos = df.groupby("uid")["pos"].mean()
    # wrong-speaker scores: average over seeds per (clip, donor index)
    sw = {}
    for uid, g in df[df["lang"] == "en"].groupby("uid"):
        arrs = [np.array([float(x) for x in str(s).split(";") if x not in ("", "nan")]) for s in g["swp"].fillna("")]
        arrs = [a for a in arrs if len(a)]
        if arrs:
            n = min(len(a) for a in arrs)
            sw[uid] = np.mean([a[:n] for a in arrs], axis=0)
    meta = df.drop_duplicates("uid").set_index("uid")[["speaker_id", "lang", "calib"]]
    out = meta.join(pos)
    out["swp"] = [sw.get(u) for u in out.index]
    out["n_seeds"] = df.groupby("uid")["seed"].nunique().reindex(out.index).values
    return out


def metrics(tab: pd.DataFrame, rows: np.ndarray, langs: list[str]) -> dict:
    t = tab.iloc[rows]
    en = t[t["lang"] == "en"]
    sw = np.concatenate([a for a in en["swp"] if a is not None and len(a)]) if len(en) else np.array([])
    if len(sw) == 0:
        return {}
    tau = np.quantile(sw, 0.99)
    rej = (t["pos"].to_numpy() < tau).astype(float)
    lg = t["lang"].to_numpy()
    m = {"frr_pooled": 100 * rej.mean(), "frr_en": 100 * rej[lg == "en"].mean() if (lg == "en").any() else np.nan}
    m["frr_nonen"] = 100 * rej[lg != "en"].mean() if (lg != "en").any() else np.nan
    m["G"] = m["frr_nonen"] - m["frr_en"]
    for l in langs:
        m[f"frr_{l}"] = 100 * rej[lg == l].mean() if (lg == l).any() else np.nan
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with clip_scores_*.csv")
    ap.add_argument("--ds", required=True)
    ap.add_argument("--cond", default="v_null")
    ap.add_argument("--arms", default="BiEncoder-1D,BiEncoder-1D-WS,BiEncoder-1D-SFEnc-LRS3,BiEncoder-1D-SFEnc-AS,SF-SFEnc-LRS3,SF-SFEnc-AS,SF-ML,SF-ML+LO,SF-ML-Obj,SN-ML,SN-ML+LO,SF-ML-WS,SF-ML-WS+LO,SF-ML-Obj-WS,SN-ML-WS,SN-ML-WS+LO,SF-ML-WS2,SF-ML-WS2+LO,BiEncoder-1D-SFEnc-LRS3,BiEncoder-1D-SFEnc-AS,SF-SFEnc-LRS3,SF-SFEnc-AS,synchformer_lrs3_p0,synchformer_as_p0,stock_syncnet,BiEncoder-1D-SpEN,BiEncoder-1D-VTPOnly,BiEncoder-1D-AllEN,BiEncoder-1D-AllEN-HuBERT,BiEncoder-1D-NoVTP")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    d = Path(args.dir)
    out = Path(args.out) if args.out else d

    tabs = {a: load_arm(d, args.ds, a, args.cond) for a in args.arms.split(",")}
    tabs = {a: t for a, t in tabs.items() if t is not None}
    print(f"arms found: {list(tabs)}", flush=True)
    common = set.intersection(*(set(t.index) for t in tabs.values()))
    tabs = {a: t.loc[sorted(common)] for a, t in tabs.items()}
    ref = next(iter(tabs.values()))
    held = ref["calib"].astype(str).to_numpy() != "1"
    tabs = {a: t[held] for a, t in tabs.items()}
    ref = next(iter(tabs.values()))
    langs = sorted(ref["lang"].unique())
    spk = ref["speaker_id"].to_numpy()
    uniq = np.unique(spk)
    by_spk = {s: np.where(spk == s)[0] for s in uniq}
    print(f"[{args.ds} {args.cond}] {len(ref)} held-out clips, {len(uniq)} speakers, arms {list(tabs)}", flush=True)

    allrows = np.arange(len(ref))
    point = {a: metrics(t, allrows, langs) for a, t in tabs.items()}
    rng = np.random.default_rng(0)
    boots = {a: [] for a in tabs}
    for _ in range(args.n_boot):
        rows = np.concatenate([by_spk[s] for s in rng.choice(uniq, size=len(uniq), replace=True)])
        for a, t in tabs.items():
            boots[a].append(metrics(t, rows, langs))

    keys = ["frr_pooled", "frr_en", "frr_nonen", "G"] + [f"frr_{l}" for l in langs]
    rows = []
    for a in tabs:
        r = {"arm": a, "n_clips": len(ref), "n_seeds": int(np.nanmax(tabs[a]["n_seeds"]))}
        for k in keys:
            b = np.array([x.get(k, np.nan) for x in boots[a]], float)
            r[k] = point[a].get(k, np.nan)
            r[f"{k}_lo"], r[f"{k}_hi"] = np.nanpercentile(b, [2.5, 97.5])
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / f"ladder_{args.ds}_{args.cond}.csv", index=False)

    steps = []
    for name, a, b in LADDER:
        if a not in tabs or b not in tabs:
            continue
        r = {"step": name, "from": a, "to": b}
        for k in ("frr_pooled", "G"):
            diff = np.array([x.get(k, np.nan) - y.get(k, np.nan) for x, y in zip(boots[a], boots[b])], float)
            r[f"d_{k}"] = point[a][k] - point[b][k]
            r[f"d_{k}_lo"], r[f"d_{k}_hi"] = np.nanpercentile(diff, [2.5, 97.5])
        steps.append(r)
    pd.DataFrame(steps).to_csv(out / f"ladder_steps_{args.ds}_{args.cond}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 2):
        print(pd.DataFrame(rows)[["arm", "n_seeds", "frr_pooled", "frr_pooled_lo", "frr_pooled_hi", "G", "G_lo", "G_hi"]])
        print(pd.DataFrame(steps))


if __name__ == "__main__":
    main()
