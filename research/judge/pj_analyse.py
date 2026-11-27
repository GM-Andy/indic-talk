"""Metrics for PREREG_PJ.md from pj_score.py output (design dev clips), speaker as the unit.

python pj_analyse.py scores.csv OUTDIR [B=1000] [core_scores.csv ...]
For each judge and score column (raw, contrast, z, zc; p is reported via p <= alpha):
  - swap AUC per language (true r100 shift 0 vs swap), speaker-averaged pairs.
  - FRR at 1% FA: threshold = score at which 1% of ENGLISH swaps are accepted; false reject =
    share of in-sync clips (r100, shift 0) below it; speaker-weighted (each speaker weight 1).
  - FRR and swap FA at the threshold rejecting 10% of English in-sync clips (frr10, fa10).
  - FA of swaps per language at that threshold (does the English threshold transfer?).
  - Conformal check: share of swaps with p <= 0.01 and 0.05 per language (target: alpha).
  - FA of shifted audio (|shift| >= 5) at the threshold.
  - Gap en - lang of in-sync scores in English SD.
  - FRR by articulation tercile (aper_speed, else roi_motion; terciles pooled over languages).
Speaker-clustered bootstrap within language (B draws), English threshold re-estimated per draw.
Optional core_scores.csv (54_design_core / 20_more_judges format: uid, version, audio_shift, judge,
score) adds the published judges with their native score as 'raw'.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA_FA = 0.01
TRUEV = os.environ.get("TRUEV", "")      # in-sync version to use (default: every non-swap version)
NEG = os.environ.get("NEG", "swap")      # negatives: design 'swap' versions, or 'cohort_swap' (another speaker's audio)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def spk_mean(df, col):
    return df.groupby("speaker_id")[col].mean().mean() if len(df) else np.nan


def metrics(df, col, terc):
    """df rows of one judge. Returns dict of metrics for score column col (higher = in sync)."""
    true = ~df.version.astype(str).str.contains("swap")
    ins = df[true & (df.audio_shift == 0) & (df.version.isin([TRUEV]) if TRUEV else True)].dropna(subset=[col])
    sw = df[df.version == NEG].dropna(subset=[col])
    shf = df[true & (df.audio_shift.abs() >= 5)].dropna(subset=[col])
    en_sw = sw[sw.lang == "en"][col]
    if len(en_sw) < 20:
        return {}
    thr = np.quantile(en_sw, 1 - ALPHA_FA)
    thr10 = np.quantile(ins[ins.lang == "en"][col], 0.10)      # rejects 10% of English in-sync clips
    en_sd = ins[ins.lang == "en"][col].std()
    en_mu = ins[ins.lang == "en"][col].mean()
    out = {}
    for l in sorted(ins.lang.unique()):
        i_l, s_l, h_l = ins[ins.lang == l], sw[sw.lang == l], shf[shf.lang == l]
        out[f"frr_{l}"] = spk_mean(i_l.assign(r=(i_l[col] < thr).astype(float)), "r")
        out[f"frr10_{l}"] = spk_mean(i_l.assign(r=(i_l[col] < thr10).astype(float)), "r")
        out[f"fa10_swap_{l}"] = spk_mean(s_l.assign(r=(s_l[col] >= thr10).astype(float)), "r")
        out[f"fa_swap_{l}"] = spk_mean(s_l.assign(r=(s_l[col] >= thr).astype(float)), "r")
        out[f"fa_shift_{l}"] = spk_mean(h_l.assign(r=(h_l[col] >= thr).astype(float)), "r")
        out[f"auc_{l}"] = auc(i_l[col], s_l[col])
        out[f"gap_{l}"] = (en_mu - i_l[col].mean()) / en_sd if en_sd > 0 else np.nan
    if terc is not None:
        t = ins.merge(terc, on="uid", how="inner")
        for b in ("low", "mid", "high"):
            tb = t[t.band == b]
            out[f"frr_art_{b}"] = spk_mean(tb.assign(r=(tb[col] < thr).astype(float)), "r")
    return out


def boot(df, col, terc, B, seed=0):
    rng = np.random.default_rng(seed)
    groups = {l: g for l, g in df.groupby("lang")}
    spk = {l: g.speaker_id.unique() for l, g in groups.items()}
    idx = {l: {s: ix for s, ix in g.groupby("speaker_id").groups.items()} for l, g in groups.items()}
    draws = []
    for _ in range(B):
        parts = []
        for l, g in groups.items():
            ss = rng.choice(spk[l], len(spk[l]), replace=True)
            for n, s in enumerate(ss):
                parts.append(g.loc[idx[l][s]].assign(speaker_id=f"{s}#{n}"))
        draws.append(metrics(pd.concat(parts), col, terc))
    return pd.DataFrame(draws)


def main():
    src, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    d = pd.read_csv(src)
    for f in sys.argv[4:]:
        c = pd.read_csv(f)
        c = c[c.error.isna()] if "error" in c else c
        meta = d.drop_duplicates("uid")[["uid", "dataset", "lang", "speaker_id", "roi_motion", "aper_speed"]]
        c = c.merge(meta, on="uid").rename(columns={"score": "raw"})
        d = pd.concat([d, c[["uid", "dataset", "lang", "speaker_id", "version", "audio_shift", "judge", "raw",
                             "roi_motion", "aper_speed"]]], ignore_index=True)
    art = "aper_speed" if d.aper_speed.notna().mean() > 0.5 else "roi_motion"
    u = d.drop_duplicates("uid")[["uid", art]].dropna()
    terc = None
    if len(u) > 30:
        q = u[art].quantile([1 / 3, 2 / 3]).to_numpy()
        terc = u.assign(band=np.where(u[art] < q[0], "low", np.where(u[art] < q[1], "mid", "high")))[["uid", "band"]]
    rows = []
    for j, g in d.groupby("judge"):
        for col in ("raw", "contrast", "z", "zc"):
            if col not in g or g[col].notna().mean() < 0.5:
                continue
            m = metrics(g, col, terc)
            if not m:
                continue
            bt = boot(g, col, terc, B) if B else pd.DataFrame()
            for k, v in m.items():
                lo, hi = (np.nanpercentile(bt[k], [2.5, 97.5]) if k in bt else (np.nan, np.nan))
                rows.append(dict(judge=j, score=col, metric=k, value=v, lo=lo, hi=hi))
            # paired difference ja - en FRR
            for l in ("ja", "ko", "zh", "hi"):
                for pre in ("frr", "frr10"):
                    if f"{pre}_{l}" in m and f"{pre}_en" in m and len(bt):
                        dd = bt[f"{pre}_{l}"] - bt[f"{pre}_en"]
                        rows.append(dict(judge=j, score=col, metric=f"{pre}_{l}_minus_en", value=m[f"{pre}_{l}"] - m[f"{pre}_en"],
                                         lo=np.nanpercentile(dd, 2.5), hi=np.nanpercentile(dd, 97.5)))
        if "p" in g and g.p.notna().any():
            sw = g[g.version == NEG]; ins = g[~g.version.astype(str).str.contains("swap") & (g.audio_shift == 0)]
            for l, s in sw.groupby("lang"):
                for al in (0.01, 0.05):
                    rows.append(dict(judge=j, score="p", metric=f"swap_p_le_{al}_{l}", value=(s.p <= al).mean()))
                    rows.append(dict(judge=j, score="p", metric=f"insync_p_gt_{al}_{l}",
                                     value=(ins[ins.lang == l].p > al).mean()))
    r = pd.DataFrame(rows); r.to_csv(out / "pj_metrics.csv", index=False)
    # compact table: FRR at 1% FA and AUC per language, raw vs z, every judge
    key = r[r.metric.str.match(r"^(frr|frr10|auc|gap)_(en|ja|ko|zh|hi)$") | r.metric.str.match(r"^frr_art_")]
    if key.empty:
        print("no metrics (too few English swaps?)"); return
    key = key.assign(cell=key.apply(lambda x: f"{x.value:.3f} [{x.lo:.3f}, {x.hi:.3f}]" if np.isfinite(x.lo) else f"{x.value:.3f}", axis=1))
    tab = key.pivot_table(index=["judge", "score"], columns="metric", values="cell", aggfunc="first")
    tab.to_csv(out / "pj_table.csv")
    with open(out / "pj_table.md", "w") as f:
        f.write(f"Source {src}; articulation measure {art}; B={B}; threshold = 1% FA on English swaps.\n\n")
        f.write(tab.to_markdown() if hasattr(tab, "to_markdown") else tab.to_string())
    print(tab.to_string()[:6000])


if __name__ == "__main__":
    main()
