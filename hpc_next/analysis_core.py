"""Shared helpers for the Step 8 analysis.

`05_analyse.py` is the entry point. This module holds the mixed model, the
attributable-fraction bootstrap and the tables that more than one item needs.
`P` and `AF` are the only global state: item 11 and the headline read them.
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

import statsmodels.formula.api as smf
from scipy.stats import spearmanr

JUDGES = ["syncnet_v2", "stable_syncnet", "synchformer"]
NAME = {"syncnet_v2": "SyncNet v2 (LSE-C)",
        "stable_syncnet": "StableSyncNet (conf)",
        "synchformer": "Synchformer (p true offset)"}
LANGS = list(common.LANGS)
P = {}                 # p-values for Holm
AF = {}                # (judge, lang, fast) -> (point, lo, hi, p)


def z(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean()) / (s.std() or 1)


def md_table(d):
    return d.to_markdown(index=False, floatfmt=".3g") if len(d) else "_not available_"


def mixed(d, formula, groups="speaker_id"):
    """Speaker random intercept plus a clip random intercept nested inside it."""
    d = d.dropna(subset=["z"])
    try:
        return smf.mixedlm(formula, d, groups=d[groups].astype(str),
                           vc_formula={"clip": "0+C(uid)"}).fit(reml=False, method="lbfgs")
    except Exception as e:            # degenerate or tiny data: clustered OLS
        print("MixedLM failed, clustered OLS instead:", type(e).__name__, e)
        return smf.ols(formula, d).fit(cov_type="cluster",
                                       cov_kwds={"groups": d[groups].astype(str)})


def prep(R, T, judges="judges.csv"):
    """Load judge rows, drop non-talking clips, merge the clip table and phonetics."""
    j = pd.read_csv(R / judges, dtype={"uid": str}, on_bad_lines="skip")
    j["score"] = pd.to_numeric(j.score, errors="coerce")
    j["pred_offset"] = pd.to_numeric(j.pred_offset, errors="coerce")
    j = j[j.score.notna()].copy()
    meta = pd.read_csv(T, dtype={"uid": str})
    drop = set()
    if (R / "asd.csv").exists():
        a = pd.read_csv(R / "asd.csv", dtype={"uid": str}, on_bad_lines="skip")
        drop |= set(a[a.label_ai == "not_talking"].uid)
    if (R / "preprocess.csv").exists():
        pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str}, on_bad_lines="skip")
        if "face_rate" in pre:
            drop |= set(pre[pre.face_rate < 0.6].uid)
        meta = meta.merge(pre[["uid", "bitrate", "face_rate"]].drop_duplicates("uid"),
                          on="uid", how="left")
    j = j[~j.uid.isin(drop)]
    keep = [c for c in ("uid", "group", "speaker_id", "gender", "age", "dover",
                        "face_size_rel", "fps", "LSE-C", "offset", "rejected", "bitrate")
            if c in meta]
    j = j.merge(meta[keep], on="uid", how="left")
    j["speaker_id"] = j.speaker_id.astype(str)
    j["kind"] = np.where(j.version.str.startswith("r"), "T1", "T2")
    j["level"] = pd.to_numeric(j.version.str[1:].str.replace("null", "00"),
                               errors="coerce") / 100.0
    j["is_null"] = j.version.str.endswith("null")
    j["log_lip"] = np.log(pd.to_numeric(j.lip_speed_mp, errors="coerce").clip(lower=1e-4))
    j["z"] = j.groupby("judge")["score"].transform(z)
    if (R / "phonetic.csv").exists():
        p = pd.read_csv(R / "phonetic.csv", dtype={"uid": str}, on_bad_lines="skip")
        cols = [c for c in ("syll_rate", "labial_share", "rounding_share") if c in p]
        j = j.merge(p[["uid"] + cols].drop_duplicates("uid"), on="uid", how="left")
    print(f"{judges}: {len(j)} scored rows, {j.uid.nunique()} clips, "
          f"languages {sorted(j.group.dropna().unique())}", flush=True)
    return j, meta


def frr(d, lang, version, judge, tau):
    s = d[(d.group == lang) & (d.version == version) & (d.judge == judge)].score
    return float((s < tau).mean()) if len(s) else np.nan


def af_point(d, judge, lang="ja", fast="r132"):
    """AF for one language and one fast version. The mirror is lang='en', fast='r076'.

    Denominator is the English-Japanese baseline gap, so the mirror comes out
    negative when slowing English raises its rejection rate.
    """
    en0 = d[(d.group == "en") & (d.version == "r1null") & (d.judge == judge)].score
    if len(en0) < 3:
        return np.nan, np.nan
    tau = float(np.nanquantile(en0, 0.10))
    den = frr(d, "ja", "r1null", judge, tau) - frr(d, "en", "r1null", judge, tau)
    num = frr(d, lang, "r1null", judge, tau) - frr(d, lang, fast, judge, tau)
    return ((num / den) if np.isfinite(den) and den != 0 else np.nan), tau


def boot_af(d, judge, lang="ja", fast="r132", B=2000, seed=0):
    """Speaker-cluster bootstrap of the AF, vectorised over one judge's rows."""
    key = (judge, lang, fast)
    if key in AF:
        return AF[key]
    sub = d[d.judge == judge]
    code = (sub.group.astype(str) + "|" + sub.version.astype(str)).to_numpy()
    spk, score = sub.speaker_id.to_numpy(), sub.score.to_numpy(dtype=float)
    x0, x1, ja0, en0 = f"{lang}|r1null", f"{lang}|{fast}", "ja|r1null", "en|r1null"
    pt, _ = af_point(d, judge, lang, fast)
    by = {s: np.where(spk == s)[0] for s in np.unique(spk)}
    names = list(by)
    if not names:                       # judge has no scored rows (e.g. it crashed)
        AF[key] = (np.nan, np.nan, np.nan, np.nan)
        return AF[key]
    rng, vals = np.random.default_rng(seed), []
    for _ in range(B):
        idx = np.concatenate([by[s] for s in rng.choice(names, len(names))])
        c, sc = code[idx], score[idx]
        e0 = sc[c == en0]
        if len(e0) < 3:
            continue
        tau = np.nanquantile(e0, 0.10)
        a, b = (sc[c == x0] < tau).mean(), (sc[c == x1] < tau).mean()
        den = (sc[c == ja0] < tau).mean() - (e0 < tau).mean()
        if den and np.isfinite(a + b + den):
            vals.append((a - b) / den)
    vals = np.array(vals)
    if len(vals) < 20:
        AF[key] = (pt, np.nan, np.nan, np.nan)
    else:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
        AF[key] = (pt, float(lo), float(hi), float(min(1, p)))
    return AF[key]


def dose(d, kind="T1"):
    """Per clip Spearman and per clip slope, then one mixed model per judge."""
    g = d[(d.kind == kind) & (~d.is_null)]
    rows = []
    for judge in JUDGES:
        for lang in LANGS:
            sub = g[(g.judge == judge) & (g.group == lang)]
            per, slopes = [], []
            for _, c in sub.dropna(subset=["score", "level"]).groupby("uid"):
                if c.level.nunique() >= 3:
                    per.append(spearmanr(c.level, c.score).correlation)
            for _, c in sub.dropna(subset=["score", "log_lip"]).groupby("uid"):
                if c.log_lip.nunique() >= 3:
                    slopes.append(np.polyfit(c.log_lip, c.score, 1)[0])
            rows.append(dict(judge=judge, language=lang, n_clips=sub.uid.nunique(),
                             n_speakers=sub.speaker_id.nunique(),
                             share_positive=float(np.mean(np.array(per) > 0)) if per else np.nan,
                             mean_spearman=float(np.mean(per)) if per else np.nan,
                             mean_slope_per_log=float(np.mean(slopes)) if slopes else np.nan))
    mods = {}
    for judge in JUDGES:
        sub = g[g.judge == judge].dropna(subset=["z", "log_lip"])
        if len(sub) >= 10:
            mods[judge] = mixed(sub, "z ~ log_lip * C(group)")
            P[f"{kind}_main_{judge}"] = float(mods[judge].pvalues.get("log_lip", np.nan))
    return pd.DataFrame(rows), mods


def gaps(d, version="r1null"):
    """English minus Japanese gap in z, plus each language's score-on-log-lip slope."""
    rows = []
    for judge in JUDGES:
        s = d[(d.judge == judge) & (d.version == version)]
        en, ja = s[s.group == "en"], s[s.group == "ja"]
        if len(en) > 2 and len(ja) > 2:
            def slope(x):
                x = x.dropna(subset=["z", "log_lip"])
                return float(np.polyfit(x.log_lip, x.z, 1)[0]) if len(x) > 2 else np.nan
            rows.append(dict(judge=judge, en_ja_gap=float(en.z.mean() - ja.z.mean()),
                             se=float(np.sqrt(en.z.var() / len(en) + ja.z.var() / len(ja))),
                             slope_en=slope(en), slope_ja=slope(ja)))
    return pd.DataFrame(rows)


def boot_order(d, B=1000, seed=1):
    """H5: bootstrap both ordering contrasts, SyncNet >= Stable >= Synchformer."""
    s = d[(d.version == "r1null") & (d.group.isin(["en", "ja"]))].dropna(subset=["z"])
    en_s, ja_s = s[s.group == "en"], s[s.group == "ja"]
    if en_s.empty or ja_s.empty:
        return np.nan
    def prep(sub):
        spk, judge, zz = sub.speaker_id.to_numpy(), sub.judge.to_numpy(), sub.z.to_numpy(dtype=float)
        by = {k: np.where(spk == k)[0] for k in np.unique(spk)}
        return list(by), by, judge, zz
    en_n, en_by, en_j, en_z = prep(en_s)
    ja_n, ja_by, ja_j, ja_z = prep(ja_s)
    rng, draws = np.random.default_rng(seed), []
    for _ in range(B):
        ei = np.concatenate([en_by[k] for k in rng.choice(en_n, len(en_n))])
        ji = np.concatenate([ja_by[k] for k in rng.choice(ja_n, len(ja_n))])
        ej, ez = en_j[ei], en_z[ei]
        jj, jz = ja_j[ji], ja_z[ji]
        g = {name: ez[ej == name].mean() - jz[jj == name].mean() for name in JUDGES}
        draws.append((g["syncnet_v2"] - g["stable_syncnet"],
                      g["stable_syncnet"] - g["synchformer"]))
    if len(draws) < 20:
        return np.nan
    a = np.array(draws)
    return float(max((a[:, 0] <= 0).mean(), (a[:, 1] <= 0).mean()))


def rho_sim(m, med, cov, rho, reps=50):
    """Indirect effect when the mediator and outcome residuals share rho.

    This is a simple simulation, not the exact Imai medsens algorithm. It is
    labelled that way in the summary.
    """
    sub = m.dropna(subset=["z", med]).copy()
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(reps):
        u = rng.standard_normal(len(sub))
        s2 = sub.copy()
        s2[med] = sub[med] + rho * sub[med].std() * u
        s2["z"] = sub["z"] + rho * sub["z"].std() * u
        try:
            a = smf.ols(f"{med} ~ is_ja + {cov}", s2).fit().params["is_ja"]
            b = smf.ols(f"z ~ is_ja + {med} + {cov}", s2).fit().params[med]
            vals.append(a * b)
        except Exception:
            pass
    return float(np.mean(vals)) if vals else np.nan
