"""Prespecified analysis for PREREG_REPLICATION.md (R1 to R5).

Usage: python rep_analyse.py JUDGES_CSV SAMPLE_CSV OUT_DIR [B]
Writes OUT_DIR/summary.md, OUT_DIR/frr_by_language.csv, OUT_DIR/auc_by_language.csv.
Bootstrap: resample YouTube videos within language (B = 2000); the English 10% cutoff is
re-estimated inside every resample. All CIs are percentile.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

J, S, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
OUT.mkdir(parents=True, exist_ok=True)
JUDGES = ["syncnet_v2", "stable_syncnet", "synchformer", "synchformer_full",
          "synchformer_p01", "synchformer_pmax", "synchformer_full_pmax"]
rng = np.random.default_rng(0)

j = pd.read_csv(J)
for c in ("score", "dist", "pred_offset", "p0_or_next"):
    j[c] = pd.to_numeric(j.get(c), errors="coerce")
_sy = j[j.judge == "synchformer"]
_sf = j[j.judge == "synchformer_full"]
j = pd.concat([j, _sy.assign(judge="synchformer_p01", score=_sy.p0_or_next),
               _sy.assign(judge="synchformer_pmax", score=_sy.dist),
               _sf.assign(judge="synchformer_full_pmax", score=_sf.dist)], ignore_index=True)
s = pd.read_csv(S)
meta = j[j.judge == "timing"][["uid", "face_rate", "n_frames"]]
fails = j[j.judge.isin(["track", "error"])]
valid = meta[(meta.face_rate >= 0.6) & (meta.n_frames >= 100)].uid
s = s[s.uid.isin(valid)].sort_values(["lang", "rank"])
s = s[s.groupby("lang").cumcount() < s.n_target]
keep = set(s.uid)
d = j[j.uid.isin(keep) & j.judge.isin(JUDGES) & j.pair.isin(["true", "swap"])].copy()
d = d.merge(s[["uid", "youtube_id", "tier"]], on="uid")
T = d[d.pair == "true"].copy()
T["z"] = T.groupby("judge").score.transform(lambda x: (x - x.mean()) / x.std())
LANGS = sorted(T.lang.unique(), key=lambda l: (l != "en", l))

# index arrays per (judge, lang): video id -> rows, for fast cluster bootstrap
def groups(df, col):
    out = {}
    for (jd, lg), g in df.groupby(["judge", "lang"]):
        vids = g.youtube_id.to_numpy()
        u = np.unique(vids)
        out[(jd, lg)] = [g[col].to_numpy()[vids == v] for v in u]
    return out

GS, GZ = groups(T, "score"), groups(T, "z")


def draw(cl, r):
    idx = r.integers(0, len(cl), len(cl))
    return np.concatenate([cl[i] for i in idx])


def frr_all(jd, boot):
    en = draw(GS[(jd, "en")], rng) if boot else np.concatenate(GS[(jd, "en")])
    tau = np.nanquantile(en, 0.10)
    res = {}
    for lg in LANGS:
        x = draw(GS[(jd, lg)], rng) if boot else np.concatenate(GS[(jd, lg)])
        x = x[np.isfinite(x)]
        res[lg] = float(np.mean(x < tau))
    return tau, res


lines = ["# MultiTalk replication: results", "",
         f"Valid clips per language: " + ", ".join(f"{l} {int((s.lang == l).sum())}" for l in LANGS),
         f"Excluded or failed rows (track/error): {len(fails)}", ""]
rows = []
for jd in JUDGES:
    if (jd, "en") not in GS:
        continue
    tau, pt = frr_all(jd, False)
    bs = [frr_all(jd, True)[1] for _ in range(B)]
    for lg in LANGS:
        v = np.array([b[lg] for b in bs])
        rows.append(dict(judge=jd, lang=lg, tau=tau, frr=pt[lg], lo=np.quantile(v, .025), hi=np.quantile(v, .975),
                         n=int((T[(T.judge == jd) & (T.lang == lg)].score.notna()).sum())))
    if jd == "syncnet_v2":
        diff = np.array([b["ja"] - max(b.get("zh", 0), b.get("hi", 0)) for b in bs])
        R1 = (pt["ja"] - max(pt["zh"], pt["hi"]), np.quantile(diff, .05), np.mean(diff <= 0))
        rank = sorted(pt, key=lambda l: -pt[l]).index("ja") + 1
F = pd.DataFrame(rows); F.to_csv(OUT / "frr_by_language.csv", index=False)

# R2: en - ja gap in pooled z, per judge, and the ordering
def gap(jd, boot):
    e = draw(GZ[(jd, "en")], rng) if boot else np.concatenate(GZ[(jd, "en")])
    a = draw(GZ[(jd, "ja")], rng) if boot else np.concatenate(GZ[(jd, "ja")])
    return np.nanmean(e) - np.nanmean(a)

G = {jd: gap(jd, False) for jd in JUDGES if (jd, "en") in GZ}
GB = {jd: np.array([gap(jd, True) for _ in range(B)]) for jd in G}

# R3: SyncNet offset accuracy |pred| <= 1 frame on true pairs, ja - en, TOST +/-10 points
def acc(lg, boot, jd="syncnet_v2"):
    g = T[(T.judge == jd) & (T.lang == lg)]
    ok = (g.pred_offset.abs() <= 1).astype(float).to_numpy(); vids = g.youtube_id.to_numpy()
    if not boot:
        return ok.mean()
    u = np.unique(vids); pick = rng.choice(u, len(u))
    return np.concatenate([ok[vids == v] for v in pick]).mean()

a_pt = acc("ja", False) - acc("en", False)
a_bs = np.array([acc("ja", True) - acc("en", True) for _ in range(B)])

# R4: AUC true vs swapped, per judge and language
def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

au = []
for (jd, lg), g in d.groupby(["judge", "lang"]):
    au.append(dict(judge=jd, lang=lg, auc=auc(g[g.pair == "true"].score.to_numpy(), g[g.pair == "swap"].score.to_numpy()),
                   n_swap=int((g.pair == "swap").sum())))
AU = pd.DataFrame(au); AU.to_csv(OUT / "auc_by_language.csv", index=False)

lines += ["## R1 (primary): SyncNet FRR(ja) - max(FRR(zh), FRR(hi))",
          f"Point {R1[0]:+.3f}; one-sided 95% lower bound {R1[1]:+.3f}; bootstrap P(diff <= 0) = {R1[2]:.4f}.",
          f"Supported: {'yes' if R1[1] > 0 else 'no'}. Japanese rank on SyncNet FRR among {len(LANGS)} languages: {rank} (R5 predicts top 3).", "",
          "## FRR at the 10%-English cutoff (95% CI)", "", "| judge | " + " | ".join(LANGS) + " |",
          "|---|" + "---|" * len(LANGS)]
for jd in G:
    f = F[F.judge == jd].set_index("lang")
    lines.append(f"| {jd} | " + " | ".join(f"{f.frr[l]:.0%} ({f.lo[l]:.0%} to {f.hi[l]:.0%})" for l in LANGS) + " |")
lines += ["", "## R2: en minus ja gap in pooled z (95% CI)"]
for jd in G:
    lines.append(f"- {jd}: {G[jd]:.2f} SD ({np.quantile(GB[jd], .025):.2f} to {np.quantile(GB[jd], .975):.2f})")
o1, o2 = GB["syncnet_v2"] - GB["stable_syncnet"], GB["stable_syncnet"] - GB["synchformer"]
lines += [f"- SyncNet minus StableSyncNet: {G['syncnet_v2'] - G['stable_syncnet']:.2f}, one-sided lower bound {np.quantile(o1, .05):.2f}",
          f"- StableSyncNet minus Synchformer: {G['stable_syncnet'] - G['synchformer']:.2f}, one-sided lower bound {np.quantile(o2, .05):.2f}",
          f"- Ordering supported: {'yes' if np.quantile(o1, .05) > 0 and np.quantile(o2, .05) > 0 else 'no'}", "",
          "## R3: SyncNet offset accuracy (|offset| <= 1 frame), ja minus en",
          f"ja {acc('ja', False):.1%}, en {acc('en', False):.1%}; difference {a_pt:+.1%}, 90% CI {np.quantile(a_bs, .05):+.1%} to {np.quantile(a_bs, .95):+.1%}; "
          f"equivalent within 10 points: {'yes' if np.quantile(a_bs, .05) > -0.10 and np.quantile(a_bs, .95) < 0.10 else 'no'}", "",
          "## R4: AUC true vs swapped audio", "", "| judge | " + " | ".join(LANGS) + " |", "|---|" + "---|" * len(LANGS)]
for jd in G:
    a = AU[AU.judge == jd].set_index("lang")
    lines.append(f"| {jd} | " + " | ".join(f"{a.auc.get(l, np.nan):.2f}" for l in LANGS) + " |")
# Holm across R1 to R3 (bootstrap p values, floor 1/B)
_p = {"R1": max(R1[2], 1 / B),
      "R2": max(float(np.mean(o1 <= 0)), float(np.mean(o2 <= 0)), 1 / B),
      "R3 (TOST)": max(float(np.mean(a_bs <= -0.10)), float(np.mean(a_bs >= 0.10)), 1 / B)}
_o = sorted(_p, key=_p.get); _run = 0.0; _h = {}
for _i, _k in enumerate(_o):
    _run = max(_run, min(1.0, _p[_k] * (len(_o) - _i))); _h[_k] = _run
lines += ["", "## Holm across R1 to R3 (bootstrap p values; the smallest possible is 1/B)"]
for _k in _p:
    lines.append(f"- {_k}: p = {_p[_k]:.4f}, Holm-adjusted {_h[_k]:.4f}, {'reject' if _h[_k] < 0.05 else 'not rejected'} at 0.05")
# R6: within-language slope of SyncNet z on log lip speed (video random intercept)
LIPS = J.parent / "lips.csv"
if LIPS.exists():
    import statsmodels.formula.api as smf
    L = pd.read_csv(LIPS)
    m = T[T.judge == "syncnet_v2"].merge(L, on="uid")
    m = m[pd.to_numeric(m.lip_speed_mp, errors="coerce") > 0].copy()
    m["log_lip"] = np.log(m.lip_speed_mp.astype(float))
    m["log_lip_w"] = m.log_lip - m.groupby("lang").log_lip.transform("mean")
    fit = smf.mixedlm("z ~ log_lip_w + C(lang)", m, groups=m.youtube_id).fit()
    b, se = fit.params["log_lip_w"], fit.bse["log_lip_w"]
    ls = m.groupby("lang").lip_speed_mp.median()
    lines += ["", "## R6: SyncNet z on within-language log lip speed (MediaPipe)",
              f"slope {b:.2f} SD per log unit (SE {se:.2f}, p = {fit.pvalues['log_lip_w']:.2g}), n = {len(m)} clips.",
              "Median lip speed: " + ", ".join(f"{l} {ls[l]:.2f}" for l in LANGS if l in ls)]
(OUT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
