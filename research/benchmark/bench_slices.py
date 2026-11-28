"""Section 5 of PLAN.md: which clip attributes make judges reject in-sync clips (beyond language).
Per judge: in-sync clips get an acceptance margin u = probit(share of the same dataset's swapped-audio
clips that score below this clip). Then (a) false-reject rate at 1% FAR by attribute tercile, and
(b) one regression per judge: u ~ attributes (z-scored within dataset) + language + dataset,
with speaker-clustered bootstrap CIs. Coefficients are in SD of u per SD of the attribute.
Data: TalkVid study set (604) + design MultiTalk (v2) + design VoxBlink2. Exploratory.
Run: python research/benchmark/bench_slices.py -> out/slices_terciles.csv, out/slices_coef.csv
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import *  # noqa
from bench_lib import _glob

OUT = os.path.join(os.path.dirname(__file__), "out"); os.makedirs(OUT, exist_ok=True)
B = int(os.environ.get("B", 500))

# ---------------- attributes
f0 = pd.concat([_glob("bk-f0-stats/f0_stats.csv"), _glob("bk-design-f0/f0_stats.csv")]).drop_duplicates("uid").set_index("uid")
ls_d = pd.concat([_glob("bk-design-mfa-v2/lipspeed.csv"), _glob("bk-design-mfa/lipspeed.csv")]).drop_duplicates("uid").set_index("uid")
j = pd.read_csv(os.path.join(CODE, "hpc_next/results_hpc/judges.csv"), usecols=["uid", "version", "lip_speed_mp"])
ls_t = j[j.version == "r100"].dropna(subset=["lip_speed_mp"]).drop_duplicates("uid").set_index("uid").lip_speed_mp
pre = pd.read_csv(os.path.join(CODE, "hpc_next/results_hpc/preprocess.csv")).set_index("uid")
extra_attr = os.path.join(OUT, "attributes.csv")          # from the attribute job (pose, face size, light, SNR, age)
A = pd.DataFrame(index=f0.index.union(ls_d.index).union(ls_t.index))
A["lip_speed"] = ls_d.lip_speed.reindex(A.index).fillna(ls_t.reindex(A.index))
A["pitch_hz"] = f0.f0_med_hz
A["pitch_var"] = f0.f0_sd_st
A["loudness_db"] = f0.rms_db
A["speech_rate"] = f0.syl_rate
A["voiced_share"] = f0.voiced
A["face_rate"] = pre.face_rate.reindex(A.index)
if os.path.exists(extra_attr):
    X = pd.read_csv(extra_attr).set_index("uid")
    for c in [c for c in X.columns if c not in A.columns]:
        A[c] = X[c]
ATTR = [c for c in A.columns if A[c].notna().mean() > 0.3]

# ---------------- scores
tv = load_tv604(conds=["v_null"])
de = load_design()
d = pd.concat([tv, de[de.dataset.isin(["multitalk", "voxblink2"]) & de.kind.isin(["pos", "swap"])]], ignore_index=True)
d = d.drop_duplicates(["dataset", "uid", "judge", "kind"])

clips = []
for (ds, jd), g in d.groupby(["dataset", "judge"]):
    neg = np.sort(g[g.kind == "swap"].score.to_numpy())
    pos = g[g.kind == "pos"].copy()
    if len(neg) < 50:
        continue
    q = (np.searchsorted(neg, pos.score.to_numpy(), side="left") + 0.5) / (len(neg) + 1)
    pos["u"] = norm.ppf(q)
    pos["fr"] = (pos.score < np.quantile(neg, 0.99)).astype(float)
    clips.append(pos)
C = pd.concat(clips).join(A, on="uid")
for a in ATTR:                                     # z within dataset
    C[a + "_z"] = C.groupby(["dataset", "judge"])[a].transform(lambda x: (x - x.mean()) / x.std())
C["male_proxy"] = (C.pitch_hz < 165).astype(float).where(C.pitch_hz.notna())   # [estimate] F0 < 165 Hz
C.to_csv(os.path.join(OUT, "slices_clips.csv"), index=False)

# ---------------- (a) terciles
rows = []
rng = np.random.default_rng(0)
for jd, g in C.groupby("judge"):
    for a in ATTR + ["male_proxy"]:
        h = g.dropna(subset=[a]).copy()
        if a == "male_proxy":
            h["bin"] = h[a].map({0.0: "female", 1.0: "male"})
        else:
            h["bin"] = h.groupby("dataset")[a].transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str))
        S = h.groupby(["bin", "spk"]).fr.mean().reset_index()
        for b, sb in S.groupby("bin"):
            rows.append(dict(judge=jd, attr=a, bin=b, n_spk=len(sb), frr=sb.fr.mean()))
        if a == "male_proxy":
            lo, hi = S[S.bin == "female"].fr.to_numpy(), S[S.bin == "male"].fr.to_numpy()
        else:
            lo, hi = S[S.bin == "low"].fr.to_numpy(), S[S.bin == "high"].fr.to_numpy()
        if len(lo) > 5 and len(hi) > 5:
            bs = lo[rng.integers(0, len(lo), (B, len(lo)))].mean(1) - hi[rng.integers(0, len(hi), (B, len(hi)))].mean(1)
            rows.append(dict(judge=jd, attr=a, bin="low_minus_high", n_spk=len(lo) + len(hi), frr=lo.mean() - hi.mean(),
                             lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "slices_terciles.csv"), index=False)

# ---------------- (b) multivariable regression with speaker bootstrap
coef = []
cols = [a + "_z" for a in ATTR]
for jd, g in C.groupby("judge"):
    use = [c for c in cols if g[c].notna().mean() > 0.6]
    h = g.dropna(subset=use + ["u"]).copy()
    langs = sorted(h.lang.unique()); dss = sorted(h.dataset.unique())
    dums = [(h.lang == L).to_numpy() for L in langs if L != "en"] + [(h.dataset == D).to_numpy() for D in dss[1:]]
    X = np.c_[np.ones(len(h)), h[use].to_numpy(), np.array(dums, float).T.reshape(len(h), -1)]
    names = ["const"] + [c[:-2] for c in use] + [f"lang_{L}" for L in langs if L != "en"] + [f"ds_{D}" for D in dss[1:]]
    y = h.u.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    spk = h.spk.to_numpy(); us = np.unique(spk); idx = {s: np.where(spk == s)[0] for s in us}
    bs = []
    for _ in range(B):
        ii = np.concatenate([idx[s] for s in us[rng.integers(0, len(us), len(us))]])
        bs.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0])
    bs = np.array(bs)
    for k, nm in enumerate(names):
        if nm == "const":
            continue
        coef.append(dict(judge=jd, term=nm, est=beta[k], lo=np.percentile(bs[:, k], 2.5), hi=np.percentile(bs[:, k], 97.5),
                         n_clips=len(h), n_spk=len(us)))
K = pd.DataFrame(coef)
K.round(4).to_csv(os.path.join(OUT, "slices_coef.csv"), index=False)
K["sig"] = np.where((K.lo > 0) | (K.hi < 0), "*", "")
print(K.assign(v=K.est.round(2).astype(str) + K.sig).pivot(index="term", columns="judge", values="v").to_string())
