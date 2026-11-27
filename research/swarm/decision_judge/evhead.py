"""EXPLORATORY (not preregistered): does a per-window evidence head trained on multilingual speakers
close the in-sync score gap that score normalisation cannot? (RESULTS.md, "what matters").

Frozen SyncNet v2 window embeddings. Head: MLP on [v*a, (v-a)^2] (standardised) -> logit that video
window t and audio window t+k belong together at the right lag (course/decide.py design).
Positives: calibration true clips at their own best lag. Negatives: other speakers' audio, and the
same clip at a wrong lag (|shift| >= 3). Clip score: max over lags of the mean window logit minus
the median over lags (LSE-C form on logits).
Arms (calibration half only, speaker-disjoint from the evaluation half):
  en60   : 60 English calibration clips
  mix60  : 12 clips per language (same total, so data size is matched)
  mixall : every calibration clip
Seeds 0, 1, 2. Evaluation: FR per language at (a) 1% English FA, (b) 10% English FR, from English
calibration clips; swap AUC per language. Output OUT/evhead_clips.csv, OUT/evhead_summary.md.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--emb", required=True); ap.add_argument("--sample", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--arms", default="en60,mix60,mixall"); ap.add_argument("--boot", type=int, default=2000)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
VS = 15; LAGS = np.arange(-VS, VS + 1)
S = pd.read_csv(A.sample, dtype={"uid": str, "partner": str, "speaker": str})
E = {}
for u in S.uid:
    f = f"{A.emb}/{u}__r100.npz"
    if os.path.exists(f):
        z = np.load(f); E[u] = {k: z[k].astype(np.float32) for k in ("v", "a", "a_swap") if k in z.files}
S = S[S.uid.isin(E)].reset_index(drop=True)
spk = dict(zip(S.uid, S.speaker))


def best_lag(v, a):
    T = min(len(v), len(a)); c = []
    for k in LAGS:
        i = np.arange(max(0, -k), min(T, T - k))
        c.append(np.linalg.norm(v[i] - a[i + k], axis=1).mean())
    return int(LAGS[int(np.argmin(c))])


CAL = S[S.calib == 1]
lag = {u: best_lag(E[u]["v"], E[u]["a"]) for u in CAL.uid}
allv = np.concatenate([E[u]["v"] for u in CAL.uid]); alla = np.concatenate([E[u]["a"] for u in CAL.uid])
MV, SV, MA, SA = allv.mean(0), allv.std(0) + 1e-6, alla.mean(0), alla.std(0) + 1e-6


def feats(v, a):
    v = (v - MV) / SV; a = (a - MA) / SA
    return np.concatenate([v * a, (v - a) ** 2], 1)


def make_pairs(uids, rng, n_per=32):
    X, Y = [], []
    for u in uids:
        v, a, k = E[u]["v"], E[u]["a"], lag[u]; T = min(len(v), len(a))
        lo, hi = max(0, -k), min(T, T - k)
        if hi - lo < 5:
            continue
        t = rng.integers(lo, hi, n_per)
        X.append(feats(v[t], a[t + k])); Y.append(np.ones(n_per))
        q = uids[rng.integers(len(uids))]
        while spk[q] == spk[u]:
            q = uids[rng.integers(len(uids))]
        X.append(feats(v[t], E[q]["a"][rng.integers(0, len(E[q]["a"]), n_per)])); Y.append(np.zeros(n_per))
        sh = rng.choice(np.r_[np.arange(-VS, -2), np.arange(3, VS + 1)], n_per // 2)
        t2 = t[:n_per // 2]; s2 = np.clip(t2 + k + sh, 0, T - 1)
        X.append(feats(v[t2], a[s2])); Y.append(np.zeros(n_per // 2))
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y)).float()


def train(uids, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(2048, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    for _ in range(A.epochs):
        X, Y = make_pairs(uids, rng); perm = torch.randperm(len(X)); m.train()
        for i in range(0, len(X), 512):
            b = perm[i:i + 512]
            loss = F.binary_cross_entropy_with_logits(m(X[b])[:, 0], Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def clip_score(m, v, a):
    T = min(len(v), len(a)); c = []
    for k in LAGS:
        i = np.arange(max(0, -k), min(T, T - k))
        c.append(m(torch.from_numpy(feats(v[i], a[i + k])))[:, 0].mean().item())
    c = np.array(c)
    return float(c.max() - np.median(c))


arms = {}
cal_en = CAL[CAL.lang == "en"].uid.tolist()
g = np.random.default_rng(123)
arms["en60"] = list(g.choice(cal_en, min(60, len(cal_en)), replace=False))
arms["mix60"] = [u for l, d in CAL.groupby("lang") for u in g.choice(d.uid.tolist(), 12, replace=False)]
arms["mixall"] = CAL.uid.tolist()
rows = []
for arm in A.arms.split(","):
    for seed in [int(s) for s in A.seeds.split(",")]:
        m = train(arms[arm], seed)
        for r in S.itertuples():
            x = E[r.uid]; T = min(len(x["v"]), len(x["a"]), len(x["a_swap"]))
            for pair, aud in (("true", x["a"][:T]), ("swap", x["a_swap"][:T])):
                rows.append(dict(arm=arm, seed=seed, uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib,
                                 pair=pair, score=clip_score(m, x["v"][:T], aud)))
        print("done", arm, seed, flush=True)
D = pd.DataFrame(rows)
D.to_csv(f"{A.out}/evhead_clips.csv", index=False)

# stock LSE-C rows from easj output for the same table, if present
B = np.random.default_rng(1)


def rates(df):
    """FR per language at 1% English FA and at 10% English FR (thresholds from English calibration)."""
    cal = df[(df.calib == 1) & (df.lang == "en")]
    t_fa = np.quantile(cal[cal.pair == "swap"].score, 0.99); t_fr = np.quantile(cal[cal.pair == "true"].score, 0.10)
    ev = df[df.calib == 0]; out = {}
    for l, d in ev.groupby("lang"):
        t, s = d[d.pair == "true"].score.values, d[d.pair == "swap"].score.values
        out[l] = dict(FR_1FA=(t < t_fa).mean(), FA_1FA=(s >= t_fa).mean(), FR_10FR=(t < t_fr).mean(),
                      FA_10FR=(s >= t_fr).mean(), auc=float((t[:, None] > s[None]).mean()))
    return out


res = []
for (arm, seed), d in D.groupby(["arm", "seed"]):
    for l, v in rates(d).items():
        res.append(dict(arm=arm, seed=seed, lang=l, **v))
st = f"{A.out}/../results/clips_syncnet_sr1_r100_both_en.csv"
if os.path.exists(st):
    c = pd.read_csv(st).rename(columns={"lse": "score"})
    for l, v in rates(c).items():
        res.append(dict(arm="stock", seed=0, lang=l, **v))
R = pd.DataFrame(res)
M = R.groupby(["arm", "lang"]).mean(numeric_only=True).drop(columns="seed").round(3)
# seed-paired gap ja - en at 10% English FR
gap = R.pivot_table(index=["arm", "seed"], columns="lang", values="FR_10FR")
gap["ja_minus_en"] = gap["ja"] - gap["en"]
lines = ["# Evidence head (exploratory), SyncNet v2 frozen, evaluation half", "",
         "Mean over seeds. FR_1FA / FA_1FA: at 1% English calibration FA. FR_10FR: at 10% English calibration FR.", "",
         M.to_markdown(), "", "ja minus en FR at 10% English FR, per seed:", "", gap.round(3).to_markdown()]
open(f"{A.out}/evhead_summary.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
