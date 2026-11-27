"""CPU brute-force grid over post-hoc confidence rules on the embedding dumps
(prereg research/backlog/PREREG_EMBED.md, test E5). No GPU: every rule is rebuilt from the
per-window embeddings written by 25_embed.sbatch.

usage: python 25c_score_grid.py EMB_ROOT VERSIONS_DIR SAMPLE results_hpc OUT [N_DONOR=5] [NPROC=8]
Rules (per judge): offset range R in {5, 10, 15} x pooling {median-min, mean-min, 2nd-min - min,
softmin contrast at T in {0.5, 1, 2} x the curve SD} x windows {all, speech-active (RMS above
the clip's 40th percentile)} x curve normalisation {none, per-clip z}. SyncNet also with cosine
distance. Negatives: N_DONOR same-language other-speaker clips' audio embeddings (seeded).
Speakers are split in half (seeded by speaker id): the rule is CHOSEN on half A and REPORTED on
half B, so the grid cannot overfit what it reports.
Per rule and half: ja reject at the 10%-en cutoff, en-ja gap (en SD), swap AUC overall and per
language, ja reject at the threshold where 1% of same-language swaps pass.
Output: OUT/score_grid.csv, OUT/score_grid_best.csv (Pareto set on A, scored on B).
"""
import hashlib, itertools, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import wavfile

EMB, VERD, SAMPLE, R, OUT = (Path(x) for x in sys.argv[1:6])
ND = int(sys.argv[6]) if len(sys.argv) > 6 else 5
NPROC = int(sys.argv[7]) if len(sys.argv) > 7 else 8
OUT.mkdir(parents=True, exist_ok=True)
VS, FPS, SR = 15, 25, 16000
NF = {"syncnet": 5, "stable": 16}

s = pd.read_csv(SAMPLE, dtype={"uid": str})
s["speaker_id"] = s.speaker_id.astype(str)
asd = pd.read_csv(R / "asd.csv", dtype={"uid": str})
pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str})
drop = set(asd[asd.label_ai == "not_talking"].uid) | set(pre[pre.face_rate < 0.6].uid)
s = s[~s.uid.isin(drop)].reset_index(drop=True)
s["half"] = s.speaker_id.map(lambda k: "A" if int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == 0 else "B")


def h(*k):
    return int(hashlib.md5(":".join(map(str, k)).encode()).hexdigest()[:8], 16)


def rms(uid):
    f = VERD / uid / "r100.wav"
    if not f.exists():
        return None
    x = wavfile.read(f)[1].astype(np.float32) / 32768
    n = len(x) // (SR // FPS)
    return np.sqrt((x[:n * (SR // FPS)].reshape(n, -1) ** 2).mean(1))


def curves(judge, v, a, metric):
    n = min(len(v), len(a))
    v, a = v[:n].astype(np.float32), a[:n].astype(np.float32)
    if metric == "cos":
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    idx = np.arange(VS, n - VS)
    if len(idx) < 8:
        return None, None
    if metric == "cos":
        D = np.stack([1 - (v[idx] * a[idx + d]).sum(1) for d in range(-VS, VS + 1)], 1)
    else:
        D = np.stack([np.sqrt(((v[idx] - a[idx + d]) ** 2).sum(1)) for d in range(-VS, VS + 1)], 1)
    return D, idx


def conf(D, idx, r, pool, win, norm, act):
    if D is None:
        return np.nan
    if act is not None and len(act) != len(D):          # donor audio can be one window shorter or longer
        act = act[:len(D)] if len(act) > len(D) else np.r_[act, np.ones(len(D) - len(act), bool)]
    m = act if win == "active" and act is not None and act.sum() >= 5 else np.ones(len(D), bool)
    c = D[m][:, VS - r:VS + r + 1].mean(0)
    if norm == "z":
        c = (c - c.mean()) / (c.std() + 1e-8)
    k = c.argmin()
    if pool == "median":
        return float(np.median(c) - c[k])
    if pool == "mean":
        return float(c.mean() - c[k])
    if pool == "second":
        o = np.sort(np.r_[c[:max(0, k - 1)], c[k + 2:]]) if len(c) > 3 else c
        return float(o[0] - c[k])
    t = float(pool.split("_")[1]) * (c.std() + 1e-8)          # softmin contrast
    return float(-t * np.log(np.mean(np.exp(-(c - c[k]) / t))))


def load(judge):
    E = {}
    for u in s.uid:
        f = EMB / judge / f"{u}__r100.npz"
        if f.exists():
            z = np.load(f); E[u] = (z["v"], z["a"])
    return E


RULES = list(itertools.product((5, 10, 15), ("median", "mean", "second", "soft_0.5", "soft_1", "soft_2"),
                               ("all", "active"), ("none", "z")))


def work(args):
    judge, metric = args
    E = load(judge)
    ss = s[s.uid.isin(E)].reset_index(drop=True)
    acts = {}
    for u in ss.uid:
        r_ = rms(u)
        if r_ is not None:
            n = min(len(E[u][0]), len(E[u][1]))
            w = np.array([r_[i:i + NF[judge]].mean() for i in range(VS, n - VS)])
            acts[u] = w > np.quantile(w, 0.4) if len(w) else None
    pairs = []
    for r in ss.itertuples():
        pool = ss[(ss.group == r.group) & (ss.speaker_id != r.speaker_id)].uid.values
        rng = np.random.default_rng(h("grid", r.uid))
        pairs += [(r.uid, r.uid, "pos")] + [(r.uid, d, "neg") for d in rng.choice(pool, min(ND, len(pool)), replace=False)]
    Dc = {}
    for vu, au, kind in pairs:
        Dc[(vu, au)] = curves(judge, E[vu][0], E[au][1], metric)
    out = []
    for rule in RULES:
        rec = []
        for vu, au, kind in pairs:
            D, idx = Dc[(vu, au)]
            rec.append((vu, kind, conf(D, idx, *rule, acts.get(vu))))
        t = pd.DataFrame(rec, columns=["uid", "kind", "score"]).merge(ss[["uid", "group", "half"]], on="uid")
        for half, g in t.groupby("half"):
            p, n = g[g.kind == "pos"], g[g.kind == "neg"]
            en = p[p.group == "en"].score
            tau, mu, sd = en.quantile(0.1), en.mean(), en.std(ddof=1)
            tfa = n.score.quantile(0.99)
            row = dict(judge=judge, metric=metric, R=rule[0], pool=rule[1], windows=rule[2], norm=rule[3], half=half)
            for L in sorted(p.group.unique()):
                x, y = p[p.group == L].score.values, n[n.group == L].score.values
                rk = pd.Series(np.r_[x, y]).rank().values
                row[f"auc_{L}"] = (rk[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(y)) if len(y) else np.nan
                row[f"rej_{L}"] = (x < tau).mean()
                row[f"gap_{L}"] = (mu - x.mean()) / sd
                row[f"rejfa1_{L}"] = (x < tfa).mean()
            out.append(row)
    return out


if __name__ == "__main__":
    jobs = [("syncnet", "euc"), ("syncnet", "cos"), ("stable", "cos")]
    with Pool(min(NPROC, len(jobs))) as p:
        res = [r for part in p.map(work, jobs) for r in part]
    g = pd.DataFrame(res)
    g.to_csv(OUT / "score_grid.csv", index=False, float_format="%.4f")
    # Pareto on half A: lower ja reject at matched 1% FA and higher mean AUC; then report on B.
    key = ["judge", "metric", "R", "pool", "windows", "norm"]
    aucs = [c for c in g.columns if c.startswith("auc_")]
    g["auc_mean"] = g[aucs].mean(axis=1)
    A, Bh = g[g.half == "A"], g[g.half == "B"]
    best = []
    for judge, a in A.groupby("judge"):
        a = a.sort_values("rejfa1_ja")
        front, top = [], -1
        for r in a.itertuples():
            if r.auc_mean > top:
                front.append(r.Index); top = r.auc_mean
        best.append(a.loc[front, key])
    best = pd.concat(best).merge(Bh, on=key)
    best.to_csv(OUT / "score_grid_best.csv", index=False, float_format="%.4f")
    print(best[key + ["rej_ja", "rejfa1_ja", "gap_ja", "auc_ja", "auc_en"]].to_string(index=False))
