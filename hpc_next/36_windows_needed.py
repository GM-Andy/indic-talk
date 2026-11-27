"""D3 CPU test: how many windows does each language need before a judge is confident? (PLAN.md, D3)

usage: python 36_windows_needed.py EMB_ROOT SAMPLE results_hpc OUT [B=2000] [R=15]
Reads the per-window embeddings from 25_embed (EMB_ROOT/<judge>/<uid>__r100.npz, keys v and a). For each clip the
distance curve over offsets +-R is averaged over the first m windows, m = 1..M, in time order. Confidence(m) =
median - min of that running curve (the LSE-C form). Stopping rule: the first m at which Confidence(m) exceeds
tau_m AND the argmin is offset 0. tau_m is the 99th percentile of Confidence(m) over English swap negatives
(same-language other-speaker audio, 5 donors), so at most 1% of wrong pairs stop at any m.
Reports per language: share of clips that stop by M, median windows needed, mean stopping time of stoppers,
and ja minus en with speaker-clustered CIs. A language that needs more windows for the same confidence is
evidence in itself of lower per-window evidence (mechanism), whatever the final score.
Judges: syncnet (euclidean), stable (cosine). Writes OUT/windows_needed.csv, windows_needed_curves.csv.
"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd

EMB, SAMPLE, R, OUT = (Path(x) for x in sys.argv[1:5])
B = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
RR = int(sys.argv[6]) if len(sys.argv) > 6 else 15
OUT.mkdir(parents=True, exist_ok=True)
VS, ND = 15, 5
s = pd.read_csv(SAMPLE, dtype={"uid": str}); s["speaker_id"] = s.speaker_id.astype(str)
asd = pd.read_csv(R / "asd.csv", dtype={"uid": str}); pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str})
s = s[~s.uid.isin(set(asd[asd.label_ai == "not_talking"].uid) | set(pre[pre.face_rate < 0.6].uid))].reset_index(drop=True)
rng = np.random.default_rng(0)


def h(*k):
    return int(hashlib.md5(":".join(map(str, k)).encode()).hexdigest()[:8], 16)


def curves(v, a, metric):
    n = min(len(v), len(a)); v, a = v[:n].astype(np.float32), a[:n].astype(np.float32)
    if metric == "cos":
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8); a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    idx = np.arange(VS, n - VS)
    if len(idx) < 8:
        return None
    off = range(VS - RR, VS + RR + 1)
    if metric == "cos":
        return np.stack([1 - (v[idx] * a[idx + d - VS]).sum(1) for d in off], 1)
    return np.stack([np.sqrt(((v[idx] - a[idx + d - VS]) ** 2).sum(1)) for d in off], 1)


def running_conf(D):
    c = np.cumsum(D, 0) / np.arange(1, len(D) + 1)[:, None]            # [m, offsets]
    return np.median(c, 1) - c.min(1), c.argmin(1) == RR


all_rows, curves_out = [], []
for judge, metric in (("syncnet", "euc"), ("stable", "cos")):
    E = {}
    for u in s.uid:
        f = EMB / judge / f"{u}__r100.npz"
        if f.exists():
            z = np.load(f); E[u] = (z["v"], z["a"])
    ss = s[s.uid.isin(E)].reset_index(drop=True)
    if not len(ss):
        print(judge, "no embeddings found under", EMB / judge); continue
    pos, neg = {}, {}
    for r in ss.itertuples():
        D = curves(E[r.uid][0], E[r.uid][1], metric)
        if D is not None:
            pos[r.uid] = running_conf(D)
        pool = ss[(ss.group == r.group) & (ss.speaker_id != r.speaker_id)].uid.values
        for dn in np.random.default_rng(h("d3", r.uid)).choice(pool, min(ND, len(pool)), replace=False):
            D = curves(E[r.uid][0], E[dn][1], metric)
            if D is not None:
                neg[(r.uid, dn)] = running_conf(D)[0]
    M = int(np.percentile([len(v[0]) for v in pos.values()], 25))          # windows that most clips have
    en_neg = [neg[k] for k in neg if ss.set_index("uid").group[k[0]] == "en"]
    tau = np.array([np.percentile([x[m] for x in en_neg if len(x) > m], 99) for m in range(M)])
    for r in ss.itertuples():
        if r.uid not in pos:
            continue
        conf, ok0 = pos[r.uid]
        L = min(len(conf), M, len(ok0))        # clips shorter than M windows are scored on the windows they have
        hit = np.where((conf[:L] > tau[:L]) & ok0[:L])[0]
        all_rows.append(dict(judge=judge, uid=r.uid, lang=r.group, speaker_id=r.speaker_id,
                             stopped=len(hit) > 0, m_stop=int(hit[0]) + 1 if len(hit) else np.nan, M=M))
    print(judge, "M =", M, "windows; tau range", tau.min().round(3), tau.max().round(3))
D = pd.DataFrame(all_rows); D.to_csv(OUT / "windows_needed_clips.csv", index=False)


def boot_stat(g, fn, B):
    sp = {k: v for k, v in g.groupby("speaker_id")}; ids = list(sp); out = []
    for _ in range(B):
        k = rng.choice(len(ids), len(ids)); out.append(fn(pd.concat([sp[ids[i]] for i in k])))
    return np.array(out)


med = lambda x: x.m_stop.fillna(x.M).median()
stp = lambda x: x.stopped.mean()
rows = []
for judge, g in D.groupby("judge"):
    en = g[g.lang == "en"]
    for L, x in g.groupby("lang"):
        for name, fn in (("share_stopped", stp), ("median_windows", med)):
            b = boot_stat(x, fn, B); row = dict(judge=judge, lang=L, metric=name, n=len(x), est=fn(x),
                                                lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5))
            if L != "en":
                d = b - boot_stat(en, fn, B)[:len(b)]
                row.update(diff_vs_en=fn(x) - fn(en), diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5))
            rows.append(row)
S = pd.DataFrame(rows); S.to_csv(OUT / "windows_needed.csv", index=False, float_format="%.4f")
print(S.to_string(index=False, float_format="%.3f"))
