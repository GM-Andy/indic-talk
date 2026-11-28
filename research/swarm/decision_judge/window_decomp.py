"""EXPLORATORY diagnostic: is the Japanese in-sync deficit fewer informative windows or weaker
evidence per window? Frozen SyncNet v2, true pairs, all 604 clips.

Per window t of a true clip: margin m_t = median over lags of d_t(k) minus d_t(k*), at the clip's
best lag k* (stock LSE-C is close to the mean of m_t). A window is informative if m_t > 0.
Clip: share of informative windows p, mean margin of informative windows q+, of the others q-.
LSE-like mean margin = p*q+ + (1-p)*q-. Shapley split of the en minus ja gap in mean margin into a
"count" part (p) and a "strength" part (q+, q-). Speaker-bootstrap CIs (2,000 draws).
Usage: python window_decomp.py --emb DIR --sample sample_used.csv --lipspeed lipspeed.csv --out OUT
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--emb", required=True); ap.add_argument("--sample", required=True)
ap.add_argument("--lipspeed", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ver", default="r100")
ap.add_argument("--cos", type=int, default=0, help="1: unit-normalise embeddings first (StableSyncNet; distance sqrt(2 - 2 cos))")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
VS = 15; LAGS = np.arange(-VS, VS + 1)
S = pd.read_csv(A.sample, dtype={"uid": str, "speaker": str}).merge(pd.read_csv(A.lipspeed), on="uid", how="left")
rows = []
for r in S.itertuples():
    f = f"{A.emb}/{r.uid}__{A.ver}.npz"
    if not os.path.exists(f):
        continue
    z = np.load(f); v, a = z["v"].astype(np.float32), z["a"].astype(np.float32)
    T = min(len(v), len(a)); v, a = v[:T], a[:T]
    if A.cos:
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6); a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
    ap_ = np.concatenate([np.zeros((VS, a.shape[1]), np.float32), a, np.zeros((VS, a.shape[1]), np.float32)])
    idx = np.arange(T)[:, None] + np.arange(2 * VS + 1)[None]
    d = np.linalg.norm(v[:, None] - ap_[idx], axis=2)  # T x 31
    k = int(d.mean(0).argmin())
    m = np.median(d, 1) - d[:, k]
    inf = m > 0
    rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, lip=r.lip_speed_mp, T=T, lse=float(np.median(d.mean(0)) - d.mean(0)[k]),
                     mean_margin=float(m.mean()), p_inf=float(inf.mean()),
                     q_pos=float(m[inf].mean()) if inf.any() else 0.0, q_neg=float(m[~inf].mean()) if (~inf).any() else 0.0,
                     vnorm=float(np.linalg.norm(v, axis=1).mean()), anorm=float(np.linalg.norm(a, axis=1).mean()),
                     vmotion=float(np.linalg.norm(np.diff(v, axis=0), axis=1).mean())))
D = pd.DataFrame(rows); D.to_csv(f"{A.out}/window_decomp_{A.ver}.csv", index=False)


def split(en, ja):
    """Shapley split of mean margin gap en - ja into count (p) and strength (q+, q-)."""
    f = lambda p, qp, qn: p * qp + (1 - p) * qn  # noqa: E731
    pe, qpe, qne = en.p_inf.mean(), en.q_pos.mean(), en.q_neg.mean()
    pj, qpj, qnj = ja.p_inf.mean(), ja.q_pos.mean(), ja.q_neg.mean()
    count = 0.5 * ((f(pe, qpe, qne) - f(pj, qpe, qne)) + (f(pe, qpj, qnj) - f(pj, qpj, qnj)))
    strength = 0.5 * ((f(pe, qpe, qne) - f(pe, qpj, qnj)) + (f(pj, qpe, qne) - f(pj, qpj, qnj)))
    return count, strength


B = np.random.default_rng(0); out = []
en = D[D.lang == "en"]
for l in ["hi", "ja", "ko", "zh"]:
    ot = D[D.lang == l]
    c, s = split(en, ot)
    bs = []
    se, so = en.speaker.unique(), ot.speaker.unique()
    ge = {x: en[en.speaker == x] for x in se}; go = {x: ot[ot.speaker == x] for x in so}
    for _ in range(2000):
        e = pd.concat([ge[x] for x in B.choice(se, len(se))]); o = pd.concat([go[x] for x in B.choice(so, len(so))])
        cc, ss = split(e, o); bs.append((cc, ss, cc / (cc + ss) if cc + ss else np.nan))
    bs = np.array(bs)
    out.append(dict(lang=l, gap=round(c + s, 4), count=round(c, 4), strength=round(s, 4), count_share=round(c / (c + s), 3),
                    count_share_ci=[round(float(np.nanpercentile(bs[:, 2], q)), 3) for q in (2.5, 97.5)]))
T1 = D.groupby("lang")[["lse", "mean_margin", "p_inf", "q_pos", "q_neg", "lip", "vmotion", "vnorm"]].mean().round(3)
# within English: does lip speed act through count or strength? (Spearman)
cor = D[["lip", "p_inf", "q_pos", "lse"]].corr(method="spearman").round(2)
lines = ["# Window decomposition of the in-sync score (exploratory)", "", T1.to_markdown(), "",
         "Gap in mean margin, English minus language, split into count of informative windows and per-window strength:", "",
         pd.DataFrame(out).to_markdown(index=False), "", "Spearman, all clips:", "", cor.to_markdown()]
open(f"{A.out}/window_decomp_{A.ver}.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
