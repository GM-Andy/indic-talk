"""Evidence-aware sequential judge (EASJ) on frozen SyncNet v2 window embeddings. PREREG_EASJ.md.

Usage: python easj.py --emb DIR --sample sample_used.csv --lipspeed lipspeed.csv --out OUT
       [--ver r100] [--calib_langs en] [--null both|shift|cross]
Writes OUT/clips_<ver>.csv (per clip and pair: stock LSE-C, Z, decisions, windows read) and
OUT/summary_<ver>.json / .md (P1 to P5 with speaker-bootstrap CIs).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--emb", required=True); ap.add_argument("--sample", required=True)
ap.add_argument("--lipspeed", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ver", default="r100", help="version of the true pairs to judge (r100, r076, r132)")
ap.add_argument("--calib_langs", default="en")
ap.add_argument("--null", default="both", choices=["both", "shift", "cross"])
ap.add_argument("--n_cross", type=int, default=100); ap.add_argument("--n_shift", type=int, default=40)
ap.add_argument("--fa", type=float, default=0.01); ap.add_argument("--beta", type=float, default=0.05)
ap.add_argument("--step", type=int, default=5); ap.add_argument("--min_n", type=int, default=25)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--k_fc", type=int, default=8)
ap.add_argument("--cos", type=int, default=0, help="1: distance 1 - cosine (StableSyncNet embeddings)")
ap.add_argument("--tag", default="")
ap.add_argument("--thresholds", default="", help="summary json of an r100 run: reuse its thresholds and capacity model (S1)")
ap.add_argument("--seq_rej", type=int, default=1, help="1: amendment 1 reject boundary; 0: per-look z_beta (original)")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
VS = 15
LAGS = np.arange(-VS, VS + 1)
ZB = {0.05: 1.6449, 0.01: 2.3263, 0.1: 1.2816}[A.beta]

S = pd.read_csv(A.sample, dtype={"uid": str, "partner": str, "speaker": str})
LS = pd.read_csv(A.lipspeed, dtype={"uid": str})
S = S.merge(LS[["uid", "lip_speed_mp"]], on="uid", how="left")


def fit_tracks(x, T):
    """Tile or trim an audio track to length T (impostor audio from another clip)."""
    if len(x) >= T:
        return x[:T]
    return np.concatenate([x] * (T // len(x) + 1))[:T]


def load(uid, ver):
    f = f"{A.emb}/{uid}__{ver}.npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return {k: z[k].astype(np.float32) for k in z.files}


E = {r.uid: load(r.uid, "r100") for r in S.itertuples()}
for r in S.itertuples():  # swapped audio = the partner's own audio embedding (audio tower ignores the video)
    if E[r.uid] is not None and "a_swap" not in E[r.uid] and isinstance(r.partner, str) and E.get(r.partner) is not None:
        E[r.uid]["a_swap"] = fit_tracks(E[r.partner]["a"], len(E[r.uid]["a"]))
if A.cos:
    for x in E.values():
        if x is not None:
            for k in ("v", "a", "a_swap"):
                if k in x:
                    x[k] = x[k] / (np.linalg.norm(x[k], axis=1, keepdims=True) + 1e-6)
S = S[[E[u] is not None and "a_swap" in E[u] for u in S.uid]].reset_index(drop=True)
EV = E if A.ver == "r100" else {r.uid: load(r.uid, A.ver) for r in S.itertuples()}
print("clips", len(S), S.groupby(["calib", "lang"]).size().to_dict(), flush=True)


def lag_dists(v, B):
    """v [T,D]; B [J,T,D] audio tracks (zero-padded beyond the ends, as the stock judge).
    Returns D [J,T,31] with D[j,t,k] = ||v_t - B[j, t + LAGS[k]]||."""
    J, T, _ = B.shape
    vv = (v ** 2).sum(1)  # T
    Bp = np.concatenate([np.zeros((J, VS, B.shape[2]), np.float32), B, np.zeros((J, VS, B.shape[2]), np.float32)], 1)
    bb = (Bp ** 2).sum(2)  # J, T+2VS
    G = np.einsum("td,jsd->jts", v, Bp, optimize=True)  # J,T,T+2VS
    idx = np.arange(T)[:, None] + np.arange(2 * VS + 1)[None]  # T,31 into padded
    g = np.take_along_axis(G, np.broadcast_to(idx, (J, T, 2 * VS + 1)), 2)
    d2 = vv[None, :, None] + bb[:, idx] - 2 * g
    if A.cos:  # unit vectors: 1 - cos = d2 / 2 (zero padding gives distance 1)
        return np.where(bb[:, idx] > 0, d2 / 2, 1.0).astype(np.float32)
    return np.sqrt(np.maximum(d2, 0) + 1e-12)


def lse_curve(D, ns):
    """Stock LSE-C on windows 1..n for each n in ns. D [J,T,31] -> [J, len(ns)]."""
    C = np.cumsum(D, 1)
    out = []
    for n in ns:
        c = C[:, n - 1] / n
        out.append(np.median(c, 1) - c.min(1))
    return np.stack(out, 1)


CACHE = f"{A.out}/scored_cos{A.cos}_{A.ver}_{A.null}.pkl"
rng = np.random.default_rng(0)
CAL = S[S.calib == 1]
cross_pool = CAL.uid.tolist()
spk = dict(zip(S.uid, S.speaker))
rows = []
for r in (S.itertuples() if not os.path.exists(CACHE) else []):
    xv = EV[r.uid]
    if xv is None:
        continue
    v = xv["v"]
    T = min(len(v), len(xv["a"]), len(E[r.uid]["a_swap"]))
    v = v[:T]
    ns = list(range(A.min_n, T + 1, A.step))
    if not ns or ns[-1] != T:
        ns.append(T)
    ns = [n for n in ns if n >= min(A.min_n, T)]
    others = [u for u in cross_pool if spk[u] != r.speaker]
    pick = rng.choice(len(others), min(A.n_cross, len(others)), replace=False)
    cross = np.stack([fit_tracks(E[others[i]]["a"], T) for i in pick])
    # motion of the video embedding (evidence proxy, video only)
    mot = np.r_[0, np.linalg.norm(np.diff(v, axis=0), axis=1)]
    motc = np.cumsum(mot)
    for pair, aud in (("true", xv["a"][:T]), ("swap", E[r.uid]["a_swap"][:T])):
        sh = np.arange(25, T - 25 + 1)
        sh = sh[np.linspace(0, len(sh) - 1, min(A.n_shift, len(sh))).astype(int)] if len(sh) else sh
        nulls = []
        if A.null in ("both", "shift") and len(sh):
            nulls.append(np.stack([np.roll(aud, s, 0) for s in sh]))
        if A.null in ("both", "cross"):
            nulls.append(cross)
        if not nulls:  # clip too short for shifts beyond 1 s: fall back to the cross-speaker bank
            nulls.append(cross)
        NB = np.concatenate(nulls)
        c_test = lse_curve(lag_dists(v, aud[None]), ns)[0]
        c_null = lse_curve(lag_dists(v, NB), ns)
        mu, sd = c_null.mean(0), c_null.std(0) + 1e-6
        Z = (c_test - mu) / sd
        D1 = lag_dists(v, aud[None])[0].mean(0)
        rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, lip=r.lip_speed_mp,
                         pair=pair, T=T, lse=float(c_test[-1]), z_end=float(Z[-1]),
                         off=int(-LAGS[D1.argmin()]),
                         ns=json.dumps(ns), z=json.dumps([round(float(q), 4) for q in Z]),
                         logsd=json.dumps([round(float(q), 4) for q in np.log(sd)]),
                         mot=json.dumps([round(float(motc[n - 1] / n), 4) for n in ns])))
    if len(rows) % 100 == 0:
        print("scored", len(rows), flush=True)
if os.path.exists(CACHE):
    D = pd.read_pickle(CACHE)
else:
    D = pd.DataFrame(rows)
    for c in ("ns", "z", "logsd", "mot"):
        D[c] = D[c].apply(json.loads)
    D.to_pickle(CACHE)

# ------------------------------------------------------------------ calibration (calib == 1, chosen languages)
cl = A.calib_langs.split(",")
cal = D[(D.calib == 1) & D.lang.isin(cl)]
# stock threshold: accept if LSE-C >= t_stock, 1% of calibration swaps accepted
t_stock = float(np.quantile(cal[cal.pair == "swap"].lse, 1 - A.fa))
t_zfix = float(np.quantile(cal[cal.pair == "swap"].z_end, 1 - A.fa))
# capacity model on calibration true pairs, all looks pooled: Z ~ 1 + logsd + mot + log n
X, y = [], []
for r in cal[cal.pair == "true"].itertuples():
    for n, z, ls, m in zip(r.ns, r.z, r.logsd, r.mot):
        X.append([1, ls, m, np.log(n)]); y.append(z)
X, y = np.array(X), np.array(y)
w = np.linalg.lstsq(X, y, rcond=None)[0]
res_sd = float(np.std(y - X @ w))
# sequential accept threshold: 1% of calibration swaps ever cross it
mx = cal[cal.pair == "swap"].z.apply(max)
t_acc = float(np.quantile(mx, 1 - A.fa))
# amendment 1: reject boundary calibrated for sequential looks, like the accept boundary: beta of the
# calibration true pairs ever fall below it (per-look z_beta rejected about 10% of English true pairs).


def resid(r):
    return [(z - w @ np.array([1, ls, m, np.log(n)])) / res_sd for n, z, ls, m in zip(r.ns, r.z, r.logsd, r.mot)]


t_rej = float(np.quantile(cal[cal.pair == "true"].apply(lambda r: min(resid(r)), axis=1), A.beta)) if A.seq_rej else -ZB


if A.thresholds:  # S1: judge slowed/sped versions with the r100 calibration, not their own
    TH = json.load(open(A.thresholds))["thresholds"]
    t_stock, t_zfix, t_acc, t_rej = TH["stock_lse"], TH["zfix"], TH["seq_accept"], TH["seq_reject"]
    w, res_sd = np.array(TH["capacity_w"]), TH["res_sd"]


def decide(r):
    for i, (n, z, ls, m) in enumerate(zip(r.ns, r.z, r.logsd, r.mot)):
        if z >= t_acc:
            return "accept", n
        g = w @ np.array([1, ls, m, np.log(n)])
        if (z - g) / res_sd <= t_rej:
            return "reject", n
    return "abstain", r.ns[-1]


dec = D.apply(decide, axis=1)
D["easj"] = [d[0] for d in dec]; D["n_read"] = [d[1] for d in dec]
D["stock"] = np.where(D.lse >= t_stock, "accept", "reject")
D["zfix"] = np.where(D.z_end >= t_zfix, "accept", "reject")
# baseline 1 (oracle, uses language labels): per-language stock threshold at 1% FA, from all-language
# calibration swaps of that language
for l in D.lang.unique():
    cs = D[(D.calib == 1) & (D.lang == l) & (D.pair == "swap")].lse
    m = D.lang == l
    D.loc[m, "perlang"] = np.where(D.loc[m, "lse"] >= np.quantile(cs, 1 - A.fa), "accept", "reject")
# baseline 2 (label-free, FairCal-style, Salvador et al. 2022): k-means on the clip's mean video
# embedding (calibration half, all languages), per-cluster z-normalisation of LSE-C by that cluster's
# calibration swap scores, then one threshold at 1% FA on the English calibration swaps.
try:
    from sklearn.cluster import KMeans  # noqa: E402
except ImportError:  # minimal Lloyd's k-means with the same interface
    class KMeans:
        def __init__(self, k, n_init=10, random_state=0):
            self.k, self.n_init, self.rs = k, n_init, random_state

        def fit(self, X):
            g = np.random.default_rng(self.rs); best = None
            for _ in range(self.n_init):
                C = X[g.choice(len(X), self.k, replace=False)]
                for _ in range(100):
                    lab = ((X[:, None] - C[None]) ** 2).sum(2).argmin(1)
                    C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(self.k)])
                inert = ((X - C[lab]) ** 2).sum()
                if best is None or inert < best[0]:
                    best = (inert, C)
            self.C = best[1]; return self

        def predict(self, X):
            return ((X[:, None] - self.C[None]) ** 2).sum(2).argmin(1)
emb_mean = np.stack([EV[u]["v"].mean(0) if EV[u] is not None else E[u]["v"].mean(0) for u in D.uid])
calm = (D.calib == 1).values & (D.pair == "true").values
km = KMeans(A.k_fc, n_init=10, random_state=0).fit(emb_mean[calm])
D["cluster"] = km.predict(emb_mean)
st = D[(D.calib == 1) & (D.pair == "swap")].groupby("cluster").lse.agg(["mean", "std"])
D["fc"] = (D.lse - D.cluster.map(st["mean"])) / D.cluster.map(st["std"])
t_fc = float(np.quantile(D[(D.calib == 1) & D.lang.isin(cl) & (D.pair == "swap")].fc, 1 - A.fa))
D["faircal"] = np.where(D.fc >= t_fc, "accept", "reject")
cuts = np.quantile(D[(D.calib == 1) & (D.pair == "true")].lip.dropna(), [1 / 3, 2 / 3])
D["band"] = pd.cut(D.lip, [-np.inf, *cuts, np.inf], labels=["low", "mid", "high"]).astype(str)
D.drop(columns=["z", "logsd", "mot", "ns"]).to_csv(f"{A.out}/clips_{A.tag}{A.ver}_{A.null}_{A.calib_langs.replace(',', '')}.csv", index=False)

# ------------------------------------------------------------------ evaluation half
ev = D[D.calib == 0]
B = np.random.default_rng(1)


def boot_rate(df, fn, n_boot=None):
    """Point estimate and speaker-bootstrap CI (resample speakers within the subset).
    Rates of a 0/1 column use per-speaker sums (exact, fast); other statistics resample rows by index."""
    n_boot = n_boot or A.boot
    if not len(df):
        return [float("nan")] * 3
    pt = fn(df)
    codes, sp = pd.factorize(df.speaker)
    W = B.multinomial(len(sp), np.full(len(sp), 1 / len(sp)), size=n_boot)  # draws x speakers
    try:
        x = fn(df, per_row=True)
        sums = np.bincount(codes, weights=x, minlength=len(sp)); cnt = np.bincount(codes, minlength=len(sp))
        bs = (W @ sums) / np.maximum(W @ cnt, 1)
    except TypeError:
        idx = [np.where(codes == i)[0] for i in range(len(sp))]
        bs = []
        for w in W[:min(n_boot, 500)]:
            take = np.concatenate([np.repeat(idx[i], k) for i, k in enumerate(w) if k])
            bs.append(fn(df.iloc[take]))
    return [round(float(pt), 4), round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4)]


def rate(col, val):
    def f(d, per_row=False):
        x = (d[col] == val).values.astype(float)
        return x if per_row else x.mean()
    return f


def auc(df, col):
    t = df[df.pair == "true"][col].values; s = df[df.pair == "swap"][col].values
    if not len(t) or not len(s):
        return np.nan
    return float((t[:, None] > s[None]).mean() + 0.5 * (t[:, None] == s[None]).mean())


R = dict(thresholds=dict(stock_lse=t_stock, zfix=t_zfix, seq_accept=t_acc, seq_reject=t_rej, capacity_w=w.tolist(), res_sd=res_sd,
                         band_cuts=cuts.tolist()), n_eval=int(ev.uid.nunique()), groups={})
for key, sub in [("all", ev)] + [(l, ev[ev.lang == l]) for l in sorted(ev.lang.unique())] + \
        [(f"band_{b}", ev[ev.band == b]) for b in ("low", "mid", "high")]:
    t, s = sub[sub.pair == "true"], sub[sub.pair == "swap"]
    g = dict(n_true=len(t), n_swap=len(s))
    g["stock_FA"] = boot_rate(s, rate("stock", "accept"))
    g["stock_FR"] = boot_rate(t, rate("stock", "reject"))
    g["zfix_FA"] = boot_rate(s, rate("zfix", "accept"))
    g["zfix_FR"] = boot_rate(t, rate("zfix", "reject"))
    for b in ("perlang", "faircal"):
        g[f"{b}_FA"] = boot_rate(s, rate(b, "accept"))
        g[f"{b}_FR"] = boot_rate(t, rate(b, "reject"))
    g["auc_faircal"] = boot_rate(sub, lambda d: auc(d, "fc"))
    g["easj_FA"] = boot_rate(s, rate("easj", "accept"))
    g["easj_hardFR"] = boot_rate(t, rate("easj", "reject"))
    g["easj_abstain_true"] = boot_rate(t, rate("easj", "abstain"))
    g["easj_abstain_swap"] = boot_rate(s, rate("easj", "abstain"))
    g["easj_swap_rejected"] = boot_rate(s, rate("easj", "reject"))
    g["auc_stock"] = boot_rate(sub, lambda d: auc(d, "lse"))
    g["auc_zfix"] = boot_rate(sub, lambda d: auc(d, "z_end"))
    g["windows_read_frac"] = round(float((sub.n_read / sub["T"]).mean()), 4)
    g["windows_read_mean"] = round(float(sub.n_read.mean()), 1)
    R["groups"][key] = g
tag = f"{A.tag}{A.ver}_{A.null}_{A.calib_langs.replace(',', '')}"
json.dump(R, open(f"{A.out}/summary_{tag}.json", "w"), indent=1)
lines = [f"# EASJ {tag}: evaluation half, {R['n_eval']} clips", "",
         "Rates: point [95% speaker-bootstrap CI]. FA = swapped audio accepted. FR = true pair rejected.", "",
         "| group | n | stock FA | stock FR | per-lang FA | per-lang FR | FairCal FA | FairCal FR | Z-fixed FA | Z-fixed FR | EASJ FA | EASJ hard FR | EASJ abstain (true) | AUC stock | AUC FairCal | AUC Z | windows read |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
f = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"  # noqa: E731
for k, g in R["groups"].items():
    lines.append(f"| {k} | {g['n_true']} | {f(g['stock_FA'])} | {f(g['stock_FR'])} | {f(g['perlang_FA'])} | {f(g['perlang_FR'])} | {f(g['faircal_FA'])} | {f(g['faircal_FR'])} | {f(g['zfix_FA'])} | {f(g['zfix_FR'])} | "
                 f"{f(g['easj_FA'])} | {f(g['easj_hardFR'])} | {f(g['easj_abstain_true'])} | {f(g['auc_stock'])} | {f(g['auc_faircal'])} | "
                 f"{f(g['auc_zfix'])} | {g['windows_read_frac']:.2f} |")
open(f"{A.out}/summary_{tag}.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
