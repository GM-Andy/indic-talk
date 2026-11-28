"""PREREG_SELECTIVE Part A: XWC-M selective judge (cross-window consistency score, Mondrian conformal decision).

Stage 1 (features): per-window SyncNet v2 embeddings from research/swarm/decision_judge/embed.py
(OUT/<uid>__r100.npz with v, a; T x 1024) -> one row per (video, audio) pair:
  positives (own audio), 20 same-language swap donors (other speakers), hard shifts +-8, +-12 windows.
Stage 2 (decide): fit g and the competence model on English train speakers, conformal thresholds on English
calibration speakers, report on held-out speakers (calib == 0).

Usage:
  python xwc_judge.py features --emb EMB --sample sample.csv --wav_dir VERSIONS --out feats.csv [--donors 20]
  python xwc_judge.py decide --feats feats.csv --out OUTDIR [--smoke 1]
sample.csv: uid, lang, speaker, calib (1 = calibration half, 0 = evaluation half). English calib == 1 speakers
are split 50/50 by a fixed hash into "train" (fits g, T0, competence, typicality) and "cal" (conformal).
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

LAGS = np.arange(-15, 16)
SEARCH = 3
ALPHA, BETA = 0.01, 0.05
MIN_POS, MIN_NEG = 19, 99


def spk_half(s):
    return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 2  # 0 = train, 1 = cal


def dist_matrix(v, a, shift=0):
    """D[w, k] = ||v[w] - a[w + LAGS[k] + shift]|| for windows where every lag is valid."""
    T = min(len(v), len(a))
    lo, hi = 15 + max(0, -shift), T - 15 - max(0, shift)
    if hi - lo < 10:
        return None
    w = np.arange(lo, hi)
    idx = w[:, None] + LAGS[None, :] + shift
    return np.linalg.norm(v[w][:, None, :] - a[idx], axis=-1)


def corr_feats(D):
    m = D.mean(0)
    c = np.where(np.abs(LAGS) <= SEARCH)[0]
    ks = c[np.argmin(m[c])]
    s = np.median(m) - m[ks]
    mw = np.median(D, 1) - D[:, ks]          # per-window margin at the searched lag
    return dict(s=s, tstar=int(LAGS[ks]), ks=int(ks), mw=mw, D=D)


def audio_evidence(wav):
    from scipy.io import wavfile
    sr, x = wavfile.read(wav)
    x = (x[:, 0] if x.ndim > 1 else x).astype(np.float32)
    n = int(0.025 * sr); h = int(0.010 * sr)
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    e = np.log(np.mean(fr ** 2, 1) + 1e-6)
    voiced = np.mean(e > (np.percentile(e, 95) - 3.0))         # frames within 30 dB-ish (ln units) of loud level
    onset = np.mean(np.clip(np.diff(e), 0, None))
    return float(voiced * onset)


def features(A):
    S = pd.read_csv(A.sample, dtype={"uid": str, "speaker": str})
    emb = {}
    for u in S.uid:
        f = Path(A.emb) / f"{u}__r100.npz"
        if f.exists():
            z = np.load(f)
            emb[u] = (z["v"].astype(np.float32), z["a"].astype(np.float32))
    S = S[S.uid.isin(emb)].reset_index(drop=True)
    print(f"clips with embeddings: {len(S)}", flush=True)
    aev = {u: audio_evidence(Path(A.wav_dir) / u / "r100.wav") for u in S.uid}
    vmot = {u: float(np.mean(np.linalg.norm(np.diff(emb[u][0], axis=0), axis=1))) for u in S.uid}
    rng = np.random.default_rng(0)
    rows = []
    for i, r in S.iterrows():
        v, a = emb[r.uid]
        pool = S[(S.lang == r.lang) & (S.speaker != r.speaker)].uid.values
        donors = rng.choice(pool, min(A.donors, len(pool)), replace=False) if len(pool) else []
        pairs = [("pos", r.uid, 0)] + [("swap", d, 0) for d in donors] + [("shift", r.uid, k) for k in (-12, -8, 8, 12)]
        for kind, au, sh in pairs:
            aa = emb[au][1]
            if kind == "swap" and len(aa) < len(v):
                aa = np.concatenate([aa, aa[:len(v) - len(aa)]])  # loop donor audio to cover the clip
            D = dist_matrix(v, aa, sh)
            if D is None:
                continue
            f = corr_feats(D)
            rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, kind=kind, audio=au, shift=sh,
                             y=int(kind == "pos"), s=f["s"], tstar=f["tstar"], ks=f["ks"],
                             mw_mean=float(f["mw"].mean()), n_win=len(f["mw"]),
                             V=vmot[r.uid], S=aev[au]))
            rows[-1]["_D"] = D
            rows[-1]["_mw"] = f["mw"]
            rows[-1]["_amu"] = aa[:len(v)].mean(0)
            rows[-1]["_vmu"] = v.mean(0)
        if i % 50 == 0:
            print(f"{i}/{len(S)}", flush=True)
    # stash arrays for stage 2 in one npz next to the csv
    out = Path(A.out)
    np.savez_compressed(out.with_suffix(".npz"),
                        D=np.array([x.pop("_D").astype(np.float16) for x in rows], dtype=object),
                        mw=np.array([x.pop("_mw").astype(np.float16) for x in rows], dtype=object),
                        amu=np.stack([x.pop("_amu") for x in rows]).astype(np.float16),
                        vmu=np.stack([x.pop("_vmu") for x in rows]).astype(np.float16))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.groupby(["lang", "kind"]).size().unstack(), flush=True)


def softmin_feats(D, ks, T0):
    p = np.exp(-(D - D.min(1, keepdims=True)) / T0)
    p /= p.sum(1, keepdims=True)
    A = float(np.mean(p[:, max(0, ks - 1):ks + 2].sum(1)))
    pm = p.mean(0)
    H = float(-(pm * np.log(pm + 1e-12)).sum())
    return A, H


def maha_fit(X, k=20):
    mu = X.mean(0)
    U, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
    P = Vt[:k]
    Z = (X - mu) @ P.T
    var = Z.var(0) + 1e-6
    return mu, P, var


def maha(X, fit):
    mu, P, var = fit
    Z = (X - mu) @ P.T
    return np.sqrt(((Z ** 2) / var).sum(1))


def logit_fit(X, y, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, y)


def decide(A):
    df = pd.read_csv(A.feats, dtype={"uid": str, "speaker": str, "audio": str})
    z = np.load(Path(A.feats).with_suffix(".npz"), allow_pickle=True)
    D, MW, amu, vmu = list(z["D"]), list(z["mw"]), z["amu"].astype(np.float32), z["vmu"].astype(np.float32)
    if A.train_feats:   # dev run: English train = separate training speakers (MultiTalk fine-tune tracks)
        df["half"] = np.where(df.calib == 1, 1, 2)
        t = pd.read_csv(A.train_feats, dtype={"uid": str, "speaker": str, "audio": str})
        zt = np.load(Path(A.train_feats).with_suffix(".npz"), allow_pickle=True)
        t["half"], t["lang"] = 0, "en"
        df = pd.concat([df, t], ignore_index=True)
        D += list(zt["D"]); MW += list(zt["mw"])
        amu = np.concatenate([amu, zt["amu"].astype(np.float32)]); vmu = np.concatenate([vmu, zt["vmu"].astype(np.float32)])
    else:               # smoke: split English calib == 1 speakers into train and cal halves
        df["half"] = np.where(df.calib == 1, df.speaker.map(spk_half), 2)   # 0 train, 1 cal, 2 eval
    en = df.lang.eq("en")
    tr = en & df.half.eq(0)
    cal = en & df.half.eq(1)
    ev = df.half.eq(2)
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    log = {}
    # T0: maximise mean log p_w(t = searched lag) on English train positives
    pos_tr = np.where(tr & df.y.eq(1))[0]
    best = None
    for T0 in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6):
        ll = []
        for i in pos_tr:
            d = D[i].astype(np.float32)
            lp = -(d - d.min(1, keepdims=True)) / T0
            lp -= np.log(np.exp(lp).sum(1, keepdims=True))
            ll.append(lp[:, int(df.ks[i])].mean())
        if best is None or np.mean(ll) > best[1]:
            best = (T0, float(np.mean(ll)))
    T0 = best[0]; log["T0"] = T0
    AH = np.array([softmin_feats(D[i].astype(np.float32), int(df.ks[i]), T0) for i in range(len(df))])
    df["A"], df["H"] = AH[:, 0], AH[:, 1]
    neg_tr = np.where(tr & df.y.eq(0))[0]
    q90 = np.percentile(np.concatenate([MW[i].astype(np.float32) for i in neg_tr]), 90)
    df["ninf"] = [float(np.mean(MW[i].astype(np.float32) > q90)) for i in range(len(df))]
    # typicality (audio, visual) vs English train positives
    fa, fv = maha_fit(amu[pos_tr]), maha_fit(vmu[pos_tr])
    df["F"], df["Fv"] = maha(amu, fa), maha(vmu, fv)
    fthr, fvthr = np.percentile(df.F[cal & df.y.eq(1)], 95), np.percentile(df.Fv[cal & df.y.eq(1)], 95)
    # score g
    gcols = ["s", "A", "H", "ninf"]
    g = logit_fit(df.loc[tr, gcols].values, df.y[tr].values)
    df["g"] = g.decision_function(df[gcols].values)
    # two-way comparator (i): threshold at 1% English calibration FAR on g and on raw s
    # competence model on (V, S): is the two-way decision at the 1% threshold correct? fit on English train
    thr_g = np.quantile(df.g[cal & df.y.eq(0)], 1 - ALPHA)
    correct = ((df.g >= thr_g).astype(int) == df.y).astype(int)
    comp = logit_fit(np.log(df.loc[tr, ["V", "S"]].clip(lower=1e-6).values), correct[tr].values)
    df["e"] = comp.predict_proba(np.log(df[["V", "S"]].clip(lower=1e-6).values))[:, 1]
    nt = 2 if A.smoke else 3
    cuts = np.quantile(df.e[cal & df.y.eq(1)], np.linspace(0, 1, nt + 1)[1:-1])
    df["ebin"] = np.searchsorted(cuts, df.e.values)
    df["typ"] = ((df.F <= fthr) & (df.Fv <= fvthr)).astype(int)
    df["bin"] = df.ebin * 2 + (1 - df.typ)
    # Mondrian class-conditional split conformal
    th = {}
    for b in sorted(df.bin.unique()):
        p = np.sort(df.g[cal & df.y.eq(1) & df.bin.eq(b)].values)
        n = np.sort(df.g[cal & df.y.eq(0) & df.bin.eq(b)].values)
        if len(p) < (A.min_pos or MIN_POS) or len(n) < MIN_NEG:
            th[int(b)] = None
            continue
        q_in = p[max(0, int(np.floor((len(p) + 1) * BETA)) - 1)]
        q_out = n[min(len(n), int(np.ceil((len(n) + 1) * (1 - ALPHA)))) - 1]
        th[int(b)] = (float(q_in), float(q_out), len(p), len(n))
    log["bins"] = th
    log["bin_counts_cal"] = df[cal].groupby(["bin", "y"]).size().unstack(fill_value=0).to_dict()

    def decide_row(gv, b):
        t = th.get(int(b))
        if t is None:
            return "abstain"
        inn, outt = gv >= t[0], gv <= t[1]
        return "accept" if inn and not outt else "reject" if outt and not inn else "abstain"
    df["dec"] = [decide_row(gv, b) for gv, b in zip(df.g, df.bin)]
    df["two_way"] = np.where(df.g >= thr_g, "accept", "reject")
    thr_s = np.quantile(df.s[cal & df.y.eq(0)], 1 - ALPHA)
    df["two_way_s"] = np.where(df.s >= thr_s, "accept", "reject")
    df.drop(columns=[]).to_csv(out / "decisions.csv", index=False)
    # speaker-weighted rates on the evaluation half
    E = df[ev]

    def rate(sub, col, val):
        if not len(sub):
            return np.nan
        return float(sub.groupby("speaker")[col].apply(lambda x: np.mean(x == val)).mean())
    res = []
    for lang, L in E.groupby("lang"):
        P, N = L[L.y.eq(1)], L[L.kind.eq("swap")]
        res.append(dict(lang=lang, n_spk=P.speaker.nunique(),
                        far_two_way=rate(N, "two_way", "accept"), frr_two_way=rate(P, "two_way", "reject"),
                        far_two_way_s=rate(N, "two_way_s", "accept"), frr_two_way_s=rate(P, "two_way_s", "reject"),
                        far_xwc=rate(N, "dec", "accept"), hard_frr_xwc=rate(P, "dec", "reject"),
                        abstain_pos=rate(P, "dec", "abstain"), abstain_neg=rate(N, "dec", "abstain"),
                        routed=float(np.mean(P[P.two_way.eq("reject")].dec.eq("abstain")))
                        if P.two_way.eq("reject").any() else np.nan))
    R = pd.DataFrame(res)
    R.to_csv(out / "summary.csv", index=False)
    json.dump(log, open(out / "fit_log.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in log.items() if k != "bin_counts_cal"}, indent=1, default=str))
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("features")
    f.add_argument("--emb", required=True); f.add_argument("--sample", required=True)
    f.add_argument("--wav_dir", required=True); f.add_argument("--out", required=True)
    f.add_argument("--donors", type=int, default=20)
    d = sp.add_parser("decide")
    d.add_argument("--feats", required=True); d.add_argument("--out", required=True)
    d.add_argument("--smoke", type=int, default=0); d.add_argument("--train_feats", default="")
    d.add_argument("--min_pos", type=int, default=0, help="smoke only: lower the n >= 19 rule to exercise the code")
    A = ap.parse_args()
    features(A) if A.cmd == "features" else decide(A)
