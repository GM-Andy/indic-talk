"""Centrepiece 2: find the "how much the lips move" direction in SyncNet v2's embedding and erase it
(research/course/PREREG_COURSE.md). Zero training.

Each study clip was embedded three times by course/eval_fix.py --dump: as is, and with the fast
lower-face motion scaled by 0.5 and 2 (pixel edit, audio and timing untouched, so all three are in
sync). The per-window difference D = v(gain 2) - v(gain 0.5) is what changing only the size of the
lip movement does to the embedding.
Erasers, fitted on English calibration speakers only, applied to video and audio embeddings
before the stock LSE-C rule:
  motion_r   orthogonal projection removing the top-r principal directions of D (r = 1..64)
  leace      LEACE (Belrose et al. 2023), closed-form least-squares concept erasure, concept =
             log motion gain (-log 2, 0, log 2) over the three versions of each window
  rand_r     control: a random r-dimensional subspace (5 draws, mean reported)
  varpc_r    control: the top-r principal directions of the embeddings themselves
  mperp_r    motion_r after removing the span of varpc_r (motion directions that are not
             high-variance directions)
  vperp_r    varpc_r after removing the span of motion_r
  erase_dirs.json also holds the principal angles (cosines) between motion_r and varpc_r.
Output: OUT/erase_scores.csv (uid, lang, speaker, calib, cond, score, score_swap, score_g05,
score_g2) and OUT/erase_dirs.json (share of D's energy captured by each rank).
Usage: python erase.py --emb DIR --sample sample_used.csv --out OUT
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--emb", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ranks", default="1,2,4,8,16,32,64")
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)
VS = 15
S = pd.read_csv(A.sample, dtype={"uid": str, "speaker": str})
E = {}
for f in glob.glob(f"{A.emb}/*.npz"):
    z = np.load(f)
    if all(k in z for k in ("v", "a", "a_swap", "v_gain0.5", "v_gain2")):
        E[os.path.basename(f)[:-4]] = {k: z[k].astype(np.float64) for k in z.files}
S = S[S.uid.isin(E)].reset_index(drop=True)
cal = S[(S.lang == "en") & (S.calib == 1)].uid.tolist()
print("clips", len(S), "English calibration", len(cal), flush=True)


def lse(v, a):
    T = min(len(v), len(a)); v, a = v[:T], a[:T]
    ap_ = np.concatenate([np.zeros((VS, a.shape[1])), a, np.zeros((VS, a.shape[1]))])
    c = np.array([np.sqrt(((v - ap_[k:k + T] + 1e-6) ** 2).sum(1)).mean() for k in range(2 * VS + 1)])
    return float(np.median(c) - c.min())


D = np.concatenate([E[u]["v_gain2"] - E[u]["v_gain0.5"] for u in cal])
Vc = np.concatenate([E[u]["v"] for u in cal])
mu_all = np.concatenate([Vc] + [E[u]["a"] for u in cal]).mean(0)
U_D = np.linalg.svd(D - D.mean(0), full_matrices=False)[2]
U_V = np.linalg.svd(Vc - Vc.mean(0), full_matrices=False)[2]
sv = np.linalg.svd(D - D.mean(0), compute_uv=False) ** 2
ranks = [int(r) for r in A.ranks.split(",")]
info = {"energy_share": {r: float(sv[:r].sum() / sv.sum()) for r in ranks}, "n_windows": len(D)}

# LEACE for a scalar concept z: X' = X - W^+ P W (X - mu), W = Sigma_xx^{-1/2}, P = projection on W Sigma_xz
X = np.concatenate([np.concatenate([E[u]["v_gain0.5"], E[u]["v"], E[u]["v_gain2"]]) for u in cal])
z = np.concatenate([np.r_[np.full(len(E[u]["v"]), -np.log(2)), np.zeros(len(E[u]["v"])), np.full(len(E[u]["v"]), np.log(2))]
                    for u in cal])
mx = X.mean(0); Xc = X - mx; zc = z - z.mean()
C = Xc.T @ Xc / len(X) + 1e-4 * np.eye(X.shape[1])
w, Q = np.linalg.eigh(C)
Wm = Q @ np.diag(w ** -0.5) @ Q.T; Wp = Q @ np.diag(w ** 0.5) @ Q.T
b = Wm @ (Xc.T @ zc / len(X)); b = b / np.linalg.norm(b)
L_E = Wp @ np.outer(b, b) @ Wm  # x' = x - L_E (x - mx)
info["leace_check_corr_before"] = float(np.corrcoef(Xc @ (Xc.T @ zc), zc)[0, 1])
Xe = Xc - Xc @ L_E.T
info["leace_check_cov_after"] = float(np.abs(Xe.T @ zc / len(X)).max())


def proj(U):
    return lambda x: x - (x - mu_all) @ U.T @ U


def perp(U, W):
    """orthonormal basis of span(U) with span(W) removed (W orthonormal rows)."""
    R = U - (U @ W.T) @ W
    q, s_, _ = np.linalg.svd(R.T, full_matrices=False)
    return q[:, s_ > 1e-6].T


erasers = {"stock": lambda x: x, "leace": lambda x: x - (x - mx) @ L_E.T}
info["cos_motion_varpc"] = {}
for r in ranks:
    erasers[f"motion_{r}"] = proj(U_D[:r])
    erasers[f"varpc_{r}"] = proj(U_V[:r])
    if r <= 16:
        info["cos_motion_varpc"][r] = [float(c) for c in np.linalg.svd(U_D[:r] @ U_V[:r].T, compute_uv=False)]
        mp, vp = perp(U_D[:r], U_V[:r]), perp(U_V[:r], U_D[:r])
        if len(mp):
            erasers[f"mperp_{r}"] = proj(mp)
        if len(vp):
            erasers[f"vperp_{r}"] = proj(vp)
    for d in range(5):
        Qr = np.linalg.qr(np.random.default_rng(d).standard_normal((X.shape[1], r)))[0].T
        erasers[f"rand_{r}_d{d}"] = proj(Qr)

rows = []
for i, r in enumerate(S.itertuples()):
    e = E[r.uid]
    for name, f in erasers.items():
        v, a = f(e["v"]), f(e["a"])
        rows.append(dict(uid=r.uid, lang=r.lang, speaker=r.speaker, calib=r.calib, cond=name,
                         score=lse(v, a), score_swap=lse(v, f(e["a_swap"])),
                         score_g05=lse(f(e["v_gain0.5"]), a), score_g2=lse(f(e["v_gain2"]), a)))
    if i % 50 == 0:
        print(i, len(S), flush=True)
df = pd.DataFrame(rows)
# average the random draws into one condition per rank (paired with the same clips)
rd = df[df.cond.str.startswith("rand_")].copy()
rd["cond"] = rd.cond.str.replace(r"_d\d+$", "", regex=True)
rd = rd.groupby(["uid", "lang", "speaker", "calib", "cond"], as_index=False).mean(numeric_only=True)
df = pd.concat([df[~df.cond.str.startswith("rand_")], rd])
df.to_csv(f"{A.out}/erase_scores.csv", index=False)
json.dump(info, open(f"{A.out}/erase_dirs.json", "w"), indent=1)
print("done", json.dumps(info)[:300], flush=True)
