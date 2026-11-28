"""Score dev clips with every judge of PREREG_MODERN.md under every dose.

python score.py --feat_dir DIR --sample dev.csv --doses clean,... --runs RUN1,RUN2,... --out scores.csv
dev.csv: uid, lang, speaker, dataset (speaker ids already prefixed by dataset).
Pairs per clip and dose (same design as research/fix/xwc_judge.py): own audio at shift 0 (pos), 20 donors
= other speakers of the same language (swap, seeded by uid), own audio shifted by +-8 and +-12 frames
(shift). Only the video is dosed; audio is always clean.
Judges: sn (stock SyncNet v2, minus distance), pe0 (zero-shot PE-AV frame cosine), and one judge per trained
head run (h_<vfeat>_s<seed>, cosine of head embeddings). Score = best lag value within +-3 minus the
median over +-15 (common.contrast); best_lag is reported.
"""
import argparse, hashlib, os, sys, time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LAGS, SEARCH, load_feats, loop_to, prep  # noqa: E402
from head import Head  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SHIFTS = (-12, -8, 8, 12)


def curves(v, A, shifts, metric):
    """v [T, d], A [K, T, d], shifts [K] -> [K, 31] mean similarity at each lag (torch, batched)."""
    T = v.shape[0]
    out = torch.full((A.shape[0], len(LAGS)), float("nan"))
    lags = torch.as_tensor(LAGS, device=v.device)
    for k in range(A.shape[0]):
        sh = int(shifts[k])
        lo, hi = 15 + max(0, -sh), T - 15 - max(0, sh)
        if hi - lo < 10:
            continue
        t = torch.arange(lo, hi, device=v.device)
        idx = t[:, None] + lags[None, :] + sh
        a = A[k][idx]                                              # [n, 31, d]
        vv = v[t][:, None, :]
        if metric == "cos":
            s = torch.nn.functional.cosine_similarity(vv, a, dim=-1)
        else:
            s = -(vv - a).norm(dim=-1)
        out[k] = s.mean(0).float().cpu()
    return out.numpy()


def contrast_rows(C):
    near = np.abs(LAGS) <= SEARCH
    Cn = np.where(near[None], C, -np.inf)
    k = np.nanargmax(Cn, 1)
    best = C[np.arange(len(C)), k]
    return best - np.nanmedian(C, 1), LAGS[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True, help="comma list of feature dirs"); ap.add_argument("--sample", required=True)
    ap.add_argument("--doses", default="clean"); ap.add_argument("--runs", default="")
    ap.add_argument("--judges", default="sn,pe0"); ap.add_argument("--donors", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = pd.read_csv(a.sample, dtype=str)
    aud = {}
    for u in S.uid:
        z = load_feats(a.feat_dir, u, "audio")
        if z is not None:
            aud[u] = {k: z[k].astype(np.float32) for k in z}
    S = S[S.uid.isin(aud)].reset_index(drop=True)
    if a.limit:
        S = S.groupby("lang").head(a.limit).reset_index(drop=True)
    doses = a.doses.split(",")
    heads = []
    for r in [x for x in a.runs.split(",") if x]:
        if not os.path.exists(os.path.join(r, "model.pt")):
            print("missing run", r); continue
        ck = torch.load(os.path.join(r, "model.pt"), map_location="cpu")
        m = Head(ck["dv"]).to(DEV).eval(); m.load_state_dict(ck["state"])
        heads.append((f"h_{ck['vfeat']}_s{ck['args']['seed']}", ck["vfeat"], m))
    judges = [j for j in a.judges.split(",") if j]
    print("clips", len(S), "doses", doses, "judges", judges + [h[0] for h in heads], flush=True)
    with torch.no_grad():
        hA = {name: {u: m.ea(torch.from_numpy(prep(aud[u]["mms"], l2=False))[None].to(DEV))[0]
                     for u in S.uid if "mms" in aud[u]} for name, _, m in heads}
    rows, t0 = [], time.time()
    for i, r in enumerate(S.itertuples()):
        pool = S[(S.lang == r.lang) & (S.speaker != r.speaker)].uid.tolist()
        rs = np.random.default_rng(int(hashlib.md5(r.uid.encode()).hexdigest()[:8], 16))
        donors = list(rs.choice(pool, min(a.donors, len(pool)), replace=False)) if pool else []
        partners = [r.uid] + donors + [r.uid] * len(SHIFTS)
        kinds = ["pos"] + ["swap"] * len(donors) + ["shift"] * len(SHIFTS)
        shifts = [0] + [0] * len(donors) + list(SHIFTS)
        for d in doses:
            z = load_feats(a.feat_dir, r.uid, d)
            if z is None:
                continue
            vid = {k: v for k, v in z.items() if k != "mvsr_lang"}
            res = {}
            for j in judges:
                vk, ak, metric = {"sn": ("sn_v", "sn_a", "negdist"), "pe0": ("pe_v", "pe_a", "cos")}[j]
                if vk not in vid or ak not in aud[r.uid]:
                    continue
                v = torch.from_numpy(vid[vk].astype(np.float32)).to(DEV)
                T = len(v)
                A = torch.from_numpy(np.stack([loop_to(aud[p][ak], T) for p in partners])).to(DEV)
                C = np.concatenate([curves(v, A[c:c + 5], shifts[c:c + 5], metric) for c in range(0, len(partners), 5)])
                res[j] = C
            for name, vf, m in heads:
                if vf not in vid:
                    continue
                with torch.no_grad():
                    ev = m.ev(torch.from_numpy(prep(vid[vf].astype(np.float32)))[None].to(DEV))[0]
                    T = len(ev)
                    A = torch.stack([hA[name][p][:T] if len(hA[name][p]) >= T else
                                     torch.from_numpy(loop_to(hA[name][p].cpu().numpy(), T)).to(DEV) for p in partners])
                    res[name] = curves(ev, A, shifts, "cos")
            for j, C in res.items():
                sc, bl = contrast_rows(C)
                for k in range(len(partners)):
                    rows.append((r.uid, r.lang, r.dataset, r.speaker, d, kinds[k], partners[k], shifts[k], j,
                                 float(sc[k]), int(bl[k]) if np.isfinite(sc[k]) else 99))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(S)} clips, {time.time() - t0:.0f} s", flush=True)
    cols = ["uid", "lang", "dataset", "speaker", "dose", "kind", "partner", "shift", "judge", "score", "best_lag"]
    pd.DataFrame(rows, columns=cols).to_csv(a.out, index=False)
    print(f"done: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
