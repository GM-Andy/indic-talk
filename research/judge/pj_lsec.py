"""Where does LSE-C's language gap come from? Exact LSE-C and variants rebuilt from cached SyncNet v2
window embeddings, with a per-clip cohort null. CPU only.

python pj_lsec.py --emb_dir EMB --manifest judge_sample.csv --version r100 --out lsec_scores.csv [--K 300]
SyncNetInstance.evaluate (joonson/syncnet_python) computes, for vshift = 15:
  audio features zero-padded by 15 windows at both ends; dists[t, k] = ||v_t - a_pad[t + k]||, k = 0..30;
  mdist[k] = mean_t dists[t, k]; conf (LSE-C) = median_k mdist - min_k mdist; offset = 15 - argmin.
Judges written (higher = more in sync for every column):
  lsec_official   exactly the above (padded, min and median over all 31 offsets)
  lsec_nopad      same, but mean over valid (unpadded) windows only
  lsec_atzero     median_k mdist - min of mdist within +-1 of the English zero point (no offset search)
  dist_atzero     -(min of mdist within +-1 of the English zero point), no median subtraction
For each, z and rank p against the same statistic with the audio of K other-speaker clips.
"""
import argparse, hashlib, os

import numpy as np
import pandas as pd
import torch

VS = 15


def mdist_batch(v, A, pad=True):
    """v [T,D]; A [K,T,D] (already cut/padded to T). Returns mdist [K, 31]."""
    K, T, D = A.shape
    Ap = torch.cat([torch.zeros(K, VS, D), A, torch.zeros(K, VS, D)], 1)             # [K, T+30, D]
    G = torch.einsum("td,ksd->kts", v, Ap)                                          # [K, T, T+30]
    n2 = (Ap ** 2).sum(-1)                                                          # [K, T+30]
    idx = torch.arange(T)[:, None] + torch.arange(2 * VS + 1)[None]                # [T, 31]
    Gb = torch.gather(G, 2, idx[None].expand(K, -1, -1))                            # [K, T, 31]
    d2 = (v ** 2).sum(-1)[None, :, None] + n2[:, idx] - 2 * Gb
    d = d2.clamp(min=0).sqrt()
    if pad:
        return d.mean(1)
    valid = ((idx >= VS) & (idx < T + VS)).float()[None]                            # unpadded rows
    return (d * valid).sum(1) / valid.sum(1).clamp(min=1)


def fit(a, T):
    a = a[:T]
    return np.concatenate([a, np.zeros((T - len(a), a.shape[1]), a.dtype)]) if len(a) < T else a


def stats(md, z0):
    """md [K,31] -> dict of statistics (higher = more in sync)."""
    med = md.median(1).values
    near = md[:, VS + z0 - 1: VS + z0 + 2].min(1).values
    return {"lsec_official": med - md.min(1).values, "lsec_atzero": med - near, "dist_atzero": -near}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--version", default="r100"); ap.add_argument("--K", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
    man = pd.read_csv(a.manifest, dtype=str).drop_duplicates("uid")
    man["lang"] = man["lang"] if "lang" in man else man["group"]
    E = {}
    for u in man.uid:
        f = os.path.join(a.emb_dir, f"{u}__{a.version}.npz")
        if os.path.exists(f):
            s = np.load(f); E[u] = (s["v"].astype(np.float32), s["a"].astype(np.float32))
    man = man[man.uid.isin(E)].reset_index(drop=True)
    print(f"clips with embeddings: {len(man)}", flush=True)
    # English zero point: argmin of padded mdist on English true clips
    zs = []
    for u in man[man.lang == "en"].uid[:200]:
        v, au = E[u]; T = min(len(v), len(au))
        md = mdist_batch(torch.from_numpy(v[:T]), torch.from_numpy(fit(au, T))[None])[0]
        zs.append(int(md.argmin()) - VS)
    z0 = int(np.clip(np.median(zs), -5, 5)); print("English zero point (windows):", z0, flush=True)
    rows = []
    for i, r in man.iterrows():
        v, au = E[r.uid]; T = min(len(v), len(au)); vt = torch.from_numpy(v[:T])
        pool = man[man.speaker_id != r.speaker_id].uid.tolist()
        rs = np.random.default_rng(int(hashlib.md5(r.uid.encode()).hexdigest()[:8], 16))
        coh = list(rs.choice(pool, min(a.K, len(pool)), replace=False))
        A = torch.from_numpy(np.stack([fit(au, T)] + [fit(E[w][1], T) for w in coh]))
        res = {}
        for pad in (True, False):
            st = stats(mdist_batch(vt, A, pad=pad), z0)
            if pad:
                res.update(st)
            else:
                res["lsec_nopad"] = st["lsec_official"]
        for j, x in res.items():
            x = x.numpy(); s0, null = x[0], x[1:]
            p = (1 + (null >= s0).sum()) / (1 + len(null)); z = (s0 - null.mean()) / (null.std() + 1e-9)
            base = dict(uid=r.uid, dataset="talkvid", lang=r.lang, speaker_id=r.speaker_id, audio_shift=0, judge=j)
            rows.append(dict(base, version="r100", raw=s0, z=z, p=p))
            pz = (1 + (null[1:] >= null[0]).sum()) / len(null); zz = (null[0] - null[1:].mean()) / (null[1:].std() + 1e-9)
            rows.append(dict(base, version="swap", raw=null[0], z=zz, p=pz))      # pseudo-swap: first cohort audio
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(man)}", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False); print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
