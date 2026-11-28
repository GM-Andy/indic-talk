"""Swarm internals sweep, Synchformer (research/swarm/internals/PREREG_SWEEP.md).

Reads the visual and audio tokens that 31_synch_internals.py already saved
(SYNCH_EMB/<exp>/<uid>__<ver>.npz, V [S*tv, 768], A [S*ta, 768], versions r076, r100, r132) and
runs the global transformer (re-implemented exactly as in 31, fidelity checked there) with a
residual-stream tap after the input (layer 0) and after each block (1..3). "Towers" are token
positions: v = visual tokens, a = audio tokens. Score = mzp, the margin of the +0.2 s class (the
measured zero point; see research/internals/RESULTS.md).
STEP=dump       DUMP/synch_<exp>/<uid>.npz in the same key format as 40_probe_conv.py, so
                40b_probe_analyse.py (STEP=dirs) fits directions and probes unchanged.
STEP=intervene  erase / steer at one layer on the positions of one tower; swap negatives are the
                same edited forward with audio tokens from 2 same-language other-speaker clips.
Env: STEP, SY_DIR, SY_EXPS (default 23-12-23T18-33-57), SYNCH_EMB, DUMP, DIRS (for exp; a
     '{exp}' placeholder is replaced), SAMPLE, RESULTS, LIMIT, SHARD, INT_LANGS, INT_VER, COND_RX.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as P  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
STEP = os.environ.get("STEP", "dump")
EXPS = [e for e in os.environ.get("SY_EXPS", "23-12-23T18-33-57").split(",") if e]
EMB = Path(os.environ.get("SYNCH_EMB", "synch"))
DUMP = Path(os.environ.get("DUMP", "dump"))
RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
LIMIT = int(os.environ.get("LIMIT", "0"))
si, sk = (int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
VERS = ["r076", "r100", "r132"]
INT_VER = os.environ.get("INT_VER", "r100")          # version scored in the intervention pass (dose: v_crf40 ...)
VSUF = "" if INT_VER == "r100" else f"@{INT_VER}"
COND_RX = os.environ.get("COND_RX", "")              # keep only conditions whose name matches


def sample():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    return s.groupby("group").head(LIMIT) if LIMIT else s


@torch.no_grad()
def forward(tr, V, A, edit=None, record=False):
    """edit = (layer, tower, fn) applied to the residual stream x [1, T, C] at that layer.
    Returns (logits, {(tower, layer): [n_tok, C] pooled-able token states} if record)."""
    v, a = tr.vis_in_lnorm(V[None]), tr.aud_in_lnorm(A[None])
    x = torch.cat((tr.OFF_tok, v, tr.MOD_tok, a), 1)
    x = tr.pos_emb_cfg(x) if hasattr(tr, "pos_emb_cfg") else x
    nv = V.shape[0]; sl = {"v": slice(1, 1 + nv), "a": slice(2 + nv, x.shape[1])}
    rec = {}

    def tap(x, li):
        if edit is not None and edit[0] == li:
            x = x.clone(); s_ = sl[edit[1]]
            x[:, s_] = edit[2](x[:, s_].transpose(1, 2)).transpose(1, 2)   # fn expects [B, C, N]
        if record:
            for t, s_ in sl.items():
                rec[(t, li)] = x[0, s_].float().cpu().numpy()
        return x
    x = tap(x, 0)
    for li, blk in enumerate(tr.blocks, 1):
        x = _block(blk, x)
        x = tap(x, li)
    return tr.off_head(tr.ln_f(x[:, 0]))[0].float().cpu(), rec


def _block(blk, x):
    h = blk.ln1(x); sa = blk.attn; Bn, T, C = h.shape; nh = sa.n_head
    k = sa.key(h).view(Bn, T, nh, C // nh).transpose(1, 2)
    q = sa.query(h).view(Bn, T, nh, C // nh).transpose(1, 2)
    val = sa.value(h).view(Bn, T, nh, C // nh).transpose(1, 2)
    att = torch.softmax((q @ k.transpose(-2, -1)) / np.sqrt(k.size(-1)), -1)
    x = x + sa.proj((att @ val).transpose(1, 2).reshape(Bn, T, C))
    return x + blk.mlp(blk.ln2(x))


SCORE = os.environ.get("SCORE", "mzp")          # mzp | pmax
TAG = "synch" if SCORE == "mzp" else f"synch{SCORE}"


def mzp(lg, grid):
    """mzp: margin of the +0.2 s class. pmax: logit of max(p(0 s), p(+0.2 s)), the acceptance
    score the D2 thread validated (swap AUC 0.94 to 0.99 vs 0.60 to 0.79 for p(+0.2 s) alone)."""
    l = lg.numpy(); i = int(np.argmin(np.abs(grid - 0.2)))
    if SCORE == "pmax":
        p = np.exp(l - l.max()); p /= p.sum(); i0 = int(np.argmin(np.abs(grid)))
        q = float(np.clip(max(p[i0], p[i]), 1e-9, 1 - 1e-9)); return float(np.log(q / (1 - q)))
    o = np.delete(l, i); return float(l[i] - (np.log(np.exp(o - o.max()).sum()) + o.max()))


def load_tokens(exp, uid, ver):
    f = EMB / exp / f"{uid}__{ver}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return (torch.from_numpy(z["V"].astype(np.float32)).to(DEV), torch.from_numpy(z["A"].astype(np.float32)).to(DEV))


def main():
    import judges_extra as J
    s = sample()
    for exp in EXPS:
        jd = J.SynchformerJudge(f"synch_{exp}", Path(os.environ["SY_DIR"]), exp, DEV)
        tr = jd.m.transformer.float().eval(); grid = jd.grid
        od = DUMP / f"{TAG}_{exp}"; od.mkdir(parents=True, exist_ok=True)
        if STEP == "dump":
            n = 0
            for r in s.iloc[si::sk].itertuples():
                f = od / f"{r.uid}.npz"
                if f.exists():
                    continue
                out = {}
                for ver in VERS:
                    tk = load_tokens(exp, r.uid, ver)
                    if tk is None:
                        continue
                    lg, rec = forward(tr, *tk, record=True)
                    out[f"score|{ver}"] = np.float32(mzp(lg, grid))
                    for (t, li), X in rec.items():
                        out[f"{t}|L{li}|{ver}|mean"], out[f"{t}|L{li}|{ver}|std"] = X.mean(0), X.std(0)
                if "score|r100" in out:
                    np.savez_compressed(f, **out); n += 1
            print(f"synch {exp}: dumped {n}", flush=True)
            continue
        # ---- intervene
        D = dict(np.load(os.environ["DIRS"].replace("{exp}", exp)))
        langs = os.environ.get("INT_LANGS", "en,ja,ko").split(",")
        s2 = s[s.lang.isin(langs)].reset_index(drop=True)
        TK = {u: load_tokens(exp, u, INT_VER) for u in s2.uid}
        s2 = s2[[TK[u] is not None for u in s2.uid]].reset_index(drop=True)
        rng = np.random.default_rng(0); partners = {}
        for _, r in s2.iterrows():
            cand = s2[(s2.lang == r.lang) & (s2.speaker != r.speaker)].uid.values
            partners[r.uid] = list(rng.choice(cand, size=min(2, len(cand)), replace=False))
        conds = []
        for tl in sorted({k.rsplit("|", 2)[0] for k in D if k.count("|") >= 3}):
            tower, layer = tl.split("|"); li = int(layer[1:]); mu = D[f"{tl}|mu|vec"]
            for k in D:
                if k.startswith(tl + "|") and k.endswith("|U"):
                    conds.append((f"erase|{tl}|{k.split('|')[-2]}", "erase", (li, tower, P.erase_fn(D[k], mu))))
            if li <= 1:                                   # where the group direction lives: clip-static vs dynamic part
                for nm in ("rate", "lang"):
                    if f"{tl}|{nm}|U" in D:
                        for part in ("static", "dynamic"):
                            conds.append((f"erase{part}|{tl}|{nm}", "erase", (li, tower, P.erase_split_fn(D[f"{tl}|{nm}|U"], mu, part))))
            for nm in ("rate", "lang"):
                if f"{tl}|{nm}|beta" in D:
                    b = float(D[f"{tl}|{nm}|beta"]); d = D[f"{tl}|{nm}|U"][:, 0]
                    conds.append((f"steer|{tl}|{nm}", "steer", (li, tower, P.steer_fn(d, b))))
                    for sd in (0, 1):
                        rd = np.random.default_rng(1000 + sd).standard_normal(len(d)); rd /= np.linalg.norm(rd)
                        conds.append((f"steer|{tl}|rand{sd}_for_{nm}", "steer", (li, tower, P.steer_fn(rd.astype(np.float32), b))))

        if COND_RX:
            conds = [c for c in conds if re.search(COND_RX, c[0])]
        print(f"version {INT_VER}: {len(s2)} clips with tokens, {len(conds)} conditions", flush=True)

        def sc(V, A, edit):
            return mzp(forward(tr, V, A, edit)[0], grid)

        def swapA(i_tok, j_tok):
            A = j_tok[1]; n = i_tok[1].shape[0]
            return A[:n] if A.shape[0] >= n else torch.cat([A, A[-1:].expand(n - A.shape[0], -1)])
        rows = []
        for r in s2.iloc[si::sk].itertuples():
            V, A = TK[r.uid]
            negA = [swapA(TK[r.uid], TK[j]) for j in partners[r.uid]]
            rows.append(dict(uid=r.uid, cond="raw", pos=sc(V, A, None), **{f"neg{k}": sc(V, a, None) for k, a in enumerate(negA)}))
            for name, mode, edit in conds:
                if mode == "steer" and r.lang != "ja":
                    continue
                rows.append(dict(uid=r.uid, cond=name, pos=sc(V, A, edit), **{f"neg{k}": sc(V, a, edit) for k, a in enumerate(negA)}))
        pd.DataFrame(rows).to_csv(RES / f"probe_int_{TAG}_{exp}{VSUF}_{si}of{sk}.csv", index=False)
        print(f"synch {exp}: {len(rows)} rows, {len(conds)} conditions", flush=True)


if __name__ == "__main__":
    main()
