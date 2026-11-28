"""Synchformer internals (prereg research/internals/PREREG_INTERNALS.md, tasks I6 to I8).

Pass 1 (GPU): for each clip x version, the frozen feature extractors (MotionFormer, AST) and the
projections give visual tokens V [S*tv, 768] and audio tokens A [S*ta, 768]. They are saved
(float16, EMB_OUT/<exp>/<uid>__<ver>.npz) with the 21 offset logits of the stock forward.
Pass 2 (same job, any device): our re-implementation of GlobalTransformer.forward (checked
against the stock logits on every clip, max abs diff written out) reads:
  - logit lens: the OFF token after the input and after each of the 3 blocks, through ln_f and
    off_head, so we see at which depth the offset posterior forms, per language;
  - attention mass of the OFF token on visual, audio and special tokens, per layer and head;
  - token geometry before the input LayerNorms: per-token norm, temporal residual energy
    (the Synchformer analogue of SyncNet's sv, sa), anisotropy;
  - interventions on V or A before the input LayerNorm (the only place a scale can enter):
      v_gain050, v_gain200, a_gain050, a_gain200  temporal residual scaled around the clip mean
      v_gain000                                   visual dynamics removed (positive control: the
                                                  posterior should flatten)
      v_static_en, a_static_en                    clip temporal mean replaced by the English mean
      v_shuffle                                   visual segments permuted (sync destroyed)
Metrics per row: logits, p(0 s), p(+0.2 s) (the measured zero point), margin of the 0 s and the
+0.2 s class (logit minus logsumexp of the others), entropy, posterior mass within +-0.2 s of +0.1 s.
Output: RESULTS/synch_internals_<exp>.csv (one row per uid x version x condition) and
RESULTS/synch_lens_<exp>.csv, RESULTS/synch_attn_<exp>.csv.
Env: SAMPLE, VERSIONS_DIR, VERSIONS (default r100,r076,r132), SY_DIR, SY_EXPS (comma list of
checkpoint ids, default 23-12-23T18-33-57,24-01-04T16-39-21), EMB_OUT, LIMIT, RESULTS.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import judges_extra as J  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SY = Path(os.environ["SY_DIR"])
VDIR = Path(os.environ["VERSIONS_DIR"])
VERS = [v for v in os.environ.get("VERSIONS", "r100,r076,r132").split(",") if v]
EXPS = [e for e in os.environ.get("SY_EXPS", "23-12-23T18-33-57,24-01-04T16-39-21").split(",") if e]
EMB = Path(os.environ["EMB_OUT"])
RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
LIMIT = int(os.environ.get("LIMIT", "0"))
FPS = 25


def read_frames(path):
    import cv2
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    return out


@torch.no_grad()
def tokens(jd, frames, wav):
    v = jd.prep_video(frames)
    a = torch.from_numpy(wav.astype(np.float32) / 32768.0)
    item = dict(video=v, audio=a, meta={"video": {"fps": [FPS]}, "audio": {"framerate": [16000.0]}},
                path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
    b = torch.utils.data.default_collate([jd.tf(item)])
    m = jd.m
    vid, au = b["video"].to(DEV), b["audio"].to(DEV)
    if DEV == "cpu":  # the test transform makes video half; CPU convs need float
        vid, au = vid.float(), au.float()
    with torch.autocast("cuda", enabled=DEV == "cuda" and bool(jd.cfg.training.use_half_precision)):
        _, logits = m(vid, au)
        vis = m.vproj(m.extract_vfeats(vid, False))
        aud = m.aproj(m.extract_afeats(au, False))
    Bv, S, tv, D = vis.shape; _, _, ta, _ = aud.shape
    return (vis.float().reshape(S * tv, D).cpu(), aud.float().reshape(S * ta, D).cpu(),
            logits[0].float().cpu(), (S, tv, ta))


@torch.no_grad()
def tf_forward(tr, V, A, want_attn=False):
    """GlobalTransformer.forward in float32 with logit lens and OFF-token attention."""
    v, a = tr.vis_in_lnorm(V[None]), tr.aud_in_lnorm(A[None])
    x = torch.cat((tr.OFF_tok, v, tr.MOD_tok, a), 1)
    x = tr.pos_emb_cfg(x) if hasattr(tr, "pos_emb_cfg") else x
    head = lambda h: tr.off_head(tr.ln_f(h[:, 0]))[0]
    lens, attn = [head(x)], []
    nv = V.shape[0]
    for blk in tr.blocks:
        h = blk.ln1(x); sa = blk.attn; Bn, T, C = h.shape; nh = sa.n_head
        k = sa.key(h).view(Bn, T, nh, C // nh).transpose(1, 2)
        q = sa.query(h).view(Bn, T, nh, C // nh).transpose(1, 2)
        val = sa.value(h).view(Bn, T, nh, C // nh).transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-2, -1)) / np.sqrt(k.size(-1)), -1)
        y = (att @ val).transpose(1, 2).reshape(Bn, T, C)
        x = x + sa.proj(y)
        x = x + blk.mlp(blk.ln2(x))
        lens.append(head(x))
        if want_attn:
            o = att[0, :, 0]  # OFF token's attention, [heads, T]
            attn.append(dict(off=o[:, 0], vis=o[:, 1:1 + nv].sum(-1), mod=o[:, 1 + nv], aud=o[:, 2 + nv:].sum(-1)))
    return lens, attn


def metrics(lg, grid):
    p = torch.softmax(lg, -1).numpy(); l = lg.numpy()
    i0, izp = int(np.argmin(np.abs(grid))), int(np.argmin(np.abs(grid - 0.2)))
    lse_others = lambda i: float(np.log(np.exp(np.delete(l, i) - l.max()).sum()) + l.max())
    near = (grid >= -0.1) & (grid <= 0.3)
    return dict(p0=float(p[i0]), pzp=float(p[izp]), m0=float(l[i0] - lse_others(i0)), mzp=float(l[izp] - lse_others(izp)),
                ent=float(-(p * np.log(p + 1e-12)).sum()), near=float(p[near].sum()), pred_s=float(grid[int(l.argmax())]))


def geom(X):
    mu = X.mean(0); d = X - mu
    return dict(norm=float(X.norm(dim=1).mean()), dyn=float(d.pow(2).sum(1).mean().sqrt()),
                stat=float(mu.norm()), aniso=float(torch.nn.functional.normalize(X, dim=1).mean(0).norm()))


def main():
    s = pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str})
    if LIMIT:
        s = s.groupby("group").head(LIMIT)
    for exp in EXPS:
        jd = J.SynchformerJudge(f"synch_{exp}", SY, exp, DEV)
        tr = jd.m.transformer.float().eval()
        grid = jd.grid
        out_dir = EMB / exp; out_dir.mkdir(parents=True, exist_ok=True)
        # pass 1: tokens
        nfail = 0
        for r in s.itertuples():
            for ver in VERS:
                f = out_dir / f"{r.uid}__{ver}.npz"
                vid, wavp = VDIR / r.uid / f"{ver}.mp4", VDIR / r.uid / f"{ver}.wav"
                if f.exists() or not (vid.exists() and wavp.exists()):
                    continue
                try:
                    _, x = wavfile.read(str(wavp))
                    V, A, lg, shp = tokens(jd, read_frames(vid), x)
                    np.savez_compressed(f, V=V.half().numpy(), A=A.half().numpy(), logits=lg.numpy(), shape=np.array(shp))
                except Exception as e:  # noqa: BLE001
                    nfail += 1; print("failed", exp, r.uid, ver, type(e).__name__, str(e)[:160], flush=True)
        print(f"{exp}: pass 1 done, failures {nfail}", flush=True)
        if os.environ.get("PASS1_ONLY") == "1":
            continue
        # pass 2: re-implemented transformer, interventions
        Z = {}
        for f in out_dir.glob("*.npz"):
            uid, ver = f.stem.split("__")
            if uid in set(s.uid):
                z = np.load(f); Z[(uid, ver)] = (torch.from_numpy(z["V"].astype(np.float32)).to(DEV),
                                                 torch.from_numpy(z["A"].astype(np.float32)).to(DEV),
                                                 torch.from_numpy(z["logits"]), tuple(z["shape"]))
        en = [k for k in Z if k[1] == "r100" and k[0] in set(s.loc[s.group == "en", "uid"])]
        muV = torch.stack([Z[k][0].mean(0) for k in en]).mean(0); muA = torch.stack([Z[k][1].mean(0) for k in en]).mean(0)
        g = torch.Generator().manual_seed(0)

        def conds(V, A, shp):
            S, tv, ta = shp
            mv, ma = V.mean(0, keepdim=True), A.mean(0, keepdim=True)
            perm = torch.randperm(S, generator=g)
            yield "stock_reimpl", V, A
            for gg in (0.0, 0.5, 2.0):
                yield f"v_gain{int(gg * 100):03d}", mv + gg * (V - mv), A
            for gg in (0.5, 2.0):
                yield f"a_gain{int(gg * 100):03d}", V, ma + gg * (A - ma)
            yield "v_static_en", V - mv + muV, A
            yield "a_static_en", V, A - ma + muA
            yield "v_shuffle", V.view(S, tv, -1)[perm].reshape(S * tv, -1), A

        rows, lens_rows, attn_rows = [], [], []
        for (uid, ver), (V, A, lg_stock, shp) in Z.items():
            gv, ga = geom(V.cpu()), geom(A.cpu())
            for name, Vc, Ac in conds(V, A, shp):
                lens, attn = tf_forward(tr, Vc, Ac, want_attn=name == "stock_reimpl")
                lg = lens[-1].float().cpu()
                row = dict(uid=uid, version=ver, exp=exp, cond=name, **metrics(lg, grid),
                           **{f"v_{k}": x for k, x in gv.items()}, **{f"a_{k}": x for k, x in ga.items()},
                           **{f"logit_{i}": float(x) for i, x in enumerate(lg.numpy())})
                if name == "stock_reimpl":
                    row["fidelity_maxabs"] = float((lg - lg_stock).abs().max())
                    for li, h in enumerate(lens):
                        lens_rows.append(dict(uid=uid, version=ver, exp=exp, layer=li, **metrics(h.float().cpu(), grid)))
                    for li, at in enumerate(attn):
                        for hd in range(len(at["vis"])):
                            attn_rows.append(dict(uid=uid, version=ver, exp=exp, layer=li + 1, head=hd,
                                                  **{k: float(t[hd]) for k, t in at.items()}))
                rows.append(row)
        pd.DataFrame(rows).to_csv(RES / f"synch_internals_{exp}.csv", index=False)
        pd.DataFrame(lens_rows).to_csv(RES / f"synch_lens_{exp}.csv", index=False)
        pd.DataFrame(attn_rows).to_csv(RES / f"synch_attn_{exp}.csv", index=False)
        fid = pd.DataFrame(rows).query("cond == 'stock_reimpl'").fidelity_maxabs
        print(f"{exp}: {len(Z)} clip-versions, fidelity max |dlogit| {fid.max():.2e} (median {fid.median():.2e})", flush=True)
        del jd, tr, Z
        if DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
