"""Front-end stitching between AV-HuBERT base English and base Japanese (PREREG_SWEEP.md, addendum S5).

Grafting raw weights was skipped: the two checkpoints do not share an initialisation (median
layer weight cosine 0.001, sw-int-graft). Layer-wise lag scores (sw-int-avhprobe) show the
English model's ja gap is already 1.51 SD at the encoder input (final 1.92), the Japanese
model's 0.73 (final -1.04). So: is the English model's penalty made by its front-ends (the
visual ResNet and audio projection that feed the transformer) or by its transformer?
Intervention (model stitching, Lenc and Vedaldi 2015, Bansal et al. 2021; a known technique):
run the donor model's front-end, map its output into the recipient's front-end space with a
ridge-regression linear stitch fit ONLY on English clips of speaker half A, and let the
recipient's transformer and judge rule do the rest. Conditions per recipient (en, ja):
  self_v, self_a, self_va   stitch from the recipient itself (fit the same way): must
                            reproduce raw (control for the stitching step)
  donor_v, donor_a, donor_va  stitch from the other model's front-end(s)
  rand_va                   stitch from a random-init front-end of the same architecture
                            (floor: what a stitch from features with no learned content gives)
Reading: if recipient en with donor_va (Japanese front-ends) loses most of its ja gap while
self_va keeps it, the English penalty lives in the front-ends; if it keeps the gap, it lives in
the transformer. Stitch fit quality (held-out English R^2) is written for every stitch.
Rows are written only for clips outside the stitch fit set. Output:
RESULTS/probe_int_avh_stitch_<recipient>_0of1.csv (40b summary format), RESULTS/avh_stitch_fit.csv.
Env: JW, SAMPLE, VERSIONS_DIR, ROI_CACHE (shared with 41), RESULTS, LIMIT, INT_LANGS, LAM,
     KSWEEP (e.g. 4,8,16,32,64: S5c rank sweep), SKIP_BASE=1 (sweep conditions plus raw only).
"""
import copy
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import judges_extra as J  # noqa: E402
import probe_lib as P  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
_g = importlib.util.spec_from_file_location("graft", HERE / "41_avh_graft.py"); G = importlib.util.module_from_spec(_g); _g.loader.exec_module(G)
RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
LAM = float(os.environ.get("LAM", "0.01"))
FE = {"v": "feature_extractor_video", "a": "feature_extractor_audio"}


class FrontTap:
    """Capture or replace the output of model.<feature_extractor_*>."""

    def __init__(self, model):
        self.model, self.cap, self.rep, self.h = model, {}, {}, []

    def __enter__(self):
        for k, name in FE.items():
            mod = getattr(self.model, name)
            self.h.append(mod.register_forward_hook(self._f(k)))
        return self

    def _f(self, k):
        def f(m, i, o):
            if not torch.is_tensor(o):
                raise RuntimeError(f"{FE[k]} returned {type(o)}")
            self.cap[k] = o.detach()
            if k in self.rep:
                return self.rep[k](o)
            return None
        return f

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def feat_axis(o, T):
    """Channel axis of a front-end output [B, C, T] or [B, T, C]."""
    return 1 if o.shape[-1] == T and o.shape[1] != T else -1


@torch.no_grad()
def run(model, R, roi, rep=None):
    """Unit last-layer embeddings (ve, ae) and the raw front-end outputs."""
    x = (torch.from_numpy(R[roi]).float() / 255. - J.MEAN_GRAY) / J.STD_GRAY
    a = torch.from_numpy(R["afeat"]); T = x.shape[0]
    a = a[:T] if len(a) >= T else torch.cat([a, torch.zeros(T - len(a), a.shape[1])])
    out, cap = [], {}
    for kw, k in ((dict(pixel_values=x[None, :, None].to(DEV)), "v"), (dict(input_values=a[None].to(DEV)), "a")):
        with FrontTap(model) as t:
            t.rep = {k: rep[k]} if rep and k in rep else {}     # replace only the stream of this pass
            h = model(**kw).last_hidden_state[0].float()
        out.append(F.normalize(h, dim=-1)); cap[k] = t.cap.get(k)
    return out[0], out[1], cap, T


def to_rows(o, T):
    ax = feat_axis(o, T)
    z = o[0] if ax == -1 else o[0].transpose(0, 1)
    return z.float().cpu().numpy(), ax


def fit_stitch(X, Y, lam):
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    G_ = Xc.T @ Xc                                   # ridge scaled to the mean eigenvalue: lam is relative
    W = np.linalg.solve(G_ + lam * np.trace(G_) / X.shape[1] * np.eye(X.shape[1]), Xc.T @ Yc)
    return W.astype(np.float32), mx.astype(np.float32), my.astype(np.float32)


def apply_fn(W, mx, my, src_rows, ax):
    """Replace the recipient front-end output with the stitched donor rows (same frames)."""
    Z = torch.from_numpy((src_rows - mx) @ W + my)

    def f(o):
        z = Z.to(o.device, o.dtype)
        n = min(z.shape[0], o.shape[1] if ax == -1 else o.shape[2])
        o2 = o.clone()
        if ax == -1:
            o2[0, :n] = z[:n]
        else:
            o2[0, :, :n] = z[:n].T
        return o2
    return f


def main():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    s["half"] = [int(hashlib.md5(x.encode()).hexdigest(), 16) % 2 for x in s.speaker]
    s = s[s.lang.isin(os.environ.get("INT_LANGS", "en,ja,ko").split(","))]
    LIMIT = int(os.environ.get("LIMIT", "0"))
    if LIMIT:
        s = s.groupby("group").head(LIMIT)
    s = s.reset_index(drop=True)
    R = {u: G.rois(u) for u in s.uid}
    s = s[[R[u] is not None for u in s.uid]].reset_index(drop=True)
    fit = set(s[(s.lang == "en") & (s.half == 0)].uid)
    if LIMIT:                                       # smoke: fit on the English clips, still score all
        fit = set(s[s.lang == "en"].uid[: max(2, len(s[s.lang == "en"]) // 2)])
    M = {k: J.load_avhubert(G.HF / v[0]).to(DEV).eval() for k, v in G.SPEC.items()}
    torch.manual_seed(0)
    rnd = J.load_avhubert(G.HF / G.SPEC["en"][0])
    for n, p in rnd.named_parameters():
        if n.startswith(tuple(FE.values())) and p.dim() > 1:
            torch.nn.init.normal_(p, std=0.02)
    M["rand"] = rnd.to(DEV).eval(); roi_of = {"en": "meta", "ja": "reazon", "rand": "meta"}
    # front-end rows of every model on every clip (frames x C), plus raw embeddings
    FR, EMB = {m: {} for m in M}, {m: {} for m in M}
    for m, model in M.items():
        for u in s.uid:
            ve, ae, cap, T = run(model, R[u], roi_of[m])
            FR[m][u] = {k: to_rows(cap[k], T) for k in FE}
            EMB[m][u] = (ve, ae)
        print("front-ends", m, "done", flush=True)
    rng = np.random.default_rng(0); partners = {}
    for _, r in s.iterrows():
        cand = s[(s.lang == r.lang) & (s.speaker != r.speaker)].uid.values
        partners[r.uid] = list(rng.choice(cand, size=min(2, len(cand)), replace=False))
    evalu = [u for u in s.uid if u not in fit]
    need = set(evalu) | {j for u in evalu for j in partners[u]}
    fits = []
    for rec in ("en", "ja"):
        donor = "ja" if rec == "en" else "en"
        conds = {"raw": {}}
        for src in (rec, donor, "rand"):
            tag = "self" if src == rec else ("donor" if src == donor else "rand")
            for ks in (("v",), ("a",), ("v", "a")):
                if tag == "rand" and ks != ("v", "a"):
                    continue
                conds[f"stitch|{tag}_{''.join(ks)}"] = {k: src for k in ks}
        W = {}
        for src in (rec, donor, "rand"):
            for k in FE:
                tr = sorted(fit); X = np.concatenate([FR[src][u][k][0] for u in tr]); Y = []
                for u in tr:
                    n = min(len(FR[src][u][k][0]), len(FR[rec][u][k][0])); Y.append(FR[rec][u][k][0][:n])
                X = np.concatenate([FR[src][u][k][0][:len(y)] for u, y in zip(tr, Y)]); Y = np.concatenate(Y)
                W[(src, k)] = fit_stitch(X, Y, LAM)
                ho = [u for u in evalu if s.set_index("uid").lang[u] == "en"]
                if ho:
                    Xh = np.concatenate([FR[src][u][k][0][:min(len(FR[src][u][k][0]), len(FR[rec][u][k][0]))] for u in ho])
                    Yh = np.concatenate([FR[rec][u][k][0][:min(len(FR[src][u][k][0]), len(FR[rec][u][k][0]))] for u in ho])
                    Wk, mx, my = W[(src, k)]; Pr = (Xh - mx) @ Wk + my
                    r2 = 1 - ((Yh - Pr) ** 2).sum() / ((Yh - Yh.mean(0)) ** 2).sum()
                    fits.append(dict(recipient=rec, source=src, stream=k, heldout_en_r2=float(r2), n_fit_frames=len(X)))
                    print(fits[-1], flush=True)
        # S5b matched-fidelity control: a self stitch through a rank-k PCA bottleneck, k chosen so that
        # its held-out English R^2 matches the donor video stitch's. If donor_v's gap change is only
        # information loss, self_v_lowfid should show the same change.
        ho = [u for u in evalu if s.set_index("uid").lang[u] == "en"]
        tr = sorted(fit)
        Xs = np.concatenate([FR[rec][u]["v"][0] for u in tr]); Xh = np.concatenate([FR[rec][u]["v"][0] for u in ho])
        Yd = [d_ for d_ in fits if d_["recipient"] == rec and d_["source"] == donor and d_["stream"] == "v"]
        target = Yd[0]["heldout_en_r2"] if Yd else 0.35
        _, _, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
        best = None
        for k in (2, 4, 8, 16, 32, 64, 128, 256):
            Vk = Vt[:k].T.astype(np.float32); Wk = fit_stitch(Xs @ Vk, Xs, LAM)
            Pr = (Xh @ Vk - Wk[1]) @ Wk[0] + Wk[2]
            r2 = 1 - ((Xh - Pr) ** 2).sum() / ((Xh - Xh.mean(0)) ** 2).sum()
            if best is None or abs(r2 - target) < abs(best[0] - target):
                best = (r2, k, Vk, Wk)
        fits.append(dict(recipient=rec, source=f"{rec}_lowfid_k{best[1]}", stream="v", heldout_en_r2=float(best[0]), n_fit_frames=len(Xs)))
        print(fits[-1], flush=True)
        PROJ = {"lowfid": best[2]}; W[("lowfid", "v")] = best[3]
        conds["stitch|self_v_lowfid"] = {"v": "lowfid"}
        # S5c rank sweep (exploratory): self stitch through the top-k English PCs, through a random rank-k
        # subspace (is it the PC subspace or any compression?), and with the top-k PCs removed
        # (does the gap live in the high-variance or the low-variance directions?).
        if os.environ.get("KSWEEP"):
            if os.environ.get("SKIP_BASE") == "1":
                conds = {"raw": {}}
            Cx = Xs.shape[1]
            for k in (int(x) for x in os.environ["KSWEEP"].split(",")):
                Vk = Vt[:k].T.astype(np.float32)
                Rk = np.linalg.qr(np.random.default_rng(k).standard_normal((Cx, k)))[0].astype(np.float32)
                Dk = (np.eye(Cx, dtype=np.float32) - Vk @ Vk.T)
                for nm, Pm in ((f"pc{k}", Vk), (f"rnd{k}", Rk), (f"droptop{k}", Dk)):
                    Wk = fit_stitch(Xs @ Pm, Xs, LAM); Pr = (Xh @ Pm - Wk[1]) @ Wk[0] + Wk[2]
                    r2 = 1 - ((Xh - Pr) ** 2).sum() / ((Xh - Xh.mean(0)) ** 2).sum()
                    fits.append(dict(recipient=rec, source=f"{rec}_{nm}", stream="v", heldout_en_r2=float(r2), n_fit_frames=len(Xs)))
                    print(fits[-1], flush=True)
                    PROJ[nm] = Pm; W[(nm, "v")] = Wk; conds[f"stitch|self_v_{nm}"] = {"v": nm}
        rows = []
        for cname, spec in conds.items():
            E = {}
            for u in need:
                if not spec:
                    E[u] = EMB[rec][u]; continue
                rep = {k: apply_fn(*W[(src, k)], (FR[rec][u][k][0] @ PROJ[src]) if src in PROJ else FR[src][u][k][0],
                                   FR[rec][u][k][1]) for k, src in spec.items()}
                ve, ae, _, _ = run(M[rec], R[u], roi_of[rec], rep)
                E[u] = (ve, ae)
            for u in evalu:
                v, a = E[u]
                rows.append(dict(uid=u, cond=cname, pos=J.lag_sweep(v, a)[0],
                                 **{f"neg{i}": J.lag_sweep(v, E[j][1])[0] for i, j in enumerate(partners[u])}))
            print(rec, cname, "done", flush=True)
        pd.DataFrame(rows).to_csv(RES / f"probe_int_avh_stitch_{rec}_0of1.csv", index=False)
    pd.DataFrame(fits).to_csv(RES / "avh_stitch_fit.csv", index=False)


if __name__ == "__main__":
    main()
