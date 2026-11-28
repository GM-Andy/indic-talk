"""PREREG_SELECTIVE Part B evaluation: score SyncNet checkpoints on clean and degraded dev clips.

For each run (stock SyncNet v2 or a fine-tuned final.pt from speedup/train_fix_fast.py / eda_train.py) and each
condition, per-window embeddings are computed for every clip's video and audio file; the score is LSE-C at the
searched lag (|t| <= 3, research/fix/xwc_judge.py), for the true pair and for 20 same-language donors (other
speakers) with the same condition. The two-way threshold is set per run at 1% FAR on CLEAN English calibration
negatives (calib == 1) and applied unchanged to every condition, as a filter would be.

Index CSV columns: uid, lang, speaker, calib, cond, video, audio (absolute paths without extension; reads
<path>.mp4 / <path>.wav). Condition "clean" must be present.
Outputs (small): pos_scores.csv (run, cond, uid, lang, speaker, calib, s, tstar), neg_counts.csv (run, cond, uid,
lang, speaker, calib, n_neg, n_acc, s_neg_max), auc.csv (run, cond, lang, auc), thresholds.json.
Usage: python eda_eval.py --index idx.csv --runs stock,/path/final.pt,... --names stock,eda-en-a0-s0,...
       --syncnet_dir SN --out OUT [--donors 20]
"""
import argparse, json, math, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).parent))
from xwc_judge import dist_matrix, corr_feats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--names", required=True)
ap.add_argument("--syncnet_dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--donors", type=int, default=20); ap.add_argument("--max_frames", type=int, default=250)
A = ap.parse_args()
sys.path.insert(0, A.syncnet_dir)
from SyncNetModel import S as SyncS  # noqa: E402
import python_speech_features as psf  # noqa: E402
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FPS, SR = 25, 16000
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
I = pd.read_csv(A.index, dtype={"uid": str, "speaker": str})
assert "clean" in set(I.cond), "index needs the clean condition"


def load_net(run):
    net = SyncS(num_layers_in_fc_layers=1024)
    if run == "stock":
        sd = torch.load(f"{A.syncnet_dir}/data/syncnet_v2.model", map_location="cpu")
        sd = sd if isinstance(sd, dict) else sd.state_dict()
    else:
        sd = torch.load(run, map_location="cpu")["model"]
    net.load_state_dict(sd)
    return net.to(DEV).eval()


def frames(p, maxf):
    cap, fr = cv2.VideoCapture(f"{p}.mp4"), []
    while len(fr) < maxf:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return np.stack(fr) if fr else None


def audio(p):
    _, au = wavfile.read(f"{p}.wav")
    return (au[:, 0] if au.ndim > 1 else au).astype(np.int16)


@torch.no_grad()
def emb_v(net, fr):
    last = len(fr) - 5
    im = torch.from_numpy(fr[None].transpose(0, 4, 1, 2, 3).astype(np.float32))
    out = []
    for i in range(0, last, 64):
        w = torch.cat([im[:, :, k:k + 5] for k in range(i, min(last, i + 64))], 0)
        out.append(net.forward_lip(w.to(DEV)).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def emb_a(net, au):
    mf = np.stack([np.array(i) for i in zip(*psf.mfcc(au, SR))])
    c = torch.from_numpy(mf[None, None].astype(np.float32))
    nl = (c.shape[-1] - 20) // 4 + 1
    w = torch.cat([c[:, :, :, k * 4:k * 4 + 20] for k in range(nl)], 0)
    return torch.cat([net.forward_aud(w[i:i + 512].to(DEV)) for i in range(0, len(w), 512)]).float().cpu().numpy()


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


rng0 = np.random.default_rng(0)
clean = I[I.cond == "clean"].reset_index(drop=True)
donors = {}
for r in clean.itertuples():
    pool = clean[(clean.lang == r.lang) & (clean.speaker != r.speaker)].uid.values
    donors[r.uid] = list(rng0.choice(pool, min(A.donors, len(pool)), replace=False)) if len(pool) else []
P, N, AU, TH = [], [], [], {}
for run, name in zip(A.runs.split(","), A.names.split(",")):
    net = load_net(run)
    conds = ["clean"] + sorted(c for c in I.cond.unique() if c != "clean")
    thr = None
    for cond in conds:
        C = I[I.cond == cond].set_index("uid")
        ev, ea = {}, {}
        for u, r in C.iterrows():
            try:
                fr = frames(r.video, A.max_frames)
                au = audio(r.audio)
                n = min(len(fr), len(au) // 640) if fr is not None else 0
                if n < 40:
                    continue
                ev[u] = emb_v(net, fr[:n]); ea[u] = emb_a(net, au[:n * 640])
            except Exception as e:  # noqa: BLE001
                print("fail", name, cond, u, type(e).__name__, str(e)[:100], flush=True)
        rows_p, rows_n = [], []
        for u in ev:
            r = C.loc[u]
            D = dist_matrix(ev[u], ea[u])
            if D is None:
                continue
            f = corr_feats(D)
            rows_p.append(dict(run=name, cond=cond, uid=u, lang=r.lang, speaker=r.speaker, calib=r.calib,
                               s=f["s"], tstar=f["tstar"]))
            sn = []
            for d in donors.get(u, []):
                if d not in ea:
                    continue
                aa = ea[d]
                if len(aa) < len(ev[u]):
                    aa = np.concatenate([aa] * math.ceil(len(ev[u]) / len(aa)))
                Dn = dist_matrix(ev[u], aa)
                if Dn is not None:
                    sn.append(corr_feats(Dn)["s"])
            rows_n.append(dict(run=name, cond=cond, uid=u, lang=r.lang, speaker=r.speaker, calib=r.calib, s_neg=sn))
        if cond == "clean":
            negs = np.concatenate([x["s_neg"] for x in rows_n if x["lang"] == "en" and x["calib"] == 1] or [[np.nan]])
            thr = float(np.quantile(negs, 0.99))
            TH[name] = dict(thr=thr, n_neg_cal=int(len(negs)))
        negl = {}
        for x in rows_n:
            negl.setdefault(x["lang"], []).extend(x["s_neg"])
            sn = np.asarray(x.pop("s_neg"))
            x.update(n_neg=len(sn), n_acc=int((sn >= thr).sum()), s_neg_max=float(sn.max()) if len(sn) else np.nan)
        dp, dn = pd.DataFrame(rows_p), pd.DataFrame(rows_n)
        for lang in sorted(set(dp.lang)) if len(dp) else []:
            AU.append(dict(run=name, cond=cond, lang=lang, n_pos=int((dp.lang == lang).sum()),
                           auc=auc(dp.s[dp.lang == lang], negl.get(lang, []))))
        P.append(dp); N.append(dn)
        print(f"{name} {cond}: clips {len(dp)} thr {thr:.3f} "
              f"FRR {(dp.s < thr).mean():.3f} FAR {dn.n_acc.sum() / max(1, dn.n_neg.sum()):.4f}", flush=True)
    del net
    pd.concat(P).to_csv(OUT / "pos_scores.csv", index=False)
    pd.concat(N).to_csv(OUT / "neg_counts.csv", index=False)
    json.dump(TH, open(OUT / "thresholds.json", "w"), indent=1)
    pd.DataFrame(AU).to_csv(OUT / "auc.csv", index=False)
print("done", flush=True)
