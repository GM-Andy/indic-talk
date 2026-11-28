"""Score clips with the predictive judge heads and with SyncNet embeddings, raw and calibrated.

python pj_score.py --syncnet_dir EMB --mms_dir MMS --manifest design_manifest_dev.csv \
    --versions r100,swap --shifts 0,-2,2,-5,5,-10,10 --runs RUN1,RUN2 --out scores.csv
Per clip and version (true audio of version 'r100'-like at each shift; 'swap' at shift 0) and judge:
  raw      in-sync statistic: best curve value within +-1 frame of the nominal offset
  contrast raw minus the curve median over +-15 frames (LSE-C style)
  z, p     raw against the clip's own null: the same statistic with the audio of K cohort clips
           (other speakers, same version), as z-score and rank p-value (conformal test)
  zc, pc   the same for contrast
  pred     the judge's estimate of the audio delay in frames (argmax over +-15 around nominal); a
           perfect judge returns audio_shift
Judges: syncnet_emb (SyncNet v2 embeddings, distance curve), pjA_<run>, pjG_<run>.
Speed mode: --versions r076,r100,r132 --shifts 0 (every version is a true clip; cohort same version).
"""
import argparse, glob, hashlib, os, sys, time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pj_lib import PJ, PCAW, prep_stream, clip_state, curves, curves_batch, syncnet_curve, syncnet_curves_batch, curves_batch_fast, syncnet_curves_fast, in_sync_stat, contrast, conformal  # noqa: E402

SPAN = 15
TOL = 1        # in-sync statistic: best value within +-TOL frames of the zero point (--search_tol)


def stats(curve, taus, centre, hb):
    return in_sync_stat(curve, taus, centre, TOL, hb), contrast(curve, taus, centre, 1, SPAN, hb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--syncnet_dir", required=True); ap.add_argument("--mms_dir", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--versions", default="r100,swap")
    ap.add_argument("--true_versions", default="", help="versions whose audio is the clip's own (default: all but swap)")
    ap.add_argument("--shifts", default="0,-2,2,-5,5,-10,10"); ap.add_argument("--runs", default="")
    ap.add_argument("--K", type=int, default=300); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lipfeat", default="", help="comma list of extract_log csvs (roi_motion, aper_speed)")
    ap.add_argument("--datasets", default="", help="comma list: keep only these manifest datasets")
    ap.add_argument("--search_tol", type=int, default=1, help="offset search: in-sync stat = best within +-N frames of the zero point (LSE-C uses 15)")
    ap.add_argument("--fast", type=int, default=0, help="1: cohort scored only at the zero point +-1 (z, p); zc, pc left empty")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global TOL
    TOL = a.search_tol
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vers = a.versions.split(","); shifts = [int(s) for s in a.shifts.split(",")]
    truev = a.true_versions.split(",") if a.true_versions else [v for v in vers if v != "swap"]
    man = pd.read_csv(a.manifest, dtype=str).drop_duplicates("uid")
    if "speaker_id" not in man:
        man["speaker_id"] = man.get("speaker", man.uid)
    if "lang" not in man:
        man["lang"] = man.get("group", "?")
    if "dataset" not in man:
        man["dataset"] = "talkvid"
    if a.datasets:
        man = man[man.dataset.isin(a.datasets.split(","))]
    runs = []
    for r in [x for x in a.runs.split(",") if x]:
        ck = torch.load(os.path.join(r, "model.pt"), map_location="cpu", weights_only=False)
        ar = ck["args"]; m = PJ(dv=1024, dy=ar["dy"], du=128, h=ar["h"]); m.load_state_dict(ck["state"])
        runs.append(dict(name=os.path.basename(r.rstrip("/")), model=m.to(dev).eval(), args=ar,
                         py=PCAW.load(ck["pca_y"]), pu=PCAW.load(ck["pca_u"])))
    # load everything
    data = {}
    for r in man.itertuples():
        for v in vers:
            f, g = (os.path.join(a.syncnet_dir, f"{r.uid}__{v}.npz"), os.path.join(a.mms_dir, f"{r.uid}__{v}.npz"))
            if os.path.exists(f) and os.path.exists(g):
                s = np.load(f); mm = np.load(g)["m"]
                data[(r.uid, v)] = dict(v=s["v"].astype(np.float32), a=s["a"].astype(np.float32), m=mm.astype(np.float32))
    print(f"loaded {len(data)} clip-versions of {len(man) * len(vers)}; runs {[r['name'] for r in runs]}", flush=True)
    meta = man.set_index("uid")
    for run in runs:                                           # per-run audio targets and lip latents
        cs = bool(run["args"].get("clip_scale", 1)); tgt = run["args"]["target"]
        for k, d in data.items():
            n = min(len(d["v"]), len(d["m"]) if tgt == "mms" else len(d["a"]))
            y = prep_stream(d["m"][:n], cs, l2=False) if tgt == "mms" else prep_stream(d["a"][:n], cs)
            xv = prep_stream(d["v"][:n], cs)
            d[run["name"]] = (torch.from_numpy(xv).float().to(dev), torch.from_numpy(run["pu"](xv)).float().to(dev),
                              torch.from_numpy(run["py"](y)).float().to(dev))
    lip = {}
    for f in [x for x in a.lipfeat.split(",") if x]:
        for p in glob.glob(f):
            for _, r in pd.read_csv(p).iterrows():
                if r.get("ok") in (True, "True"):
                    lip[str(r.get("src_uid", r["uid"]).split("__")[0])] = (r.get("roi_motion", np.nan), r.get("aper_speed", np.nan))
    rows = []; t0 = time.time()
    uids = [u for u in man.uid if any((u, v) in data for v in vers)]
    if a.limit:
        uids = uids[: a.limit]
    near = list(range(-SPAN - 6, SPAN + 7))                  # room for a zero point up to +-5 frames
    wide = list(range(-SPAN - 6 - max(abs(s) for s in shifts), SPAN + 7 + max(abs(s) for s in shifts)))
    ZP = {}                                                   # per-judge zero points, filled after the pre-pass

    def null_lags(j):
        # --fast: the cohort only needs the in-sync statistic (+-1 frame around the judge's zero point)
        return [ZP.get(j, 0) + d for d in range(-TOL, TOL + 1)] if a.fast else near

    def judge_curves(u, v, taus, coh, cv):
        d = data[(u, v)]; js = {}
        cur = syncnet_curve(d["v"], d["a"], taus)
        snb = syncnet_curves_fast if a.fast else syncnet_curves_batch
        nl = null_lags("syncnet_emb")
        nulls = list(snb(d["v"], [data[(w, cv)]["a"] for w in coh], nl, dev)) if coh else []
        js["syncnet_emb"] = (cur, nulls, False, nl)
        for run in runs:
            xv, uu, yy = d[run["name"]]
            st = clip_state(run["model"], xv, uu)
            A, G = curves(run["model"], st, yy, taus)
            cb = curves_batch_fast if a.fast else curves_batch
            jA, jG = f"pjA_{run['name']}", f"pjG_{run['name']}"
            Ys = [data[(w, cv)][run["name"]][2] for w in coh]
            if a.fast and coh:
                NA, _ = cb(run["model"], st, Ys, null_lags(jA))      # same fp32 kernels as the true-audio curve
                _, NG = cb(run["model"], st, Ys, null_lags(jG))
            elif coh:
                NA, NG = cb(run["model"], st, Ys, near)
            else:
                NA, NG = [], []
            js[jA] = (A, list(NA), True, null_lags(jA)); js[jG] = (G, list(NG), True, null_lags(jG))
        return js

    # zero point per judge (DESIGN rule): median best offset on English true clips at shift 0, never refit per language
    zp_taus = list(range(-SPAN, SPAN + 1)); best = {}
    en = [u for u in uids if meta.loc[u, "lang"] == "en" and (u, truev[0]) in data][:200]
    for u in en:
        for j, (cur, _, hb, _nl) in judge_curves(u, truev[0], zp_taus, [], truev[0]).items():
            best.setdefault(j, []).append(zp_taus[int(np.nanargmax(cur) if hb else np.nanargmin(cur))])
    Z = {j: int(np.clip(np.median(b), -5, 5)) for j, b in best.items()}
    ZP.update(Z)
    print("zero points (frames, from", len(en), "English clips):", Z, flush=True)
    for i, u in enumerate(uids):
        spk = meta.loc[u, "speaker_id"]
        for v in vers:
            if (u, v) not in data:
                continue
            pool = [w for w in uids if meta.loc[w, "speaker_id"] != spk and (w, v if v in truev else truev[0]) in data]
            rs = np.random.default_rng(int(hashlib.md5(f"{u}{v}".encode()).hexdigest()[:8], 16))
            coh = list(rs.choice(pool, min(a.K, len(pool)), replace=False)) if pool else []
            cv = v if v in truev else truev[0]
            sh = shifts if v in truev else [0]
            taus = wide if v in truev else near
            for j, (cur, nulls, hb, nl) in judge_curves(u, v, taus, coh, cv).items():
                z0 = Z.get(j, 0)
                nr = [(in_sync_stat(c, nl, z0, TOL, hb), np.nan) if a.fast else stats(c, nl, z0, hb) for c in nulls]
                n_raw = np.array([x[0] for x in nr]); n_con = np.array([x[1] for x in nr])
                if v in truev and len(n_raw) > 6:            # pseudo-swap: first cohort audio, tested against the rest
                    p, z = conformal(n_raw[0], n_raw[1:]); pc, zc = (np.nan, np.nan) if a.fast else conformal(n_con[0], n_con[1:])
                    rows.append(dict(uid=u, dataset=meta.loc[u, "dataset"], lang=meta.loc[u, "lang"], speaker_id=spk,
                                     version="cohort_swap" if v == truev[0] else f"cohort_swap_{v}", audio_shift=0, judge=j,
                                     raw=n_raw[0], contrast=n_con[0], z=z, p=p, zc=zc, pc=pc, pred=np.nan, zero_point=z0,
                                     K=len(n_raw) - 1, roi_motion=lip.get(u, (np.nan, np.nan))[0],
                                     aper_speed=lip.get(u, (np.nan, np.nan))[1]))
                for k in sh:
                    centre = z0 - k                           # audio delayed by k frames: lips[t] pairs audio[t-k]
                    raw, con = stats(cur, taus, centre, hb)
                    p, z = conformal(raw, n_raw); pc, zc = (np.nan, np.nan) if a.fast else conformal(con, n_con)
                    sel = [ix for ix, t in enumerate(taus) if abs(t - centre) <= SPAN]
                    c = np.asarray(cur)[sel]
                    bi = sel[int(np.nanargmax(c) if hb else np.nanargmin(c))]
                    rows.append(dict(uid=u, dataset=meta.loc[u, "dataset"], lang=meta.loc[u, "lang"], speaker_id=spk,
                                     version=v, audio_shift=k, judge=j, raw=raw, contrast=con, z=z, p=p, zc=zc, pc=pc,
                                     pred=taus[bi] - centre, zero_point=z0, K=len(n_raw),
                                     roi_motion=lip.get(u, (np.nan, np.nan))[0], aper_speed=lip.get(u, (np.nan, np.nan))[1]))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(uids)} clips, {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"done: {len(rows)} rows, {len(uids)} clips, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
