"""Analysis for the embedding dumps (prereg research/backlog/PREREG_EMBED.md). CPU only.

usage: python 25b_embed_analyse.py EMB_ROOT VERSIONS_DIR SAMPLE results_hpc OUT [B=2000]
EMB_ROOT/syncnet/<uid>__<v>.npz  (fix/extract.py: per-frame SyncNet v2 v, a; Euclidean)
EMB_ROOT/stable/<uid>__<v>.npz   (25_embed_dump.py: per-window StableSyncNet v, a; cosine)
Per clip x version x judge:
  conf   median(curve) - min(curve), curve = mean over windows of distance at offset d (+-15)
  dmin   min(curve)     (agreement at the best offset; lower is better)
  dmed   median(curve)  (distance level away from the best offset: the floor)
  cv, ca stream distinctiveness: mean distance between a stream's own embeddings k windows
         apart, k = 1..15 (same metric as the judge). vnorm, anorm: mean embedding norms
         (SyncNet distances are Euclidean on unnormalised embeddings, so norms matter)
  conf_act, conf_quiet  conf from speech-active windows only (window audio RMS above the
         clip's 40th percentile) and from the rest
Tests (L vs en, r100 unless stated; English-SD units; speaker bootstrap within language):
  E1  gap in conf = gap in dmed - gap in dmin; share of the conf gap carried by each term
  E2  z(conf) ~ lang + z(cv) + z(ca): change of the L coefficient when each stream term is
      added (mediated share); and cv, ca by language and by version (r076, r100, r132)
  E4  gap in conf_act vs gap in conf_quiet, and the share of quiet windows by language
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.io import wavfile

EMB, VERD, SAMPLE, R, OUT = (Path(x) for x in sys.argv[1:6])
B = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
OUT.mkdir(parents=True, exist_ok=True)
VS, FPS, SR = 15, 25, 16000
NF = {"syncnet": 5, "stable": 16}


def dist(judge, x, y):
    if judge == "syncnet":
        return np.sqrt(((x - y) ** 2).sum(-1))
    return 1 - (x * y).sum(-1)


def clip_stats(judge, v, a, rms):
    v, a = v.astype(np.float32), a.astype(np.float32)
    n = min(len(v), len(a))
    v, a = v[:n], a[:n]
    if n < 2 * VS + 8:
        return None
    idx = np.arange(VS, n - VS)
    D = np.stack([dist(judge, v[idx], a[idx + d]) for d in range(-VS, VS + 1)], 1)   # [windows, offsets]
    curve = D.mean(0)
    k = int(curve.argmin())
    out = dict(conf=float(np.median(curve) - curve[k]), dmin=float(curve[k]), dmed=float(np.median(curve)),
               offset=VS - k)
    out["cv"] = float(np.mean([dist(judge, v[idx], v[idx + s]).mean() for s in range(1, VS + 1)]))
    out["ca"] = float(np.mean([dist(judge, a[idx], a[idx + s]).mean() for s in range(1, VS + 1)]))
    out["vnorm"], out["anorm"] = float(np.linalg.norm(v, axis=1).mean()), float(np.linalg.norm(a, axis=1).mean())
    if rms is not None:
        w = np.array([rms[i:i + NF[judge]].mean() for i in idx])
        act = w > np.quantile(w, 0.4)
        for name, m in (("conf_act", act), ("conf_quiet", ~act)):
            c = D[m].mean(0) if m.sum() >= 5 else None
            out[name] = float(np.median(c) - c.min()) if c is not None else np.nan
        out["quiet_db"] = float(20 * np.log10((w[~act].mean() + 1e-9) / (w[act].mean() + 1e-9)))
    return out


def frame_rms(wav):
    _, x = wavfile.read(wav)
    x = x.astype(np.float32) / 32768
    hop = SR // FPS
    n = len(x) // hop
    return np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(1))


s = pd.read_csv(SAMPLE, dtype={"uid": str})
s["speaker_id"] = s.speaker_id.astype(str)
asd = pd.read_csv(R / "asd.csv", dtype={"uid": str})
pre = pd.read_csv(R / "preprocess.csv", dtype={"uid": str})
drop = set(asd[asd.label_ai == "not_talking"].uid) | set(pre[pre.face_rate < 0.6].uid)
s = s[~s.uid.isin(drop)]
rows = []
for judge in ("syncnet", "stable"):
    for f in sorted((EMB / judge).glob("*__*.npz")):
        uid, ver = f.stem.split("__")
        if uid not in set(s.uid):
            continue
        z = np.load(f)
        wav = VERD / uid / f"{ver}.wav"
        st = clip_stats(judge, z["v"], z["a"], frame_rms(wav) if wav.exists() else None)
        if st:
            rows.append(dict(judge=judge, uid=uid, version=ver, **st))
c = pd.DataFrame(rows).merge(s[["uid", "group", "speaker_id"]], on="uid")
c.to_csv(OUT / "embed_clip_stats.csv", index=False, float_format="%.5g")
print("clips per judge x version:", c.groupby(["judge", "version"]).uid.nunique().to_dict(), flush=True)
rng = np.random.default_rng(0)


def boot(g, fn):
    by = [[np.asarray(ix) for ix in h.groupby("speaker_id").indices.values()] for _, h in g.groupby("group")]
    offs = [h.index.values for _, h in g.groupby("group")]
    pt = fn(g)
    draws = []
    for _ in range(B):
        idx = np.concatenate([np.concatenate([o[gr[i]] for i in rng.integers(0, len(gr), len(gr))])
                              for gr, o in zip(by, offs)])
        draws.append(fn(g.loc[idx]))
    return pt, pd.DataFrame(draws)


def e1(g):
    en = g[g.group == "en"]
    sd = en.conf.std(ddof=1)
    out = {}
    for L in sorted(set(g.group) - {"en"}):
        h = g[g.group == L]
        out[f"{L}_gap_conf"] = (en.conf.mean() - h.conf.mean()) / sd
        out[f"{L}_gap_dmed"] = (en.dmed.mean() - h.dmed.mean()) / sd    # positive: L has a lower floor
        out[f"{L}_gap_dmin"] = (en.dmin.mean() - h.dmin.mean()) / sd    # negative: L agrees worse at best offset
        for col in ("cv", "ca", "vnorm", "anorm", "conf_act", "conf_quiet", "quiet_db"):
            if col in g:
                unit = sd if col.startswith("conf") else en[col].std(ddof=1)
                out[f"{L}_gap_{col}"] = (en[col].mean() - h[col].mean()) / unit
    return out


def e2(g):
    zs = lambda x: (x - g[g.group == "en"][x.name].mean()) / g[g.group == "en"][x.name].std(ddof=1)
    y = zs(g.conf).values
    langs = sorted(set(g.group) - {"en"})
    X0 = np.column_stack([np.ones(len(g))] + [(g.group == L).values.astype(float) for L in langs])
    out = {}
    for name, extra in (("base", []), ("cv", ["cv"]), ("ca", ["ca"]), ("both", ["cv", "ca"])):
        X = np.column_stack([X0] + [zs(g[e]).values for e in extra]) if extra else X0
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        for i, L in enumerate(langs):
            out[f"{L}_{name}"] = b[1 + i]
        for j, e in enumerate(extra):
            out[f"slope_{e}_{name}"] = b[1 + len(langs) + j]
    for L in langs:
        for name in ("cv", "ca", "both"):
            out[f"{L}_mediated_{name}"] = 1 - out[f"{L}_{name}"] / out[f"{L}_base"]
    return out


res = []
for judge, gj in c.groupby("judge"):
    g = gj[gj.version == "r100"].dropna(subset=["conf"]).reset_index(drop=True)
    if (g.group == "en").sum() < 10:
        continue
    for name, fn in (("E1_E4", e1), ("E2", e2)):
        gg = g.dropna(subset=["cv", "ca"]).reset_index(drop=True) if name == "E2" else g
        pt, dr = boot(gg, fn)
        for k, v in pt.items():
            res.append(dict(judge=judge, test=name, stat=k, value=v, lo=dr[k].quantile(0.025),
                            hi=dr[k].quantile(0.975)))
r = pd.DataFrame(res)
r.to_csv(OUT / "embed_tests.csv", index=False, float_format="%.4f")
byver = c.groupby(["judge", "version", "group"])[["conf", "dmin", "dmed", "cv", "ca", "vnorm", "anorm"]].mean().reset_index()
byver.to_csv(OUT / "embed_by_version.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
print(r[r.stat.str.startswith("ja_")].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(byver.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
