"""Judge-internals analysis, CPU (prereg research/internals/PREREG_INTERNALS.md, I1 to I4).

Usage: python 30b_internals_analyse.py SYNCNET_EMB STABLE_EMB SAMPLE VERSIONS_DIR JUDGES_CSV OUT [BOOT]
  SYNCNET_EMB  dir of <uid>__<ver>__g<gain>.npz from 30_internals_dump.py ('-' to skip)
  STABLE_EMB   dir of <uid>__<ver>.npz (unit v, a) from 25_embed_dump.py ('-' to skip)
  SAMPLE       csv uid, group, speaker_id (results_hpc/judge_sample.csv)
  VERSIONS_DIR WORK/versions (224 crops, read for the pixel-level CCA baseline) ('-' to skip)
  JUDGES_CSV   results_hpc/judges.csv (lip_speed_mp per uid; '-' to use npz 'aper')
Writes OUT/internals_summary.json, OUT/internals_clips.csv, OUT/internals_gain.csv.
Exclusions follow the headline: ASD not_talking and face rate < 0.6 are already absent from
SAMPLE's versions in practice; clips with < 40 windows are dropped and counted.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import internals_lib as L  # noqa: E402

SYN, STB, SAMPLE, VDIR, JCSV, OUT = sys.argv[1:7]
B = int(sys.argv[7]) if len(sys.argv) > 7 else 2000
os.makedirs(OUT, exist_ok=True)
LANGS2 = ["ja", "ko", "zh", "hi"]


def sample():
    s = pd.read_csv(SAMPLE, dtype={"uid": str})
    if os.environ.get("NO_EXCL") != "1":
        s = L.headline_keep(s)
    s["lang"] = s["group"]; s["speaker"] = s["lang"] + "_" + s["speaker_id"].astype(str)
    s.loc[s.speaker_id.isna(), "speaker"] = s["lang"] + "_" + s["uid"]
    return s[["uid", "lang", "speaker"]]


def lip_speed(s):
    if JCSV != "-" and os.path.exists(JCSV):
        j = pd.read_csv(JCSV, usecols=["uid", "version", "lip_speed_mp"])
        return j[j.version == "r100"].groupby("uid").lip_speed_mp.first()
    return None


def load_judge(name, files_of, metric):
    """files_of(uid, ver, g) -> path or None. Returns E[(uid, ver, g)] = dict of arrays."""
    E = {}
    for p in files_of():
        z = np.load(p); key = Path(p).name[:-4].split("__")
        uid, ver = key[0], key[1]; g = int(key[2][1:]) / 100 if len(key) > 2 else 1.0
        if "v" not in z or len(z["v"]) < 40:
            continue
        E[(uid, ver, g)] = {k: z[k].astype(np.float32) for k in z.files}
    print(f"{name}: {len(E)} arrays", flush=True)
    return E


def swap_auc(df, E, fn, ver="r100", g=1.0, k=3, seed=0):
    rng = np.random.default_rng(seed); out = {}
    for l, d in df.groupby("lang"):
        uids, spk = d.uid.values, d.speaker.values; pos, neg = [], []
        for i, u in enumerate(uids):
            pos.append(fn(E[(u, ver, g)]["v"], E[(u, ver, g)]["a"]))
            cand = [j for j in range(len(uids)) if spk[j] != spk[i]]
            for j in rng.choice(cand, size=min(k, len(cand)), replace=False):
                neg.append(fn(E[(u, ver, g)]["v"], E[(uids[j], ver, g)]["a"]))
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; sc = np.r_[pos, neg]
        ok = np.isfinite(sc)
        out[l] = float(roc_auc_score(y[ok], sc[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan
    return out


def judge_block(name, E, metric, s, ls):
    R = {}
    rows = []
    for (u, ver, g), z in E.items():
        if ver != "r100" or g != 1.0:
            continue
        conf = L.score(z["v"], z["a"], metric)
        asp = np.nan
        if ls is not None and u in ls.index:
            asp = float(ls[u])
        elif "aper" in z and len(z["aper"]) > 2 and np.isfinite(z["aper"]).mean() > 0.5:
            asp = float(np.nanmean(np.abs(np.diff(z["aper"]))))
        rows.append(dict(uid=u, conf=conf, lip_speed=asp, **L.decompose(z["v"], z["a"])))
    df = pd.DataFrame(rows).merge(s, on="uid")
    langs = [l for l in LANGS2 if (df.lang == l).sum() >= 5]
    R["n"] = df.groupby("lang").uid.size().to_dict(); R["speakers"] = df.groupby("lang").speaker.nunique().to_dict()
    # factor gaps: en minus l2 in log units (log sv, log sa, log kappa) and raw descriptive means
    for c in ["sv", "sa", "kappa", "D", "conf"]:
        df[f"log_{c}"] = np.log(df[c].clip(lower=1e-6))
    for l2 in langs:
        R[f"dlog_{l2}"] = {c: L.fmt(L.boot(df, lambda d, c=c, l2=l2: float(
            d.loc[d.lang == "en", f"log_{c}"].mean() - d.loc[d.lang == l2, f"log_{c}"].mean()), B))
            for c in ["conf", "sv", "sa", "kappa", "D"]}
    desc = ["S", "sv", "sa", "kappa", "rho_peak", "mu_v", "mu_a", "cos_mu", "hw_v", "hw_a", "r1_v", "r1_a",
            "pr_v", "pr_a", "dyn_frac_v", "dyn_frac_a", "lip_speed"]
    R["means"] = {c: {l: float(d[c].mean()) for l, d in df.groupby("lang")} for c in desc}
    m = df.dropna(subset=["lip_speed"])
    R["spearman_lip_speed"] = {c: {l: float(spearmanr(d[c], d.lip_speed)[0]) for l, d in m.groupby("lang")}
                               for c in ["conf", "sv", "sa", "kappa"]} if len(m) > 20 else {}
    # interventions (I2): one factor set to the English level, exact rescoring
    en = df[df.lang == "en"]
    mus = [E[(u, "r100", 1.0)] for u in en.uid]
    rng = np.random.default_rng(1)
    ref = dict(sv=float(en.sv.median()), sa=float(en.sa.median()),
               mu_v=np.mean([z["v"].mean(0) for z in mus], 0), mu_a=np.mean([z["a"].mean(0) for z in mus], 0))
    I = {}
    for mode in L.MODES:
        if metric == "cos" and mode == "centre":
            continue
        col = f"s_{mode}"; vals = []
        for u in df.uid:
            ref["rand"] = float(rng.choice(en.sv.values) / ref["sv"])
            vals.append(L.intervene(E[(u, "r100", 1.0)]["v"], E[(u, "r100", 1.0)]["a"], mode, metric, ref))
        df[col] = vals
        # counterfactual column: the intervention is applied to the non-English clips only and English
        # stays raw, so gap and rejection are measured against the unchanged English distribution
        # (applying it to English too would shrink the English SD and hide the effect).
        df[f"cf_{mode}"] = np.where(df.lang == "en", df["s_raw"], df[col]) if mode not in ("raw", "ncc") else df[col]  # ncc is a different readout: all clips
        fn = (lambda v, a, mode=mode: L.intervene(v, a, mode, metric, dict(ref, rand=1.0)))
        cfc = f"cf_{mode}"
        I[mode] = {"gap_" + l2: L.fmt(L.boot(df, L.gap(cfc, l2), B)) for l2 in langs}
        I[mode].update({"rej10_" + l2: L.fmt(L.boot(df, L.rej10(cfc, l2), B)) for l2 in langs})
        I[mode]["swap_auc"] = swap_auc(df, E, fn)
        I[mode]["spearman_lip_speed"] = {l: float(spearmanr(d[col], d.lip_speed, nan_policy="omit")[0])
                                         for l, d in df.groupby("lang")}
        print(name, mode, I[mode], flush=True)
    R["interventions"] = I
    # share of the gap removed by each intervention, paired within bootstrap draws
    for l2 in langs:
        R[f"gap_share_removed_{l2}"] = {mode: L.fmt(L.boot(df, lambda d, mode=mode, l2=l2: 1 - L.gap(f"cf_{mode}", l2)(d) / L.gap("s_raw", l2)(d), B))
                                        for mode in I if mode != "raw"}
    return R, df


def speed_route(name, E, metric, s):
    """I3: does the speed effect (H1) go through visual energy or through evidence quality?"""
    rows = []
    for (u, ver, g), z in E.items():
        if g != 1.0 or ver == "r100" or (u, "r100", 1.0) not in E:
            continue
        z0 = E[(u, "r100", 1.0)]
        f1, f0 = L.decompose(z["v"], z["a"]), L.decompose(z0["v"], z0["a"])
        c1, c0 = L.score(z["v"], z["a"], metric), L.score(z0["v"], z0["a"], metric)
        # counterfactual: the sped-up clip with its visual residual energy set back to r100's
        cf = L.intervene(z["v"], z["a"], "gain_v", metric, dict(sv=f0["sv"], sa=f0["sa"]))
        rows.append(dict(uid=u, ver=ver, dconf=c1 - c0, dconf_cf=cf - c0, dlog_sv=np.log(f1["sv"] / f0["sv"]),
                         dlog_sa=np.log(f1["sa"] / f0["sa"]), dkappa=f1["kappa"] - f0["kappa"]))
    if not rows:
        return {}
    d = pd.DataFrame(rows).merge(s, on="uid"); R = {}
    for ver, x in d.groupby("ver"):
        R[ver] = {c: L.fmt(L.boot(x, lambda q, c=c: float(q[c].mean()), B)) for c in ["dconf", "dconf_cf", "dlog_sv", "dlog_sa", "dkappa"]}
        R[ver]["share_of_dconf_via_sv"] = L.fmt(L.boot(x, lambda q: float(1 - q.dconf_cf.mean() / q.dconf.mean()), B))
    return R


def gain_curve(E, s):
    """I4 (SyncNet only here): conf and factors vs pixel motion gain alpha."""
    rows = []
    for (u, ver, g), z in E.items():
        if ver != "r100":
            continue
        f = L.decompose(z["v"], z["a"])
        rows.append(dict(uid=u, gain=g, conf=L.score(z["v"], z["a"], "euclid"), sv=f["sv"], kappa=f["kappa"]))
    if not rows:
        return {}, None
    d = pd.DataFrame(rows).merge(s, on="uid")
    R = {"means": d.groupby(["lang", "gain"])[["conf", "sv", "kappa"]].mean().round(4).reset_index().to_dict("records")}
    # elasticity of conf and sv to alpha in log-log, alphas 0.5..1.5, per clip then averaged
    p = d[d.gain > 0].copy(); p["lg"] = np.log(p.gain)
    for c in ["conf", "sv", "kappa"]:
        p["l" + c] = np.log(p[c].clip(lower=1e-6))
    def slope(q, c):
        return float(np.mean([np.polyfit(x.lg, x["l" + c], 1)[0] for _, x in q.groupby("uid") if x.gain.nunique() >= 2]))
    for c in ["conf", "sv", "kappa"]:
        R[f"elasticity_{c}"] = {l: L.fmt(L.boot(q, lambda qq, c=c: slope(qq, c), max(200, B // 10))) for l, q in p.groupby("lang")}
    return R, d


def cca_block(E, s, k=8):
    """I5: linear sync evidence per layer. Fit ridge CCA on English speaker half A (size matched to
    the Japanese half A), evaluate kappa_CCA on half B of each language. ja-fit tests whether a
    Japanese-specific projection recovers the evidence (projection mismatch vs missing evidence)."""
    from sklearn.decomposition import PCA
    import cv2
    rng = np.random.default_rng(0)
    keys = [u for (u, ver, g) in E if ver == "r100" and g == 1.0 and "vc" in E[(u, ver, g)]]
    d = s[s.uid.isin(keys)]
    keys = [u for u in keys if u in set(d.uid)]  # dumps of clips dropped by the headline exclusions are not in s
    half = {}
    for l, x in d.groupby("lang"):
        sp = rng.permutation(x.speaker.unique()); half[l] = (set(sp[:len(sp) // 2]), set(sp[len(sp) // 2:]))
    lang_of = dict(zip(d.uid, d.lang)); spk_of = dict(zip(d.uid, d.speaker))

    def mouth_pix(u):
        cap = cv2.VideoCapture(f"{VDIR}/{u}/r100.mp4"); fr = []
        while True:
            ok, x = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(cv2.resize(x, (224, 224)), cv2.COLOR_BGR2GRAY)[112:176, 56:168]
            fr.append(cv2.resize(g, (28, 16)).astype(np.float32).ravel() / 255.0)
        fr = np.stack(fr); return np.stack([fr[t:t + 5].ravel() for t in range(len(fr) - 4)])

    def mfw(m, T):
        return np.stack([m[:, t * 4:t * 4 + 20].ravel() for t in range(T)])

    layers = {"conv1_vs_mfcc": lambda z, u: (z["vc1"], mfw(z["mfcc"], len(z["vc1"]))),
              "conv": lambda z, u: (z["vc"], z["ac"]), "final": lambda z, u: (z["v"], z["a"]),
              "rnd_conv": lambda z, u: (z["rnd_vc"], z["rnd_ac"]), "rnd_final": lambda z, u: (z["rnd_v"], z["rnd_a"])}
    if VDIR != "-":
        layers = {"input_pixels_vs_mfcc": lambda z, u: (mouth_pix(u), mfw(z["mfcc"], len(z["v"]))), **layers}
    out = {}
    for name, get in layers.items():
        F = {}
        for u in keys:
            try:
                x, y = get(E[(u, "r100", 1.0)], u); T = min(len(x), len(y))
                if T >= 40:
                    F[u] = (x[:T] - x[:T].mean(0), y[:T] - y[:T].mean(0))
            except KeyError:
                pass
        if len(F) < 20:
            continue
        def us(l, h):
            return [u for u in F if lang_of[u] == l and spk_of[u] in half[l][h]]
        res = {}
        nja = sum(len(F[u][0]) for u in us("ja", 0))
        for fit in ("en", "ja"):
            tr = us(fit, 0)
            if fit == "en":
                keep, acc = [], 0
                for u in rng.permutation(tr):
                    if acc < nja:
                        keep.append(u); acc += len(F[u][0])
                tr = keep
            X = np.concatenate([F[u][0] for u in tr]); Y = np.concatenate([F[u][1] for u in tr])
            px = PCA(64, random_state=0).fit(X) if X.shape[1] > 64 else None
            py = PCA(64, random_state=0).fit(Y) if Y.shape[1] > 64 else None
            tx = px.transform if px else (lambda Z: Z); ty = py.transform if py else (lambda Z: Z)
            A, Bm = L.ridge_cca(tx(X), ty(Y), k)
            for ev in sorted(set(lang_of.values())):
                ue = us(ev, 1)
                if len(ue) < 3:
                    continue
                kk = np.array([L.cca_clip_kappa(tx(F[u][0]), ty(F[u][1]), A, Bm, k) for u in ue])
                res[f"fit_{fit}_eval_{ev}"] = dict(kappa=round(float(kk[:, 0].mean()), 4), rho_lag0=round(float(kk[:, 1].mean()), 4), n=len(ue))
        out[name] = res; print("cca", name, res, flush=True)
    return out


def main():
    s = sample(); ls = lip_speed(s); R = {}
    if SYN != "-":
        E = load_judge("syncnet_v2", lambda: glob.glob(f"{SYN}/*__*__g*.npz"), "euclid")
        R["syncnet_v2"], d1 = judge_block("syncnet_v2", E, "euclid", s, ls)
        d1.to_csv(f"{OUT}/internals_clips_syncnet.csv", index=False)
        R["syncnet_v2"]["speed_route"] = speed_route("syncnet_v2", E, "euclid", s)
        R["syncnet_v2"]["gain"], gd = gain_curve(E, s)
        if gd is not None:
            gd.to_csv(f"{OUT}/internals_gain.csv", index=False)
        R["syncnet_v2"]["cca"] = cca_block(E, s)
        del E
    if STB != "-":
        E = load_judge("stable_syncnet", lambda: glob.glob(f"{STB}/*__*.npz"), "cos")
        E = {k: {"v": L.unit(z["v"]), "a": L.unit(z["a"])} for k, z in E.items()}
        R["stable_syncnet"], d2 = judge_block("stable_syncnet", E, "cos", s, ls)
        d2.to_csv(f"{OUT}/internals_clips_stable.csv", index=False)
        R["stable_syncnet"]["speed_route"] = speed_route("stable_syncnet", E, "cos", s)
    json.dump(R, open(f"{OUT}/internals_summary.json", "w"), indent=1, default=str)
    print("wrote", f"{OUT}/internals_summary.json")


if __name__ == "__main__":
    main()
