"""Swarm internals sweep, CPU analysis (research/swarm/internals/PREREG_SWEEP.md).

STEP=dirs   per judge in JUDGES, from DUMP/<judge>/*.npz (40_probe_conv.py dump):
  probes   speaker-grouped 5-fold linear probes at every tapped layer (features: clip mean and
           std of the pooled window activations at r100) for log lip speed (all clips, English
           only, Japanese only), language (en vs ja AUC; en vs all others AUC) and the judge score.
           Control task: the same probe on speaker-permuted labels (selectivity = real minus
           control). The random-init SyncNet (judge syncnet_v2_rand) is the architecture control.
  geometry directions fit on half A speakers only (md5 of speaker id; crc32 parity is degenerate on ids that differ in one digit):
             rate  = mean over English clips of (r132 - r076) clip-mean activation, unit norm
             amp   = mean over English clips of (gain 1.5 - gain 0.5) at r100 (visual only)
             lang  = mean Japanese minus mean English at r100
           reported on half B: cosines between them, the Japanese deficit along rate and amp in
           English SD and as an equivalent speed or gain factor, and the share of the
           Japanese-English mean difference that lies in span(rate, amp) against the share a
           random 2-d subspace gets (2 / C).
  writes   RESULTS/probe_layers_<judge>.csv, RESULTS/probe_geom_<judge>.csv and
           DIRS_OUT/<judge>_dirs.npz (U, mu, beta per tower|layer|name) for the intervention pass.
STEP=summary per judge, from RESULTS/probe_int_<judge>_*.csv: Japanese gap (fixed unit: raw
  English SD), share of the raw gap removed, Japanese rejection at the condition's own 10%
  English cutoff, swap AUC per language, and for every real erase the margin over the best
  rank-matched control (random seeds and top PCs). Speaker bootstrap within language, B draws,
  the same draws for raw and every condition (paired). Writes RESULTS/probe_int_summary_<judge>.csv.
Args (env): STEP, JUDGES, DUMP, SAMPLE, JUDGES_CSV, RESULTS, DIRS_OUT, BOOT.
"""
import glob
import os
import sys
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as P  # noqa: E402

DUMP = Path(os.environ.get("DUMP", "dump"))
RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)
DOUT = Path(os.environ.get("DIRS_OUT", RES)); DOUT.mkdir(parents=True, exist_ok=True)
BOOT = int(os.environ.get("BOOT", "1000"))
LOG_SPEED = np.log(1.32 / 0.76)
LOG_GAIN = np.log(1.5 / 0.5)


def sample():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    s["half"] = [int(hashlib.md5(x.encode()).hexdigest(), 16) % 2 for x in s.speaker]   # 0 = A (fit), 1 = B (report)
    jc = os.environ.get("JUDGES_CSV", "")
    if jc and os.path.exists(jc):
        j = pd.read_csv(jc, usecols=["uid", "version", "lip_speed_mp"], dtype={"uid": str})
        s = s.merge(j[j.version == "r100"].groupby("uid").lip_speed_mp.first().rename("lip_speed"),
                    left_on="uid", right_index=True, how="left")
    else:
        s["lip_speed"] = np.nan
    return s.set_index("uid")


def load(judge, s):
    files = sorted(glob.glob(str(DUMP / judge / "*.npz")))
    Z = {}
    for f in files:
        u = Path(f).stem
        if u in s.index:
            z = np.load(f); Z[u] = {k: z[k] for k in z.files if k not in ("ve", "ae")}
    return Z


def mat(Z, uids, key):
    rows = [Z[u].get(key) for u in uids]
    ok = np.array([r is not None for r in rows])
    if not ok.any():
        return None, ok
    C = next(r for r in rows if r is not None).shape[0]
    return np.stack([r if r is not None else np.full(C, np.nan, np.float32) for r in rows]).astype(np.float64), ok


def unit(x):
    n = np.linalg.norm(x); return x / n if n > 0 else x


def dirs_step(judge, s):
    Z = load(judge, s)
    if not Z:
        print(judge, "no dumps"); return
    uids = np.array(sorted(Z)); m = s.loc[uids]
    lang, spk, half = m.lang.values, m.speaker.values, m.half.values
    score = np.array([float(Z[u].get("score|r100", np.nan)) for u in uids])
    layers = sorted({k.rsplit("|", 2)[0] for k in Z[uids[0]] if k.endswith("|r100|mean")},
                    key=lambda k: list(Z[uids[0]]).index(k + "|r100|mean"))
    ls = np.log(m.lip_speed.values.astype(float))
    en, ja = lang == "en", lang == "ja"
    A_, B_ = half == 0, half == 1
    prows, grows, D = [], [], {}
    for tl in layers:
        tower = tl.split("|")[0]
        Mu, _ = mat(Z, uids, f"{tl}|r100|mean"); Sd, _ = mat(Z, uids, f"{tl}|r100|std")
        X = np.hstack([Mu, Sd]); C = Mu.shape[1]
        rec = dict(judge=judge, layer=tl, C=C, n=len(uids))
        rec["r2_lipspeed_all"] = P.probe_cv(X, ls, spk)
        rec["r2_lipspeed_all_ctrl"] = P.probe_cv(X, P.speaker_permute(ls, spk), spk)
        rec["r2_lipspeed_en"] = P.probe_cv(X[en], ls[en], spk[en])
        rec["r2_lipspeed_ja"] = P.probe_cv(X[ja], ls[ja], spk[ja])
        enja = en | ja
        rec["auc_lang_en_ja"] = P.probe_cv(X[enja], ja[enja].astype(float), spk[enja], "clf")
        rec["auc_lang_en_rest"] = P.probe_cv(X, (~en).astype(float), spk, "clf")
        z = (score - np.nanmean(score[en])) / np.nanstd(score[en])
        rec["r2_score"] = P.probe_cv(X, z, spk)
        rec["r2_score_mean_only"] = P.probe_cv(Mu, z, spk)
        prows.append(rec); print(rec, flush=True)
        # ---- directions, half A English (and Japanese for lang)
        g = dict(judge=judge, layer=tl)
        M76, _ = mat(Z, uids, f"{tl}|r076|mean"); M132, _ = mat(Z, uids, f"{tl}|r132|mean")
        mu = np.nanmean(Mu[en & A_], 0); D[f"{tl}|mu|vec"] = mu.astype(np.float32)
        dirs = {}
        if M76 is not None and M132 is not None:
            dd = M132 - M76; dirs["rate"] = unit(np.nanmean(dd[en & A_], 0))
            shift_B = np.nanmean(dd[en & B_] @ dirs["rate"])            # paired English shift along rate, half B
        if tower == "v":
            G05, _ = mat(Z, uids, f"{tl}|r100g050|mean"); G15, _ = mat(Z, uids, f"{tl}|r100g150|mean")
            if G05 is not None and G15 is not None:
                gg = G15 - G05; dirs["amp"] = unit(np.nanmean(gg[en & A_], 0))
                gshift_B = np.nanmean(gg[en & B_] @ dirs["amp"])
        dlang = np.nanmean(Mu[ja & A_], 0) - np.nanmean(Mu[en & A_], 0); dirs["lang"] = unit(dlang)
        for a_, b_ in (("rate", "amp"), ("rate", "lang"), ("amp", "lang")):
            if a_ in dirs and b_ in dirs:
                g[f"cos_{a_}_{b_}"] = float(dirs[a_] @ dirs[b_])
        Xc = Mu[en & A_] - mu; _, sv, Vt = np.linalg.svd(np.nan_to_num(Xc), full_matrices=False)
        pcs = Vt[:2].T; g["cos_pc1_lang"] = float(abs(pcs[:, 0] @ dirs["lang"]))
        g["pc1_var_share"] = float(sv[0] ** 2 / (sv ** 2).sum())
        for nm in ("rate", "amp", "lang"):
            if nm in dirs:
                p = Mu @ dirs[nm]
                sd_en = np.nanstd(p[en & B_])
                g[f"ja_deficit_{nm}_sd"] = float((np.nanmean(p[en & B_]) - np.nanmean(p[ja & B_])) / sd_en)
                D[f"{tl}|{nm}|beta"] = np.float32(np.nanmean(p[en & A_]) - np.nanmean(p[ja & A_]))
                g[f"beta_{nm}"] = float(D[f"{tl}|{nm}|beta"])
        if "rate" in dirs:
            p = Mu @ dirs["rate"]
            g["ja_speed_equiv"] = float(np.exp(-(np.nanmean(p[en & B_]) - np.nanmean(p[ja & B_])) / shift_B * LOG_SPEED))
        if "amp" in dirs:
            p = Mu @ dirs["amp"]
            g["ja_gain_equiv"] = float(np.exp(-(np.nanmean(p[en & B_]) - np.nanmean(p[ja & B_])) / gshift_B * LOG_GAIN))
        if "rate" in dirs and "amp" in dirs:
            Q = P.orth(np.stack([dirs["rate"], dirs["amp"]], 1))
            dB = np.nanmean(Mu[ja & B_], 0) - np.nanmean(Mu[en & B_], 0)
            g["lang_share_in_artic"] = float(np.sum((Q.T @ dB) ** 2) / np.sum(dB ** 2)); g["random2_share"] = 2.0 / C
            dirs["artic"] = Q
        grows.append(g); print(g, flush=True)
        # ---- erase sets for the intervention pass
        rng = np.random.default_rng(0)
        for nm, U in dirs.items():
            D[f"{tl}|{nm}|U"] = (U if U.ndim == 2 else U[:, None]).astype(np.float32)
        for sd in range(3):
            D[f"{tl}|rand1s{sd}|U"] = P.orth(np.random.default_rng(100 + sd).standard_normal((C, 1)))
        D[f"{tl}|pc1|U"] = pcs[:, :1].astype(np.float32)
        if tower == "v":
            D[f"{tl}|rand2s0|U"] = P.orth(rng.standard_normal((C, 2))); D[f"{tl}|pc2|U"] = pcs.astype(np.float32)
    pd.DataFrame(prows).to_csv(RES / f"probe_layers_{judge}.csv", index=False)
    pd.DataFrame(grows).to_csv(RES / f"probe_geom_{judge}.csv", index=False)
    np.savez(DOUT / f"{judge}_dirs.npz", **D)
    print(f"{judge}: {len(layers)} layers, {len(uids)} clips, dirs -> {DOUT / (judge + '_dirs.npz')}", flush=True)


# ------------------------------------------------------------------ summary
def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return np.nan
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def summary_step(judge, s):
    fs = sorted(glob.glob(str(RES / f"probe_int_{judge}_*of*.csv")))
    if not fs:
        print(judge, "no intervention csv"); return
    d = pd.concat([pd.read_csv(f, dtype={"uid": str}) for f in fs])
    d = d.join(s[["lang", "speaker"]], on="uid")
    if os.environ.get("SUMMARY_HALF") == "B":       # held-out speakers only (directions were fit on half A)
        d = d.join(s[["half"]], on="uid"); d = d[d.half == 1]
    raw = d[d.cond == "raw"].set_index("uid")
    langs = sorted(raw.lang.unique())
    spk = {l: sorted(raw[raw.lang == l].speaker.unique()) for l in langs}
    rng = np.random.default_rng(0)
    draws = [{l: rng.integers(0, len(spk[l]), len(spk[l])) for l in langs} for _ in range(BOOT)]

    order = raw.index.values
    L_ = raw.lang.values; S_ = raw.speaker.values
    rows_of = {l: {sp: np.where((L_ == l) & (S_ == sp))[0] for sp in spk[l]} for l in langs}
    didx = [np.concatenate([rows_of[l][spk[l][i]] for l in langs for i in dr[l]]) for dr in draws]

    def table(c):
        """pos, neg0, neg1 arrays in raw order; clips without a row (steer on non-ja) keep raw."""
        x = raw[["pos", "neg0", "neg1"]].copy()
        y = d[d.cond == c].set_index("uid")
        x.loc[y.index, ["pos", "neg0", "neg1"]] = y[["pos", "neg0", "neg1"]].values
        return x.loc[order].values.astype(float)

    def metrics(x, xr, lab):
        en, ja = lab == "en", lab == "ja"
        sd = np.nanstd(xr[en, 0], ddof=1)
        g = (np.nanmean(x[en, 0]) - np.nanmean(x[ja, 0])) / sd
        graw = (np.nanmean(xr[en, 0]) - np.nanmean(xr[ja, 0])) / sd
        cut = np.nanpercentile(x[en, 0], 10)
        r = dict(gap_ja=g, share=1 - g / graw, rej10_ja=float(np.mean(x[ja, 0] < cut)))
        # in the edited judge's own units (a squeeze shrinks the spread), and at its own 5% false-accept
        # threshold on English swaps (a squeeze can trade false accepts for false rejects)
        sdo = np.nanstd(x[en, 0], ddof=1); g_own = (np.nanmean(x[en, 0]) - np.nanmean(x[ja, 0])) / sdo
        graw_own = graw  # raw judge in its own units is the same thing
        tfa = np.nanpercentile(np.r_[x[en, 1], x[en, 2]], 95)
        r.update(gap_ja_own=g_own, share_own=1 - g_own / graw_own,
                 frr_fa05_en=float(np.mean(x[en, 0] < tfa)), frr_fa05_ja=float(np.mean(x[ja, 0] < tfa)))
        r["frr_fa05_excess"] = r["frr_fa05_ja"] - r["frr_fa05_en"]
        for l in langs:
            if l not in ("en", "ja"):
                o = lab == l; go = (np.nanmean(x[en, 0]) - np.nanmean(x[o, 0])) / sd
                gor = (np.nanmean(xr[en, 0]) - np.nanmean(xr[o, 0])) / sd
                r[f"gap@{l}"] = go; r[f"share@{l}"] = 1 - go / gor   # '@': "share_hi" would clash with the CI suffix
        for l in langs:
            q = x[lab == l]; r[f"auc@{l}" if l == "hi" else f"auc_{l}"] = auc(q[:, 0], np.r_[q[:, 1], q[:, 2]])
        return r

    out = []
    base = table("raw")
    for c in ["raw"] + [c for c in d.cond.unique() if c != "raw"]:
        x = table(c); est = metrics(x, base, L_)
        bs = pd.DataFrame([metrics(x[ix], base[ix], L_[ix]) for ix in didx])
        rec = dict(judge=judge, cond=c, n=len(x))
        for k, v in est.items():
            rec[k] = v; rec[k + "_lo"], rec[k + "_hi"] = np.nanpercentile(bs[k], 2.5), np.nanpercentile(bs[k], 97.5)
        rec["_bs_share"] = bs["share"].values
        out.append(rec)
    T = pd.DataFrame(out)
    # margin of each real erase over its best rank-matched control, paired bootstrap
    T["margin_vs_ctrl"] = np.nan; T["margin_lo"] = np.nan; T["margin_hi"] = np.nan
    for i, r in T.iterrows():
        p = r.cond.split("|")
        if p[0] != "erase" or p[-1].startswith(("rand", "pc")):
            continue
        k = 2 if p[-1] == "artic" else 1
        stem = "|".join(p[:-1])
        ctrl = T[T.cond.isin([f"{stem}|rand{k}s{j}" for j in range(3)] + [f"{stem}|pc{k}"])]
        if ctrl.empty:
            continue
        best = np.max(np.stack(ctrl._bs_share.values), 0)
        diff = r._bs_share - best
        T.loc[i, "margin_vs_ctrl"] = r.share - ctrl.share.max()
        T.loc[i, "margin_lo"], T.loc[i, "margin_hi"] = np.nanpercentile(diff, 2.5), np.nanpercentile(diff, 97.5)
    T.drop(columns="_bs_share").to_csv(RES / f"probe_int_summary_{judge}{'_halfB' if os.environ.get('SUMMARY_HALF') == 'B' else ''}.csv", index=False)
    print(T.drop(columns="_bs_share").round(3).to_string(), flush=True)


if __name__ == "__main__":
    s = sample()
    for j in [x for x in os.environ.get("JUDGES", "syncnet_v2").split(",") if x]:
        if os.environ.get("STEP", "dirs") == "dirs":
            dirs_step(j, s)
        else:
            for half in ("", "B"):                       # all clips, then held-out speakers only
                os.environ["SUMMARY_HALF"] = half; summary_step(j, s)
