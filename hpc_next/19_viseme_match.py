"""Viseme-matched window test (PREREG_VISEME.md). CPU only.

Reads results/viseme_windows.csv (+ viseme_phones.csv for the sensitivity runs) written by
17_viseme_windows.sbatch, and writes results/viseme_match.md and viseme_match.json.

  python 19_viseme_match.py                 # real data
  python 19_viseme_match.py --fake content  # synthetic check: gap fully explained by content
  python 19_viseme_match.py --fake judge    # synthetic check: gap is a pure language offset

Estimands (all in SD of English per-window valley depth, English minus Japanese):
  G0  raw gap over speech windows
  G1  gap after coarsened exact matching on phone-class content (Japanese windows weighted)
  G2  gap after matching on phone-class content plus measured lip motion
CIs: 2,000 bootstrap draws resampling speakers within language.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import viseme  # noqa: E402

B, SEED = 2000, 0
LIP = ["sh_bilabial", "sh_labiodental"]


# ------------------------------------------------------------------ strata
def strata(w, cuts=None, motion=False):
    """Coarsened content key per window (pre-registered bins)."""
    lip = ((w[LIP].sum(axis=1)) >= 0.2).astype(int)                      # >= 40 ms lip contact
    rnd = np.digitize(w.sh_rounded, [1e-9, 0.5 + 1e-9])             # 0, (0, .5], > .5
    opn = np.digitize(w.sh_open, [1e-9, 0.5 + 1e-9])
    spc = (1 - w.sh_sil >= 0.9).astype(int)                         # [.5, .9) or >= .9 speech
    ons = np.clip(w.n_onsets, 1, 4) - 1                             # <=1, 2, 3, >=4
    key = lip * 1000 + rnd * 100 + opn * 10 + spc * 4 + ons
    if motion:
        r = np.digitize(w.ap_range, cuts["ap_range"])
        s = np.digitize(w.ap_speed, cuts["ap_speed"])
        key = key * 100 + r * 10 + s
    return key.astype(np.int64).to_numpy()


def motion_cuts(w):
    return {c: np.nanquantile(w[c], [0.2, 0.4, 0.6, 0.8]) for c in ("ap_range", "ap_speed")}


# ------------------------------------------------------------------ estimators
def tables(w, key, y="z"):
    """Per (speaker, stratum) sums and counts, as dense arrays, for a fast bootstrap."""
    spk = w.speaker_id.astype(str).to_numpy()
    lang = w.language.to_numpy()
    out = {}
    for L in ("en", "ja"):
        m = lang == L
        s_ids, s_inv = np.unique(spk[m], return_inverse=True)
        out[L] = (s_ids, s_inv, key[m], w[y].to_numpy()[m])
    keys = np.unique(key)
    kidx = {k: i for i, k in enumerate(keys)}
    mats = {}
    for L, (s_ids, s_inv, k, v) in out.items():
        ki = np.array([kidx[x] for x in k])
        S = np.zeros((len(s_ids), len(keys)))
        N = np.zeros((len(s_ids), len(keys)))
        np.add.at(S, (s_inv, ki), v)
        np.add.at(N, (s_inv, ki), 1)
        mats[L] = (S, N)
    return mats


def gap_from(mats, we=None, wj=None):
    """Raw and matched gap for speaker weights we, wj (bootstrap multiplicities)."""
    (Se, Ne), (Sj, Nj) = mats["en"], mats["ja"]
    we = np.ones(len(Se)) if we is None else we
    wj = np.ones(len(Sj)) if wj is None else wj
    se, ne, sj, nj = we @ Se, we @ Ne, wj @ Sj, wj @ Nj
    raw = se.sum() / ne.sum() - sj.sum() / nj.sum()
    ok = (ne > 0) & (nj > 0)
    cover = nj[ok].sum() / nj.sum()
    matched = np.sum(nj[ok] * (se[ok] / ne[ok] - sj[ok] / nj[ok])) / nj[ok].sum()
    return raw, matched, cover


def boot(mats, rng):
    ne, nj = len(mats["en"][0]), len(mats["ja"][0])
    draws = []
    for _ in range(B):
        we = np.bincount(rng.integers(0, ne, ne), minlength=ne).astype(float)
        wj = np.bincount(rng.integers(0, nj, nj), minlength=nj).astype(float)
        draws.append(gap_from(mats, we, wj))
    return np.array(draws)


def ci(x):
    return [float(np.nanquantile(x, 0.025)), float(np.nanquantile(x, 0.975))]


def diff_ci(w, mask_a, mask_b, rng, y="z"):
    """Mean(a) - mean(b) with a speaker bootstrap (used for controls)."""
    spk = w.speaker_id.astype(str).to_numpy()
    ids, inv = np.unique(spk, return_inverse=True)
    v = w[y].to_numpy(dtype=float)
    ok = ~np.isnan(v)                       # a NaN outcome would make the point estimate NaN
    mask_a, mask_b, v = mask_a & ok, mask_b & ok, np.where(ok, v, 0.0)
    Sa = np.bincount(inv, v * mask_a, len(ids)); Na = np.bincount(inv, mask_a * 1.0, len(ids))
    Sb = np.bincount(inv, v * mask_b, len(ids)); Nb = np.bincount(inv, mask_b * 1.0, len(ids))
    if Na.sum() == 0 or Nb.sum() == 0:      # an empty group: no estimate, and no fake CI
        return float("nan"), [float("nan"), float("nan")]
    est = Sa.sum() / Na.sum() - Sb.sum() / Nb.sum()
    d = []
    for _ in range(B):
        m = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        d.append((m @ Sa) / max(m @ Na, 1) - (m @ Sb) / max(m @ Nb, 1))
    return float(est), ci(np.array(d))


def regression_gap(w, rng, motion):
    """Secondary: OLS of z on ja + continuous content (+ motion), speaker bootstrap."""
    cols = [f"sh_{c}" for c in viseme.CLASSES if c not in ("sil", "other", "compressed")]
    cols += ["sh_sil", "n_onsets"] + (["ap_range", "ap_speed", "ap_mean"] if motion else [])
    d = w.dropna(subset=cols + ["z"])
    X = np.column_stack([np.ones(len(d)), (d.language == "ja").astype(float)] + [d[c] for c in cols])
    y = d.z.to_numpy()
    spk = d.speaker_id.astype(str).to_numpy()
    ids, inv = np.unique(spk, return_inverse=True)
    est = -np.linalg.lstsq(X, y, rcond=None)[0][1]
    XtX = np.stack([X[inv == i].T @ X[inv == i] for i in range(len(ids))])
    Xty = np.stack([X[inv == i].T @ y[inv == i] for i in range(len(ids))])
    draws = []
    for _ in range(B):
        m = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        draws.append(-np.linalg.lstsq(np.tensordot(m, XtX, 1), m @ Xty, rcond=None)[0][1])
    return float(est), ci(np.array(draws))


# ------------------------------------------------------------------ inputs
def load(results):
    w = pd.read_csv(results / "viseme_windows.csv", dtype={"uid": str})
    return w


def recompute_features(w, phones, **kw):
    """Window content from the phone table under a different class mapping (sensitivity)."""
    out = []
    for uid, g in w.groupby("uid", sort=False):
        ph = phones[phones.uid == uid].to_dict("records")
        n = int(g.win.max()) + 1 + viseme.WIN
        f = viseme.window_features(ph, n, int(g.offset.iloc[0]), **kw)
        sub = g.copy()
        new = pd.DataFrame([f[i] for i in sub.win], index=sub.index)
        sub[new.columns] = new
        out.append(sub)
    return pd.concat(out)


def fake(kind, rng):
    """Synthetic windows. 'content': depth depends only on content and motion, and Japanese
    has less of both. 'judge': same content and motion distribution in both languages, plus a
    -0.8 SD Japanese offset."""
    rows = []
    for L, n_spk in (("en", 150), ("ja", 90)):
        for s in range(n_spk):
            spk_eff = rng.normal(0, 0.3)
            for i in range(180):
                lessc = (L == "ja") and kind == "content"
                p_lip = 0.18 if lessc else 0.35
                lipc = rng.random() < p_lip
                bil = lipc * rng.uniform(0.2, 0.6)
                rnd = rng.choice([0, 0.3, 0.7], p=[0.6, 0.25, 0.15] if lessc else [0.4, 0.35, 0.25])
                opn = rng.choice([0, 0.3, 0.7], p=[0.4, 0.4, 0.2])
                sil = rng.choice([0.0, 0.2, 0.4], p=[0.6, 0.25, 0.15])
                ons = int(rng.integers(1, 6))
                ap_range = max(rng.normal(0.25 if lessc else 0.35, 0.1) + 0.2 * bil, 0)
                ap_speed = ap_range / 3 + abs(rng.normal(0, 0.02))
                depth = (1.0 * lipc + 0.6 * rnd + 2.0 * ap_range + 0.1 * ons + spk_eff
                         + rng.normal(0, 1.0) - (0.8 if (L == "ja" and kind == "judge") else 0))
                rows.append(dict(uid=f"{L}_{s}", speaker_id=f"{L}{s}", language=L, win=i, offset=0,
                                 depth=depth, sh_bilabial=bil, sh_labiodental=0.0, sh_rounded=rnd,
                                 sh_compressed=0.0, sh_open=opn, sh_spread=0.1, sh_protruded=0.0,
                                 sh_other=max(1 - bil - rnd - opn - sil - 0.1, 0), sh_sil=sil,
                                 n_onsets=ons, ap_range=ap_range, ap_speed=ap_speed, ap_mean=0.3))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def analyse(w, rng, phones=None):
    # pre-registered exclusions: clips with > 20% OOV words or < 50 speech windows
    if "oov" in w:
        w = w[w.oov <= 0.2]
    w = w[(w.sh_sil <= 0.5) & w.language.isin(["en", "ja"])].copy()
    w = w[w.groupby("uid").win.transform("size") >= 50]
    en = w[w.language == "en"].depth
    w["z"] = (w.depth - en.mean()) / en.std()
    res = {"n_windows": w.groupby("language").size().to_dict(),
           "n_clips": w.groupby("language").uid.nunique().to_dict(),
           "n_speakers": w.groupby("language").speaker_id.nunique().to_dict()}
    cuts = motion_cuts(w)
    wm = w.dropna(subset=["ap_range", "ap_speed"])
    for name, d, mot in (("content", w, False), ("content_motion", wm, True)):
        mats = tables(d, strata(d, cuts, mot))
        raw, g, cov = gap_from(mats)
        bd = boot(mats, rng)
        res[name] = dict(G0=raw, G0_ci=ci(bd[:, 0]), G=g, G_ci=ci(bd[:, 1]), coverage=cov,
                         ratio=g / raw, ratio_ci=ci(bd[:, 1] / bd[:, 0]),
                         n_strata=int(len(np.unique(strata(d, cuts, mot)))))
    # negative control: content labels rolled by half a clip, so they no longer line up
    rolled = w.copy()
    fcols = [c for c in w.columns if c.startswith("sh_")] + ["n_onsets"]
    rolled[fcols] = (w.groupby("uid", group_keys=False)[fcols]
                     .apply(lambda g: pd.DataFrame(np.roll(g.to_numpy(), len(g) // 2, 0),
                                                   index=g.index, columns=fcols)))
    rolled = rolled[rolled.sh_sil <= 0.5]
    mats = tables(rolled, strata(rolled))
    raw, g, cov = gap_from(mats)
    bd = boot(mats, rng)
    res["neg_control_rolled"] = dict(G0=raw, G=g, G_ci=ci(bd[:, 1]), ratio=g / raw, coverage=cov)
    # positive control: English windows with lip contact score higher than without
    e = w[w.language == "en"]
    lipm = (e[LIP].sum(axis=1) >= 0.2).to_numpy()
    res["pos_control_en_lip"] = dict(zip(("diff", "ci"), diff_ci(e, lipm, ~lipm, rng)))
    # measurement validity: lip-contact windows have smaller mean aperture than open-vowel ones
    val = {}
    for L in ("en", "ja"):
        x = wm[wm.language == L].copy()
        x["z"] = x.ap_mean
        a = (x[LIP].sum(axis=1) >= 0.5).to_numpy(); b = (x.sh_open >= 0.5).to_numpy()
        val[L] = dict(zip(("aperture_lip_minus_open", "ci"), diff_ci(x, a, b, rng)))
    res["validity_aperture"] = val
    # secondary: regression adjustment
    for name, mot in (("reg_content", False), ("reg_content_motion", True)):
        res[name] = dict(zip(("gap", "ci"), regression_gap(w if not mot else wm, rng, mot)))
    # sensitivity: class mapping (needs the phone table)
    if phones is not None:
        for name, kw in (("sens_u_as_rounded", dict(merge_u=True)),
                         ("sens_f_as_rounded", dict(f_as_rounded=True))):
            s = recompute_features(w, phones, **kw)
            s = s[s.sh_sil <= 0.5]
            mats = tables(s, strata(s))
            raw, g, cov = gap_from(mats)
            bd = boot(mats, rng)
            res[name] = dict(G=g, G_ci=ci(bd[:, 1]), ratio=g / raw, coverage=cov)
    # content distribution, for the write-up
    res["content_means"] = (w.groupby("language")[["sh_bilabial", "sh_labiodental", "sh_rounded",
                                                    "sh_compressed", "sh_open", "n_onsets",
                                                    "ap_range"]].mean().round(4).to_dict("index"))
    return res


def verdict(res):
    """Decision rule from PREREG_VISEME.md section 4 (primary estimand = G1)."""
    c = res["content"]
    pos = res["pos_control_en_lip"]["ci"][0] > 0
    if not pos:
        return "inconclusive: positive control failed (labels do not track what the judge sees)"
    if c["coverage"] < 0.7:
        return "inconclusive: under 70% of Japanese windows have an English match"
    if c["G_ci"][1] < 0.3 * c["G0"] or c["G_ci"][0] <= 0 <= c["G_ci"][1] and c["ratio"] < 0.3:
        return "content: phone-class content explains the gap"
    if c["G_ci"][0] > 0 and c["ratio"] >= 0.7:
        m = res["content_motion"]
        tail = ("motion explains the rest (Japanese lips move less for the same phones)"
                if m["G_ci"][0] <= 0 or m["ratio"] < 0.3 else
                "gap survives content and motion matching (judge-side)")
        return "not content: " + tail
    m = res["content_motion"]
    return (f"partial: content explains {1 - c['ratio']:.0%} of the gap; with lip motion added "
            f"{1 - m['ratio']:.0%} (G2 CI {m['G_ci'][0]:+.2f} to {m['G_ci'][1]:+.2f})")


def write_md(res, path, title):
    c, m = res["content"], res["content_motion"]
    f = lambda x: f"{x:+.2f}"
    lines = [f"# {title}", "",
             f"Windows (speech share >= 0.5): {res['n_windows']}. Clips: {res['n_clips']}. "
             f"Speakers: {res['n_speakers']}.", "",
             "| Estimand | Gap (SD, en minus ja) | 95% CI | Share of raw gap | Coverage |",
             "|---|---|---|---|---|",
             f"| G0 raw | {f(c['G0'])} | {f(c['G0_ci'][0])} to {f(c['G0_ci'][1])} | 1.00 | 1.00 |",
             f"| G1 matched on content | {f(c['G'])} | {f(c['G_ci'][0])} to {f(c['G_ci'][1])} | "
             f"{c['ratio']:.2f} | {c['coverage']:.2f} |",
             f"| G2 content + lip motion | {f(m['G'])} | {f(m['G_ci'][0])} to {f(m['G_ci'][1])} | "
             f"{m['ratio']:.2f} | {m['coverage']:.2f} |",
             f"| Neg. control (labels rolled) | {f(res['neg_control_rolled']['G'])} | "
             f"{f(res['neg_control_rolled']['G_ci'][0])} to {f(res['neg_control_rolled']['G_ci'][1])} | "
             f"{res['neg_control_rolled']['ratio']:.2f} | {res['neg_control_rolled']['coverage']:.2f} |",
             f"| Regression, content | {f(res['reg_content']['gap'])} | "
             f"{f(res['reg_content']['ci'][0])} to {f(res['reg_content']['ci'][1])} | | |",
             f"| Regression, content + motion | {f(res['reg_content_motion']['gap'])} | "
             f"{f(res['reg_content_motion']['ci'][0])} to {f(res['reg_content_motion']['ci'][1])} | | |",
             ""]
    for k in ("sens_u_as_rounded", "sens_f_as_rounded"):
        if k in res:
            s = res[k]
            lines.append(f"Sensitivity {k}: G1 {f(s['G'])} ({f(s['G_ci'][0])} to {f(s['G_ci'][1])}), "
                         f"share {s['ratio']:.2f}.")
    p = res["pos_control_en_lip"]
    lines += [f"Positive control (English, lip-contact minus other windows): {f(p['diff'])} SD "
              f"({f(p['ci'][0])} to {f(p['ci'][1])}).",
              "Aperture validity (lip contact minus open vowel, should be negative): " +
              "; ".join(f"{L} {v['aperture_lip_minus_open']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})"
                        for L, v in res["validity_aperture"].items()) + ".", "",
              f"**Verdict (pre-registered rule): {res['verdict']}**", ""]
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", choices=["content", "judge"])
    ap.add_argument("--results", default=os.environ.get("RESULTS", str(Path(__file__).parent / "results")))
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    out = Path(a.results)
    if a.fake:
        w, phones, stem = fake(a.fake, rng), None, f"viseme_match_fake_{a.fake}"
    else:
        w = load(out)
        pp = out / "viseme_phones.csv"
        phones = pd.read_csv(pp, dtype={"uid": str}) if pp.exists() else None
        stem = "viseme_match"
    res = analyse(w, rng, phones)
    res["verdict"] = verdict(res)
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res, out / f"{stem}.md", f"Viseme-matched window test{' (synthetic: ' + a.fake + ')' if a.fake else ''}")
    print((out / f"{stem}.md").read_text())


if __name__ == "__main__":
    main()
