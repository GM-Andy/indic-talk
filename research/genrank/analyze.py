"""Analysis of the generator-ranking experiment, exactly as preregistered in genrank/PREREG.md.

usage: python genrank/analyze.py OUT_DIR SCORES.csv [SCORES.csv ...]
SCORES: rows from audit/audit_judges.py and genrank/score_articsync.py (uid = <arm>__<face uid>).
Writes OUT_DIR/{validity.csv, arm_means.csv, pairs.csv, ranks.csv, gap_closed.csv, filter_pass.csv,
hypotheses.json}.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
GENS = ["w2l", "w2lgan", "muse", "ls"]
ARMS = ["real", "none"] + GENS
LANGS = ["en", "ja", "ko", "zh"]
MAIN = ["syncnet_v2", "stable_syncnet", "synchformer", "articsync_BiEncoder-1D"]
B, RNG = 10_000, np.random.default_rng(20261209)

d = pd.concat([pd.read_csv(f, dtype={"uid": str}) for f in sys.argv[2:]], ignore_index=True)
d = d[d.cond.isin(["shift", "os"]) & ~d.judge.isin(["timing", "track", "error"])]
d = d[(d.cond == "os") | (d["shift"].astype(float) == 0)]
d["judge"] = d.judge.str.replace(r"^lp_(?:mw_)?(EN|JA)_s(\d)(?:_mw)?$", r"lp_\1_s\2", regex=True)
d["arm"] = d.uid.str.split("__").str[0]
d["face"] = d.uid.str.split("__").str[1]
d["score"] = pd.to_numeric(d.score, errors="coerce")
JUDGES = sorted(d.judge.unique())
S = d[d.cond == "shift"].pivot_table(index=["judge", "lang", "face"], columns="arm", values="score")
O = d[d.cond == "os"].pivot_table(index=["judge", "lang", "face"], columns="arm", values="score")


def auc(pos, neg):
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# validity 1: real vs real with another speaker's audio, per judge and language
val = []
for j in JUDGES:
    for L in LANGS:
        try:
            a = auc(S.loc[(j, L)]["real"].to_numpy(), O.loc[(j, L)]["real"].to_numpy())
        except KeyError:
            a = np.nan
        val.append(dict(judge=j, lang=L, auc_real_vs_os=a, valid=bool(a >= 0.75)))
val = pd.DataFrame(val)
VALID = {(r.judge, r.lang) for r in val.itertuples() if r.valid}

# validity 2: generation yield and complete cases (a face counts only if every arm produced a clip)
made = d.groupby(["lang", "arm"]).face.nunique().unstack().reindex(columns=ARMS)
have = d.groupby("face").arm.nunique()
faces_ok = set(have[have == len(ARMS)].index)

# standardised scores: z against English real clips, per judge
Z = {}
for j in JUDGES:
    en = S.loc[(j, "en")]["real"].dropna()
    mu, sd = en.mean(), en.std()
    for L in LANGS:
        try:
            m = S.loc[(j, L)].reindex(columns=ARMS)
        except KeyError:
            continue
        m = m[m.index.isin(faces_ok)].dropna()
        Z[(j, L)] = ((m - mu) / sd)

# paired bootstrap: one set of face draws per language, shared by every judge and arm
fl = {L: sorted(set.intersection(*[set(Z[(j, L)].index) for j in JUDGES if (j, L) in Z])) for L in LANGS}
draws = {L: RNG.integers(0, len(fl[L]), (B, len(fl[L]))) for L in LANGS}
M, Mb = {}, {}                                           # point and bootstrap arm means [B, arms]
for (j, L), z in Z.items():
    x = z.reindex(fl[L]).to_numpy()
    M[(j, L)] = x.mean(0)
    Mb[(j, L)] = x[draws[L]].mean(1)
ai = {a: i for i, a in enumerate(ARMS)}
ci = lambda v: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
p2 = lambda v: min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))

rows = []
for (j, L), m in M.items():
    for a in ARMS:
        lo, hi = ci(Mb[(j, L)][:, ai[a]])
        rows.append(dict(judge=j, lang=L, arm=a, n=len(fl[L]), mean_z=m[ai[a]], lo=lo, hi=hi, valid=(j, L) in VALID))
pd.DataFrame(rows).to_csv(OUT / "arm_means.csv", index=False)

# validity 3: each generator above `none` in English for at least two main judges
v3 = {}
for g in GENS:
    v3[g] = sum(1 for j in MAIN if (j, "en") in Mb and ci(Mb[(j, "en")][:, ai[g]] - Mb[(j, "en")][:, ai["none"]])[0] > 0)

# pair differences and language interactions
delta = lambda j, L, g, h: (M[(j, L)][ai[g]] - M[(j, L)][ai[h]], Mb[(j, L)][:, ai[g]] - Mb[(j, L)][:, ai[h]])
prs = []
for j in JUDGES:
    if (j, "en") not in M:
        continue
    for g, h in itertools.combinations(GENS, 2):
        de, deb = delta(j, "en", g, h)
        for L in LANGS[1:]:
            if (j, L) not in M:
                continue
            dl, dlb = delta(j, L, g, h)
            ib = dlb - deb
            prs.append(dict(judge=j, lang=L, g=g, h=h, delta_en=de, delta_L=dl, delta_L_lo=ci(dlb)[0],
                            delta_L_hi=ci(dlb)[1], inter=dl - de, inter_lo=ci(ib)[0], inter_hi=ci(ib)[1], p=p2(ib),
                            flip=bool(np.sign(de) != np.sign(dl)),
                            sig_flip=bool(ci(deb)[0] > 0 and ci(dlb)[1] < 0 or ci(deb)[1] < 0 and ci(dlb)[0] > 0),
                            valid=(j, "en") in VALID and (j, L) in VALID))
prs = pd.DataFrame(prs)


def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i]); adj[i] = min(1.0, run)
    return adj


prs["p_holm"] = np.nan
for j, g in prs.groupby("judge"):
    prs.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
prs.to_csv(OUT / "pairs.csv", index=False)


# ranks: Kendall tau of the generator order against English, share of draws whose order differs
def tau(a, b):
    s = 0
    for i, k in itertools.combinations(range(len(a)), 2):
        s += np.sign(a[i] - a[k]) * np.sign(b[i] - b[k])
    return s / (len(a) * (len(a) - 1) / 2)


gi = [ai[g] for g in GENS]
rk = []
for j in JUDGES:
    if (j, "en") not in M:
        continue
    oe = np.argsort(-Mb[(j, "en")][:, gi], 1)
    for L in LANGS[1:]:
        if (j, L) not in M:
            continue
        ol = np.argsort(-Mb[(j, L)][:, gi], 1)
        rk.append(dict(judge=j, lang=L, order_en=" > ".join(np.array(GENS)[np.argsort(-M[(j, "en")][gi])]),
                       order_L=" > ".join(np.array(GENS)[np.argsort(-M[(j, L)][gi])]),
                       tau=tau(M[(j, "en")][gi], M[(j, L)][gi]), p_order_differs=float((oe != ol).any(1).mean()),
                       valid=(j, "en") in VALID and (j, L) in VALID))
pd.DataFrame(rk).to_csv(OUT / "ranks.csv", index=False)

# gap closed
gc = []
for (j, L), m in M.items():
    den = Mb[(j, L)][:, ai["real"]] - Mb[(j, L)][:, ai["none"]]
    for g in GENS:
        v = (Mb[(j, L)][:, ai[g]] - Mb[(j, L)][:, ai["none"]]) / den
        gc.append(dict(judge=j, lang=L, arm=g, gap_closed=(m[ai[g]] - m[ai["none"]]) / (m[ai["real"]] - m[ai["none"]]),
                       lo=ci(v)[0], hi=ci(v)[1]))
pd.DataFrame(gc).to_csv(OUT / "gap_closed.csv", index=False)

# filter pass rate at LSE-C >= 3.0 (raw SyncNet scores)
fp = []
for L in LANGS:
    try:
        raw = S.loc[("syncnet_v2", L)].reindex(columns=ARMS).reindex(fl[L])
    except KeyError:
        continue
    for a in ARMS:
        x = (raw[a].to_numpy() >= 3.0).astype(float)
        fp.append(dict(lang=L, arm=a, n=len(x), pass_rate=x.mean(), lo=ci(x[draws[L]].mean(1))[0],
                       hi=ci(x[draws[L]].mean(1))[1]))
pd.DataFrame(fp).to_csv(OUT / "filter_pass.csv", index=False)

# hypotheses
H = {"faces_per_lang": {L: len(fl[L]) for L in LANGS}, "made": made.fillna(0).astype(int).to_dict(),
     "validity3_judges_above_none": v3}
sn = prs[prs.judge == "syncnet_v2"]
H["H1"] = dict(tests=len(sn), min_p_holm=float(sn.p_holm.min()) if len(sn) else None,
               passing=sn[sn.p_holm < 0.05][["lang", "g", "h", "inter", "inter_lo", "inter_hi", "p_holm"]].to_dict("records"),
               supported=bool((sn.p_holm < 0.05).any()))


def compression(j, best):
    _, de = delta(j, "en", best, "none"); _, dj = delta(j, "ja", best, "none")
    return dj - de


best = GENS[int(np.argmax(M[("syncnet_v2", "en")][gi]))] if ("syncnet_v2", "en") in M else None
if best and ("syncnet_v2", "ja") in M:
    c = compression("syncnet_v2", best)
    H["H2"] = dict(best=best, estimate=float(np.mean(c)), upper95_one_sided=float(np.percentile(c, 95)),
                   supported=bool(np.percentile(c, 95) < 0))
cs = []
for k in range(3):
    e, jn = f"lp_EN_s{k}", f"lp_JA_s{k}"
    if all((x, L) in M for x in (e, jn) for L in ("en", "ja")):
        cs.append(compression(e, best) - compression(jn, best))
if cs:
    c = np.mean(cs, 0); pts = [float(np.mean(x)) for x in cs]
    H["H3"] = dict(best=best, seed_pairs=pts, estimate=float(c.mean()), upper95_one_sided=float(np.percentile(c, 95)),
                   supported=bool(np.percentile(c, 95) < 0 and all(x < 0 for x in pts)))
if all((x, L) in M for x in ("avh_base_en", "avh_base_ja") for L in ("en", "ja")):
    c = compression("avh_base_en", best) - compression("avh_base_ja", best)
    H["H3_avhubert"] = dict(estimate=float(c.mean()), lo=float(ci(c)[0]), hi=float(ci(c)[1]))
val.to_csv(OUT / "validity.csv", index=False)
json.dump(H, open(OUT / "hypotheses.json", "w"), indent=1, default=float)
print(json.dumps(H, indent=1, default=float))
