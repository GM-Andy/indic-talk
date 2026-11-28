"""Test the owner's problem statement judge by judge and dataset by dataset.

PS: "All judges show bias: they prefer (1) clips with more lip speed and (2) speech similar to their
training data."

Claim 1a (causal, TalkVid): paired speed edit r132 vs r100 (and r076 vs r100), same clip, shift 0.
Claim 1b (observational): within-language slope of in-sync score on log lip speed (TalkVid; MultiTalk
  SyncNet from results/replication/summary.md; VoxBlink2 has no lip speed yet).
Claim 2a (observational): en minus L gap of in-sync score for each non-English language, raw and
  adjusted for log lip speed (TalkVid), raw (VoxBlink2).
Claim 2b (causal, training-language swap): AV-HuBERT base en vs base ja, same architecture.
  Interaction = gap_L(en-trained) - gap_L(ja-trained); for L = ja it isolates training language.

Units: score / SD of English in-sync scores, per judge and dataset. Speaker is the unit: values are
averaged per speaker, speakers resampled within language (B=2000). p from the bootstrap SE (normal).
Holm correction across all tests of a claim family.
Run: python research/swarm/ps_matrix.py  -> research/swarm/ps_matrix.csv, prints a summary.
"""
import numpy as np, pandas as pd
from math import erf, sqrt

rng = np.random.default_rng(1)
B = 2000
P = lambda z: 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
rows = []

# ---------------- TalkVid
spk = pd.read_csv("hpc_next/results_hpc/judge_sample.csv").set_index("uid").speaker_id
j = pd.read_csv("hpc_next/results_hpc/judges.csv")
e = pd.read_csv("hpc_next/results_hpc/judges_extra.csv")
lip = j[(j.version == "r100") & (j.audio_shift == 0)].groupby("uid").lip_speed_mp.first()
tv = pd.concat([j[["uid", "version", "audio_shift", "judge", "score", "error"]],
                e[["uid", "version", "audio_shift", "judge", "score", "error"]]])
tv = tv[tv.error.isna() & tv.score.notna() & (tv.audio_shift == 0)]
tv = tv.groupby(["uid", "version", "judge"]).score.mean().reset_index()
tv["lang"] = tv.uid.str[:2]
tv["spk"] = tv.lang + "_" + tv.uid.map(spk).astype(str)
tv["lip"] = tv.uid.map(lip)
TV_JUDGES = sorted(tv.judge.unique())

# ---------------- VoxBlink2 split A
va = pd.read_csv("research/backlog/results/vb2_splitA_shards345/judges_vb2_shards345.csv")
va["score"] = pd.to_numeric(va.score, errors="coerce")
va = va[(va.pair == "true") & va.score.notna() & va.error.isna()][["uid", "lang", "judge", "score"]]
vb = pd.read_csv("research/backlog/results/vb2_splitA_shards345_extra/judges_extra_vb2_shards345.csv")
vb["score"] = pd.to_numeric(vb.score, errors="coerce")
vb = vb[(vb.version == "r100") & vb.score.notna() & vb.error.isna()]
vb["lang"] = vb.uid.str.split("_").str[1]
vb2 = pd.concat([va, vb[["uid", "lang", "judge", "score"]]]).groupby(["uid", "lang", "judge"]).score.mean().reset_index()
vb2["spk"] = vb2.lang + "_" + vb2.uid.str.split("_").str[2]


def boot_means(df, val):
    """Per-speaker means of `val`; returns dict lang -> (point mean, B bootstrap means)."""
    sp = df.groupby(["lang", "spk"])[val].mean().reset_index()
    out = {}
    for L, g in sp.groupby("lang"):
        v = g[val].to_numpy()
        idx = rng.integers(0, len(v), (B, len(v)))
        out[L] = (v.mean(), v[idx].mean(1), len(v))
    return out


def add(claim, judge, ds, contrast, est, bs, n, note=""):
    se = np.std(bs)
    rows.append(dict(claim=claim, judge=judge, dataset=ds, contrast=contrast, est=est,
                     lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=P(est / se) if se > 0 else 0.0,
                     n_spk=n, note=note))


def gaps(df, judge, ds, claim="2a_gap_raw"):
    d = df[df.judge == judge].copy()
    sd = d[d.lang == "en"].score.std()
    d["z"] = d.score / sd
    m = boot_means(d, "z")
    for L in m:
        if L == "en":
            continue
        add(claim, judge, ds, f"en-{L}", m["en"][0] - m[L][0], m["en"][1] - m[L][1], m[L][2])
    return m


for judge in TV_JUDGES:
    d = tv[tv.judge == judge]
    base = d[d.version == "r100"]
    sd = base[base.lang == "en"].score.std()
    # Claim 1a: speed edits, paired within clip
    for ver, fac in [("r132", 1.32), ("r076", 0.76)]:
        w = d[d.version.isin(["r100", ver])].pivot_table(index=["uid", "lang", "spk"], columns="version", values="score").dropna().reset_index()
        w["dz"] = (w[ver] - w["r100"]) / sd / np.log(fac)  # SD per log unit of speed
        m = boot_means(w, "dz")
        allv = w.groupby(["lang", "spk"]).dz.mean().to_numpy()
        idx = rng.integers(0, len(allv), (B, len(allv)))
        add("1a_speed_edit", judge, "TalkVid", f"{ver} all langs", allv.mean(), allv[idx].mean(1), len(allv))
        for L in m:
            add("1a_speed_edit_bylang", judge, "TalkVid", f"{ver} {L}", m[L][0], m[L][1], m[L][2])
    # Claim 1b: within-language slope on log lip speed (clip level, speakers resampled)
    b = base[base.lip > 0].copy()
    b["z"] = b.score / sd
    b["ll"] = np.log(b.lip)
    b["zc"] = b.z - b.groupby("lang").z.transform("mean")
    b["lc"] = b.ll - b.groupby("lang").ll.transform("mean")
    b["xy"], b["xx"] = b.zc * b.lc, b.lc ** 2
    sp = b.groupby("spk")[["xy", "xx"]].sum().to_numpy()
    idx = rng.integers(0, len(sp), (B, len(sp)))
    bs = sp[idx, 0].sum(1) / sp[idx, 1].sum(1)
    add("1b_lipspeed_slope", judge, "TalkVid", "within-language", sp[:, 0].sum() / sp[:, 1].sum(), bs, len(sp))
    # Claim 2a raw gaps and lip-adjusted gaps
    gaps(base, judge, "TalkVid")
    # adjusted: residualise z on log lip speed with slope fitted on English only, then gap
    en = b[b.lang == "en"]
    slope = np.polyfit(en.ll, en.z, 1)[0]
    b["zadj"] = b.z - slope * (b.ll - en.ll.mean())
    m = boot_means(b, "zadj")
    for L in m:
        if L != "en":
            add("2a_gap_lipadj", judge, "TalkVid", f"en-{L}", m["en"][0] - m[L][0], m["en"][1] - m[L][1], m[L][2],
                note=f"English-only slope {slope:.2f}")

for judge in sorted(vb2.judge.unique()):
    gaps(vb2, judge, "VoxBlink2-A")

# Claim 2b: training-language swap (AV-HuBERT base en vs base ja), interaction per language
for ds, df in [("TalkVid", tv[tv.version == "r100"]), ("VoxBlink2-A", vb2)]:
    w = df[df.judge.isin(["avh_base_en", "avh_base_ja"])].copy()
    for jn in ["avh_base_en", "avh_base_ja"]:
        sd = w[(w.judge == jn) & (w.lang == "en")].score.std()
        w.loc[w.judge == jn, "z"] = w.loc[w.judge == jn, "score"] / sd
    p = w.pivot_table(index=["uid", "lang", "spk"], columns="judge", values="z").dropna().reset_index()
    p["diff"] = p.avh_base_en - p.avh_base_ja  # en-trained minus ja-trained, same clip
    m = boot_means(p, "diff")
    for L in m:
        if L == "en":
            continue
        # interaction: (en - L under en-trained) - (en - L under ja-trained) = diff_en - diff_L
        add("2b_train_swap", "avh_base en vs ja", ds, f"en-{L}", m["en"][0] - m[L][0], m["en"][1] - m[L][1], m[L][2])
    if "ja" in m:
        for L in m:
            if L in ("en", "ja"):
                continue
            # does the ja-trained judge prefer ja over another non-English language more than the en-trained one?
            add("2b_train_swap", "avh_base en vs ja", ds, f"{L}-ja (own-language pull)", m[L][0] - m["ja"][0],
                m[L][1] - m["ja"][1], m["ja"][2])

R = pd.DataFrame(rows)
R["family"] = R.claim.str[:2]
for fam, g in R.groupby("family"):
    order = g.p.sort_values().index
    k = len(order)
    adj, run = {}, 0
    for i, ix in enumerate(order):
        run = max(run, min(1, (k - i) * g.p[ix]))
        adj[ix] = run
    R.loc[list(adj), "p_holm"] = pd.Series(adj)
R["sig"] = R.p_holm < 0.05
R.round(4).to_csv("research/swarm/ps_matrix.csv", index=False)
pd.set_option("display.width", 200)
for c, g in R.groupby("claim"):
    print(f"\n## {c}")
    print(g[["judge", "dataset", "contrast", "est", "lo", "hi", "p_holm", "sig", "n_spk"]].round(3).to_string(index=False))
