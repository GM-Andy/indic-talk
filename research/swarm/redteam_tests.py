"""Red-team tests of the problem statement on existing TalkVid scores (CPU only, no new data).

Inputs (all committed): results/hpcq_collect6/swap-neg-tv/swap_negatives.csv (pos + same-language
and cross-language swapped audio, same video), hpc_next/results_hpc/judges.csv (lip speed, speed edits).
Unit of analysis: speaker. Speaker-clustered bootstrap, thresholds re-estimated in every resample.
Run: python research/swarm/redteam_tests.py > research/swarm/redteam_tests.out
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(0)
B = 1000
LANGS = ["en", "hi", "ja", "ko", "zh"]
JUDGES = ["syncnet_v2", "stable_syncnet", "synchformer"]

s = pd.read_csv("results/hpcq_collect6/swap-neg-tv/swap_negatives.csv")
s = s[s.error.isna() & s.score.notna()].copy()
s["spk"] = s.lang + "_" + s.speaker_id.astype(str)
j = pd.read_csv("hpc_next/results_hpc/judges.csv")
ls = (j[(j.version == "r100") & (j.audio_shift == 0)].groupby("uid").lip_speed_mp.first())
s["lip"] = s.uid.map(ls)


def spk_boot(df):
    """Yield bootstrap resamples of df, resampling speakers within language."""
    groups = {L: {k: g for k, g in df[df.lang == L].groupby("spk")} for L in LANGS}
    keys = {L: list(groups[L]) for L in LANGS}
    for _ in range(B):
        parts = []
        for L in LANGS:
            pick = rng.choice(len(keys[L]), len(keys[L]))
            parts += [groups[L][keys[L][i]] for i in pick]
        yield pd.concat(parts, ignore_index=True)


def ci(x):
    x = np.asarray(x)
    return f"[{np.nanpercentile(x, 2.5):+.3f}, {np.nanpercentile(x, 97.5):+.3f}]"


def stats(df, judge, fa=0.01):
    d = df[df.judge == judge]
    pos, neg = d[d.pair == "pos"], d[d.pair == "same"]
    en_pos_sd = pos[pos.lang == "en"].score.std()
    thr_en = np.quantile(neg[neg.lang == "en"].score, 1 - fa)
    out = {}
    for L in LANGS:
        pL, nL = pos[pos.lang == L].score, neg[neg.lang == L].score
        thr_own = np.quantile(nL, 1 - fa)
        out[L] = dict(
            gap_pos=(pos[pos.lang == "en"].score.mean() - pL.mean()) / en_pos_sd,
            gap_neg=(neg[neg.lang == "en"].score.mean() - nL.mean()) / en_pos_sd,
            frr_en_thr=(pL < thr_en).mean(),
            fa_en_thr=(nL >= thr_en).mean(),
            frr_own_thr=(pL < thr_own).mean(),
            pass3=(pL >= 3).mean() if judge == "syncnet_v2" else np.nan,
            fa3=(nL >= 3).mean() if judge == "syncnet_v2" else np.nan,
        )
    return out


def per_clip_margin(df, judge):
    """z-score of the in-sync score against the same video's own swapped-audio scores."""
    d = df[df.judge == judge]
    neg = d[d.pair == "same"].groupby("uid").score.agg(["mean", "std"])
    pos = d[d.pair == "pos"].set_index("uid")
    m = pos.join(neg, how="inner")
    m["z"] = (m.score - m["mean"]) / m["std"].clip(lower=1e-6)
    m["norm"] = m.score - m["mean"]
    return m


print("# Red-team tests, TalkVid swap set (same video, swapped audio). Speaker bootstrap B=%d\n" % B)
print("speakers:", s[s.pair == "pos"].groupby("lang").spk.nunique().to_dict())
print("clips:", s[s.pair == "pos"].groupby("lang").uid.nunique().to_dict(), "\n")

for judge in JUDGES:
    point = stats(s, judge)
    boots = [stats(b, judge) for b in spk_boot(s)]
    print(f"## {judge}")
    print("lang | gap_pos SD | gap_neg SD | FRR@en1%FA | FA@en-thr | FRR@own1%FA | pass LSE-C>=3 | FA LSE-C>=3")
    for L in LANGS:
        p = point[L]
        def c(k):
            return ci([b[L][k] for b in boots])
        def cd(k):  # difference vs English
            return ci([b[L][k] - b["en"][k] for b in boots])
        print(f"{L} | {p['gap_pos']:+.2f} {c('gap_pos')} | {p['gap_neg']:+.2f} {c('gap_neg')} | "
              f"{p['frr_en_thr']:.3f} d={p['frr_en_thr']-point['en']['frr_en_thr']:+.3f} {cd('frr_en_thr')} | "
              f"{p['fa_en_thr']:.3f} | {p['frr_own_thr']:.3f} d={p['frr_own_thr']-point['en']['frr_own_thr']:+.3f} {cd('frr_own_thr')} | "
              f"{p['pass3']:.3f} | {p['fa3']:.3f}")
    print()

# Articulation, language-free: within-language effect of lip speed on in-sync score and on swapped score
print("## Articulation within language (SyncNet v2, StableSyncNet): slope of score (English SD) on log lip speed")
for judge in ["syncnet_v2", "stable_syncnet"]:
    d = s[(s.judge == judge) & s.lip.notna() & (s.lip > 0)].copy()
    sd = d[(d.pair == "pos") & (d.lang == "en")].score.std()
    d["z"] = d.score / sd
    d["ll"] = np.log(d.lip)

    def slopes(df):
        res = {}
        for pair in ["pos", "same"]:
            x = df[df.pair == pair]
            # demean within language (language fixed effect)
            xz = x.z - x.groupby("lang").z.transform("mean")
            xl = x.ll - x.groupby("lang").ll.transform("mean")
            res[pair] = (xz * xl).sum() / (xl ** 2).sum()
        en = df[(df.pair == "pos") & (df.lang == "en")]
        res["en_pos"] = np.polyfit(en.ll, en.z, 1)[0]
        return res
    pt = slopes(d)
    bs = [slopes(b) for b in spk_boot(d)]
    for k in pt:
        print(f"{judge} {k}: {pt[k]:+.2f} {ci([b[k] for b in bs])}")
print()

# Does language survive once lip speed is held fixed? Language gap in pos score, adjusting for log lip speed
print("## Language gap after adjusting for lip speed (pos, English SD; OLS with language dummies + log lip)")
for judge in ["syncnet_v2", "stable_syncnet"]:
    d = s[(s.judge == judge) & (s.pair == "pos") & s.lip.notna() & (s.lip > 0)].copy()
    sd = d[d.lang == "en"].score.std()

    def adj(df):
        X = np.column_stack([np.ones(len(df)), np.log(df.lip)] + [(df.lang == L).astype(float) for L in LANGS[1:]])
        beta = np.linalg.lstsq(X, df.score / sd, rcond=None)[0]
        raw = {L: (df[df.lang == "en"].score.mean() - df[df.lang == L].score.mean()) / sd for L in LANGS[1:]}
        return {L: (raw[L], -beta[2 + i]) for i, L in enumerate(LANGS[1:])}
    pt = adj(d)
    bs = [adj(b) for b in spk_boot(d)]
    for L in LANGS[1:]:
        print(f"{judge} en-{L}: raw {pt[L][0]:+.2f} {ci([b[L][0] for b in bs])}  adjusted {pt[L][1]:+.2f} {ci([b[L][1] for b in bs])}")
print()

# Low-articulation tercile within English (English cut points): FRR at LSE-C >= 3 and at en 1% FA
print("## Lip-speed terciles (English cut points), SyncNet v2 pass rates by tercile and language")
d = s[(s.judge == "syncnet_v2") & s.lip.notna()]
pos = d[d.pair == "pos"].copy()
cuts = np.quantile(pos[pos.lang == "en"].lip, [1 / 3, 2 / 3])
pos["band"] = np.digitize(pos.lip, cuts)
thr = np.quantile(d[(d.pair == "same") & (d.lang == "en")].score, 0.99)
tab = pos.groupby(["lang", "band"]).agg(n=("score", "size"), pass3=("score", lambda x: (x >= 3).mean()),
                                         pass_1fa=("score", lambda x: (x >= thr).mean()))
print(f"English lip-speed cut points {cuts.round(3)}, en 1% FA threshold {thr:.2f}")
print(tab.round(3).to_string())
print()

# Per-clip normalisation against own swapped audio: does the language gap vanish?
print("## Per-clip margin: in-sync score minus the same video's swapped-audio mean (English SD of margin)")
for judge in JUDGES:
    m = per_clip_margin(s, judge)
    sd_raw = m[m.lang == "en"].score.std()
    sd_n = m[m.lang == "en"].norm.std()
    row = []
    for L in LANGS[1:]:
        row.append(f"en-{L} raw {(m[m.lang=='en'].score.mean()-m[m.lang==L].score.mean())/sd_raw:+.2f} "
                   f"margin {(m[m.lang=='en'].norm.mean()-m[m.lang==L].norm.mean())/sd_n:+.2f}")
    print(judge, "|", "; ".join(row))
