"""Speed and amplitude ladders for the 8 extra judges (20_more_judges output: uid,version,audio_shift,judge,score).
Same contrasts as ladder_analyse.py; discrimination = AUC of shift 0 vs shifts +-5 frames at each version.
Run: python research/swarm/ladder_extra.py CSV... > research/swarm/ladder_extra.out
"""
import sys
import numpy as np, pandas as pd
rng = np.random.default_rng(7); B = 2000
d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in sys.argv[1:]])
d["score"] = pd.to_numeric(d.score, errors="coerce"); d = d[d.error.isna() & d.score.notna()]
d["audio_shift"] = pd.to_numeric(d.audio_shift, errors="coerce")
spk = pd.read_csv("hpc_next/results_hpc/judge_sample.csv").set_index("uid").speaker_id
d["lang"] = d.uid.str[:2]; d["spk"] = d.lang + "_" + d.uid.map(spk).astype(str)

def auc(p, n):
    r = pd.Series(np.r_[p, n]).rank().to_numpy()
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))

def ci(s):
    s = np.asarray(pd.Series(s).dropna()); bs = s[rng.integers(0, len(s), (B, len(s)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f"{s.mean():+.2f} [{lo:+.2f},{hi:+.2f}]"

R = {"r076": .76, "r087": .87, "r099": .99, "r101": 1.01, "r115": 1.15, "r132": 1.32}
for j, g in d.groupby("judge"):
    p0 = g[g.audio_shift == 0]
    sd = p0[(p0.version == "r100") & (p0.lang == "en")].score.std()
    P = p0.pivot_table(index="spk", columns="version", values="score", aggfunc="mean") / sd
    lang = P.index.str[:2]
    out = [j]
    for name, c in [("r076-r099", P.r076 - P.r099), ("r087-r099", P.r087 - P.r099), ("r132-r101", P.r132 - P.r101),
                    ("r101-r099", P.r101 - P.r099), ("proc(r099/101-r100)", (P.r099 + P.r101) / 2 - P.r100),
                    ("k200-k1null", P.k200 - P.k1null)]:
        out.append(f"  {name:20s} all {ci(c)} | en {ci(c[lang=='en'])} | ja {ci(c[lang=='ja'])}")
    a = []
    for v in ["r076", "r100", "r132", "k1null", "k200"]:
        gv = g[g.version == v]
        a.append(f"{v} {auc(gv[gv.audio_shift==0].score, gv[gv.audio_shift.abs()==5].score):.3f}")
    out.append("  AUC shift0 vs +-5: " + ", ".join(a))
    print("\n".join(out))
