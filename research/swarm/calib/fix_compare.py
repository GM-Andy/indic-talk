"""Calibrated-judge scoring of the fixes (clean clips only; these runs have no dose variants). Exploratory.
Same recipe as calib_analyse.py: Platt on English calibration speakers (in-sync vs one negative per clip),
then held-out in-sync Brier per language. Judges are compared on the same resampled speakers (paired
speaker bootstrap) for the ja-en (and ko-en) Brier gap.
  PJ set:  research/judge/results/tv577/combined_r100.csv (branch claude/project-thread-988974); score = z
           (raw for the official judges); negatives: official = same-language swap, PJ = one cohort clip.
  FT set:  results/course_ft_mt/eval_*.csv (branch claude/project-thread-kcymlm); calib==1 English fits
           Platt, calib==0 is held out (the fine-tune's own split); seeds averaged per speaker.
Run: python research/swarm/calib/fix_compare.py PJ_CSV FT_DIR OUT_PREFIX
"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from calib_analyse import platt, is_calib
from dose_analyse import auc

rng = np.random.default_rng(5)
B = 1000


def score_judge(g):
    """g: uid, lang, spk, pos (1/0), score, calib (bool). Returns held-out in-sync rows with p, brier."""
    c = g[g.calib & (g.lang == "en")]
    f = platt(c.score.to_numpy(), c.pos.astype(float).to_numpy())
    h = g[~g.calib].copy()
    h["p"] = f(h.score.to_numpy())
    h["brier"] = (h.p - h.pos) ** 2
    return h


def summarise(H, ref, langs=("ja", "ko", "hi", "zh")):
    """H: dict judge -> held-out rows (may include several seeds, column 'seed'). Speaker-level Brier."""
    S = {}
    for j, h in H.items():
        pos = h[h.pos == 1]
        S[j] = pos.groupby(["lang", "spk"]).brier.mean()       # averages seeds within speaker
    spk_by_lang = {L: sorted(set.intersection(*[set(s.loc[L].index) for s in S.values() if L in s.index.get_level_values(0)]))
                   for L in ("en",) + langs}
    idx = {L: rng.integers(0, len(spk_by_lang[L]), (B, len(spk_by_lang[L]))) for L in spk_by_lang}
    rows = []
    for j, s in S.items():
        h = H[j]
        for L in langs:
            if len(spk_by_lang[L]) < 5:
                continue
            a, e = s.loc[L].reindex(spk_by_lang[L]).to_numpy(), s.loc["en"].reindex(spk_by_lang["en"]).to_numpy()
            gap = a.mean() - e.mean()
            bs = a[idx[L]].mean(1) - e[idx["en"]].mean(1)
            r = dict(judge=j, lang=L, brier_en=e.mean(), brier_L=a.mean(), gap=gap,
                     lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     auc_L=auc(h[(h.lang == L) & (h.pos == 1)].score, h[(h.lang == L) & (h.pos == 0)].score),
                     auc_en=auc(h[(h.lang == "en") & (h.pos == 1)].score, h[(h.lang == "en") & (h.pos == 0)].score))
            if j != ref:
                ar, er = S[ref].loc[L].reindex(spk_by_lang[L]).to_numpy(), S[ref].loc["en"].reindex(spk_by_lang["en"]).to_numpy()
                d = (a[idx[L]].mean(1) - e[idx["en"]].mean(1)) - (ar[idx[L]].mean(1) - er[idx["en"]].mean(1))
                r.update(gap_minus_ref=gap - (ar.mean() - er.mean()), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5))
            rows.append(r)
    return pd.DataFrame(rows)


def pj_set(path):
    d = pd.read_csv(path)
    d["spk"] = d.lang + "_" + d.speaker_id.astype(str)
    d["pos"] = (d.version == "r100").astype(int)
    official = {"LSE-C_syncnet_v2", "stable_syncnet", "synchformer_ptrue"}
    d["score"] = np.where(d.judge.isin(official), d.raw, d.z)
    d = d.dropna(subset=["score"])
    d = pd.concat([d[d.pos == 1], d[d.pos == 0].drop_duplicates(["uid", "judge"])])   # one negative per clip
    d["calib"] = (d.lang == "en") & d.spk.map(is_calib)
    H = {}
    for j, g in d.groupby("judge"):
        H[j] = score_judge(g)
    H["pjG_P_3seeds"] = pd.concat([H.pop(f"pjG_P_s{s}") for s in range(3)])
    return summarise(H, ref="LSE-C_syncnet_v2")


def ft_set(folder):
    H = {}
    for f in sorted(glob.glob(os.path.join(folder, "eval_*.csv"))):
        name = os.path.basename(f)[5:-4]
        if "clip_conv" in name:
            continue
        g = pd.read_csv(f)
        g = g[g.cond.isin(["true", "swap"])].copy()
        g["spk"] = g.lang + "_" + g.speaker.astype(str)
        g["pos"] = (g.cond == "true").astype(int)
        g["calib"] = (g.calib == 1) & (g.lang == "en")
        g = g[(g.calib) | (g["calib"] == False)]
        hold = g.copy()
        hold.loc[(hold.lang != "en"), "calib"] = False
        # held-out = fine-tune's calib==0 half; non-English calib==1 rows are dropped
        raw = pd.read_csv(f)
        keep = raw.calib.to_numpy() == 0
        h = score_judge(pd.concat([hold[hold.calib], hold[~hold.calib & keep[hold.index]]]))
        key = "pretrained" if "pretrained" in name else ("ft_enja" if name.endswith("enja") else "ft_en")
        H.setdefault(key, []).append(h)
    H = {k: pd.concat(v) for k, v in H.items()}
    return summarise(H, ref="pretrained")


if __name__ == "__main__":
    pj, ft, out = sys.argv[1:4]
    pd.set_option("display.width", 220)
    P = pj_set(pj); P.round(4).to_csv(out + "_pj.csv", index=False)
    print("PJ set (TalkVid 604, held-out speakers by md5 half)\n", P[P.lang.isin(["ja", "ko"])].round(3).to_string(index=False))
    F = ft_set(ft); F.round(4).to_csv(out + "_ft.csv", index=False)
    print("Fine-tune set (TalkVid held-out half, seeds pooled)\n", F[F.lang.isin(["ja", "ko"])].round(3).to_string(index=False))
