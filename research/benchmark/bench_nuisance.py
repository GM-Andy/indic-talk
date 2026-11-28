"""Section 4 of PLAN.md: stability under nuisances (frame rate, compression, blur, resolution, occlusion,
colour, audio edits). Threshold fixed at 1% FAR on the source's own clean (v_null) clips, then applied to
the edited clips, as a data pipeline would. Each source is compared only with its own v_null (processing
matched). Paired speaker bootstrap for the change in FRR.
Run: python research/benchmark/bench_nuisance.py -> out/nuisance.csv, out/nuisance_summary.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from bench_lib import *  # noqa
from bench_lib import _glob, _clean, _synch_core

OUT = os.path.join(os.path.dirname(__file__), "out"); os.makedirs(OUT, exist_ok=True)
B = int(os.environ.get("B", 500))
dm = design_meta()
tvm = tv604_meta()


def core(pat, meta):
    c = _glob(pat)
    c = _clean(_synch_core(c.assign(score=pd.to_numeric(c.score, errors="coerce"))))
    c = c.assign(kind=c.pair).drop(columns=["lang"], errors="ignore").join(meta, on="uid")
    return c[["uid", "lang", "spk", "judge", "cond", "kind", "score"]].dropna(subset=["spk"])


def extra(pats, meta, null_from=None):
    e = _clean(pd.concat([_glob(p) for p in pats]))
    e = e[pd.to_numeric(e.audio_shift, errors="coerce") == 0]
    e["kind"] = np.where(e.version.str.endswith("_swap"), "swap", "pos")
    e["cond"] = e.version.str.replace("_swap$", "", regex=True)
    e = e[e.cond.str.match(r"^[av]_")].join(meta, on="uid")
    return e[["uid", "lang", "spk", "judge", "cond", "kind", "score"]].dropna(subset=["spk"])


sources = {
    "talkvid_streams_core": core("bk-streams-s*/streams_*.csv", tvm),
    "talkvid_dose_core": core("rt-dose-core-[0-9]/streams_*.csv", tvm),
    "talkvid_materialised_extra": extra(["bk-extra-[av]*/judges_extra_*.csv", "bk-extra-swap/judges_extra_*.csv"], tvm),
    "voxblink2_dose_core": core("rt-vb2-dose-*/streams_*.csv", dm),
    "voxblink2_dose_extra": extra(["rt-vb2-extra-*/rt_vb2_extra_*.csv"], dm),
}
# TalkVid dose ladder for the extra judges has no v_null: borrow the materialised v_null (flagged in output)
te = extra(["rt-dose-extra-*/rt_dose_extra_*.csv"], tvm)
tn = sources["talkvid_materialised_extra"]
sources["talkvid_dose_extra*"] = pd.concat([te, tn[tn.cond == "v_null"]])


def frr_at(pos, t, spk):
    return pd.Series((pos < t).astype(float)).groupby(np.asarray(spk)).mean()


rows = []
rng = np.random.default_rng(0)
for src, d in sources.items():
    d = d.drop_duplicates(["uid", "judge", "cond", "kind"])
    for j, g in d.groupby("judge"):
        n0 = g[g.cond == "v_null"]
        p0, s0 = n0[n0.kind == "pos"], n0[n0.kind == "swap"]
        if len(p0) < 50 or len(s0) < 50:
            continue
        t = np.quantile(s0.score, 0.99)
        acc0 = p0.set_index("uid").score >= t
        spk_of = p0.set_index("uid").spk
        lang_of = p0.set_index("uid").lang
        for c, gc in g.groupby("cond"):
            pos, neg = gc[gc.kind == "pos"], gc[gc.kind == "swap"]
            if len(pos) < 50:
                continue
            a1 = (pos.set_index("uid").score >= t).reindex(acc0.index)
            ok = a1.notna()
            x0, x1 = (~acc0[ok]).astype(float), (~a1[ok].astype(bool)).astype(float)
            sp = spk_of[ok].to_numpy()
            dd = pd.DataFrame({"d": x1 - x0, "f0": x0, "f1": x1, "flip": ((x0 == 0) & (x1 == 1)).astype(float),
                               "spk": sp, "en": (lang_of[ok] == "en").to_numpy()})
            S = dd.groupby("spk").agg(d=("d", "mean"), f0=("f0", "mean"), f1=("f1", "mean"), flip=("flip", "mean"),
                                      en=("en", "first"))
            bs = S.d.to_numpy()[rng.integers(0, len(S), (B, len(S)))].mean(1)
            r = dict(source=src, judge=j, cond=c, n_pos=int(ok.sum()), n_neg=len(neg),
                     auc=auc(pos.score, neg.score), auc_null=auc(p0.score, s0.score),
                     frr_null=S.f0.mean(), frr=S.f1.mean(), d_frr=S.d.mean(),
                     d_frr_lo=np.percentile(bs, 2.5), d_frr_hi=np.percentile(bs, 97.5),
                     flip=S.flip.mean(), far=(neg.score >= t).mean() if len(neg) else np.nan,
                     d_frr_en=S[S.en].d.mean(), d_frr_nonen=S[~S.en].d.mean())
            rows.append(r)
N = pd.DataFrame(rows)
N.round(4).to_csv(os.path.join(OUT, "nuisance.csv"), index=False)

# summary per judge: mean change in FRR and AUC over moderate visual and audio edits
moderate_v = ["v_fps8", "v_fps12", "v_crf34", "v_crf40", "v_blur2", "v_res56", "v_res80", "v_occ50", "v_jitter4",
              "v_gray", "v_dark", "v_flip"]
moderate_a = ["a_snr10", "a_lp3400", "a_hp1000", "a_gain_m12", "a_voc8", "a_pitch_up4", "a_pitch_dn4"]
summ = []
for (src, j), g in N.groupby(["source", "judge"]):
    for fam, cl in [("visual", moderate_v), ("audio", moderate_a)]:
        h = g[g.cond.isin(cl)]
        if h.empty:
            continue
        summ.append(dict(source=src, judge=j, family=fam, n_conds=len(h), mean_d_frr=h.d_frr.mean(),
                         worst_d_frr=h.d_frr.max(), worst_cond=h.loc[h.d_frr.idxmax(), "cond"],
                         mean_d_auc=(h.auc - h.auc_null).mean(), mean_far=h.far.mean(),
                         mean_d_frr_en=h.d_frr_en.mean(), mean_d_frr_nonen=h.d_frr_nonen.mean()))
pd.DataFrame(summ).round(4).to_csv(os.path.join(OUT, "nuisance_summary.csv"), index=False)
print(pd.DataFrame(summ).round(3).to_string())
