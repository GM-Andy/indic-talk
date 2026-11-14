"""Step 8 items 1 to 7: baseline, T1, AF, offsets, T2, H4, H5.

Each function returns a list of markdown lines. Numbers only, no conclusions.
"""
import numpy as np
import pandas as pd

import analysis_core as core
from analysis_core import JUDGES, LANGS, md_table, mixed, frr, af_point, boot_af, dose, gaps
import statsmodels.formula.api as smf


def item1(j, meta):
    out = ["## 1. Baseline replication", ""]
    m = meta.copy()
    m["rule_rej"] = (pd.to_numeric(m["LSE-C"], errors="coerce") < 3) | \
                    (pd.to_numeric(m["offset"], errors="coerce").abs() > 6)
    rows = []
    for lang in LANGS:
        s = m[m.group == lang]
        if len(s):
            rows.append(dict(language=lang, n=len(s),
                             rejected_column=float(s.rejected.astype(str).str.lower()
                                                   .isin(["true", "1"]).mean()),
                             latentsync_rule=float(s.rule_rej.mean()),
                             LSE_C_table=float(pd.to_numeric(s["LSE-C"], errors="coerce").mean())))
    out += ["Clip table, LatentSync rule (LSE-C >= 3 and |offset| <= 6):", "",
            md_table(pd.DataFrame(rows)), ""]
    raw = j[(j.version == "r100") & (j.audio_shift == 0)]
    rows = []
    for judge in JUDGES:
        en0 = raw[(raw.judge == judge) & (raw.group == "en")].score
        tau = float(np.nanquantile(en0, 0.10)) if len(en0) > 3 else np.nan
        for lang in LANGS:
            s = raw[(raw.judge == judge) & (raw.group == lang)].score
            if len(s):
                rows.append(dict(judge=judge, language=lang, n=len(s), mean_score=s.mean(),
                                 reject_rate=float((s < tau).mean()),
                                 threshold_90pct_en=tau))
    out += ["Judges at r = 1.0, shift 0. Threshold = 10th percentile of English null clips "
            "(so 90% of English passes); below the threshold counts as rejected:", "",
            md_table(pd.DataFrame(rows)), ""]
    sn = raw[raw.judge == "syncnet_v2"].merge(meta[["uid", "LSE-C"]].drop_duplicates("uid"),
                                             on="uid", how="left")
    if len(sn) and "LSE-C" in sn:
        out += [f"SyncNet v2 re-run minus the table LSE-C: mean difference "
                f"{np.nanmean(sn.score - pd.to_numeric(sn['LSE-C'], errors='coerce')):.3f} "
                f"(n = {len(sn)}).", ""]
    return out


def item2(j):
    out = ["## 2. T1 dose-response (H1)", ""]
    tab, mods = dose(j, "T1")
    out += [md_table(tab), ""]
    rows = []
    for judge, m in mods.items():
        ci = m.conf_int()
        rows.append(dict(judge=judge, coef=float(m.params.get("log_lip", np.nan)),
                         lo=float(ci.loc["log_lip", 0]) if "log_lip" in ci.index else np.nan,
                         hi=float(ci.loc["log_lip", 1]) if "log_lip" in ci.index else np.nan,
                         p=float(m.pvalues.get("log_lip", np.nan))))
    out += ["Mixed model: z(score) ~ log_lip * language, (1|speaker) + (1|clip). "
            "A positive log_lip coefficient means faster lips score higher:", "",
            md_table(pd.DataFrame(rows)), ""]
    return out


def item3(j):
    out = ["## 3. Attributable fraction (H2)", ""]
    rows = []
    for judge in JUDGES:
        for label, lang, fast in (("ja sped up r=1.32", "ja", "r132"),
                                  ("en slowed r=0.76", "en", "r076")):
            pt, tau = af_point(j, judge, lang, fast)
            med, lo, hi, p = boot_af(j, judge, lang, fast)
            rows.append(dict(judge=judge, contrast=label, threshold=tau, AF=pt,
                             boot_median=med, CI_low=lo, CI_high=hi, p=p))
    out += ["AF = (FRR_lang,null - FRR_lang,fast) / (FRR_ja,null - FRR_en,null). "
            "Speaker-cluster bootstrap, 2,000 reps. The second row is the mirror control: "
            "slowing English should give a negative AF:", "",
            md_table(pd.DataFrame(rows)), ""]
    # The pre-registered deployed rule for SyncNet, for comparison with its own threshold.
    def dfr(lang, ver):
        s = j[(j.group == lang) & (j.version == ver) & (j.judge == "syncnet_v2")]
        if not len(s):
            return np.nan
        return float(((s.score < 3) | ((s.pred_offset + s.audio_shift).abs() > 6)).mean())
    den = dfr("ja", "r1null") - dfr("en", "r1null")
    if np.isfinite(den) and den != 0:
        afd = (dfr("ja", "r1null") - dfr("ja", "r132")) / den
        out += [f"SyncNet v2 under the deployed LatentSync rule (LSE-C >= 3 and "
                f"|offset| <= 6): AF = {afd:.3f} (FRR ja null {dfr('ja', 'r1null'):.3f}, "
                f"ja r=1.32 {dfr('ja', 'r132'):.3f}, en null {dfr('en', 'r1null'):.3f}). "
                "Point estimate only, no CI.", ""]
    pt, lo, hi, p = core.AF.get(("syncnet_v2", "ja", "r132"), (np.nan,) * 4)
    core.P["H2_af"] = p
    return out


def item4(j):
    out = ["## 4. Offset accuracy (|predicted - true| <= 1 frame)", ""]
    d = j.copy()
    d["hit"] = (d.pred_offset + d.audio_shift).abs() <= 1
    rows = []
    for judge in JUDGES:
        for lang in LANGS:
            for v in ("r1null", "r132", "r076"):
                s = d[(d.judge == judge) & (d.group == lang) & (d.version == v)]
                if len(s):
                    rows.append(dict(judge=judge, language=lang, version=v, n=len(s),
                                     accuracy=float(s.hit.mean())))
    out += [md_table(pd.DataFrame(rows)), ""]
    return out


def item5(j):
    out = ["## 5. T2 visual motion scaling (H3)", ""]
    tab, mods = dose(j, "T2")
    out += [md_table(tab), ""]
    rows = []
    for judge, m in mods.items():
        ci = m.conf_int()
        rows.append(dict(judge=judge, coef=float(m.params.get("log_lip", np.nan)),
                         lo=float(ci.loc["log_lip", 0]) if "log_lip" in ci.index else np.nan,
                         hi=float(ci.loc["log_lip", 1]) if "log_lip" in ci.index else np.nan,
                         p=float(m.pvalues.get("log_lip", np.nan))))
    out += ["Mixed model on the k versions, same form as item 2:", "",
            md_table(pd.DataFrame(rows)), ""]
    rows = []
    for judge in JUDGES:
        en0 = j[(j.group == "en") & (j.version == "k1null") & (j.judge == judge)].score
        if len(en0) < 3:
            continue
        tau = float(np.nanquantile(en0, 0.10))
        a, b = frr(j, "ja", "k1null", judge, tau), frr(j, "ja", "k140", judge, tau)
        c = frr(j, "en", "k1null", judge, tau)
        rows.append(dict(judge=judge, threshold=tau,
                         AF_k140=(a - b) / (a - c) if a != c else np.nan))
    out += ["Attributable fraction for k = 1.4 (audio untouched):", "",
            md_table(pd.DataFrame(rows)), ""]
    return out


def item6(d):
    out = ["## 6. H4: interventional vs observational slope", ""]
    rows = []
    for judge in JUDGES:
        it = d[(d.kind == "T1") & (~d.is_null) & (d.judge == judge)].dropna(
            subset=["z", "log_lip"])
        ob = d[(d.version == "r100") & (d.judge == judge)].dropna(subset=["z", "log_lip"])
        if len(it) < 20 or len(ob) < 8:
            continue
        sd = it.log_lip.std()
        mi = smf.ols("z ~ log_lip", it).fit()
        mo = smf.ols("z ~ log_lip", ob).fit()
        ci_i, ci_o = mi.conf_int().loc["log_lip"], mo.conf_int().loc["log_lip"]
        rows.append(dict(judge=judge, iv_slope=float(mi.params["log_lip"] * sd),
                         iv_lo=float(ci_i[0] * sd), iv_hi=float(ci_i[1] * sd),
                         obs_slope=float(mo.params["log_lip"] * sd),
                         obs_lo=float(ci_o[0] * sd), obs_hi=float(ci_o[1] * sd),
                         n_intervention=len(it), n_cross_section=len(ob)))
    out += ["Slopes per SD of log lip speed, with 95% CIs (plain OLS, not clustered):", "",
            md_table(pd.DataFrame(rows)), ""]
    pool = []
    for judge in JUDGES:
        it = d[(d.kind == "T1") & (~d.is_null) & (d.judge == judge)].dropna(
            subset=["z", "log_lip"])
        ob = d[(d.version == "r100") & (d.judge == judge)].dropna(subset=["z", "log_lip"])
        if len(it) >= 20 and len(ob) >= 8:
            pool.append(it.assign(src=1)[["uid", "speaker_id", "z", "log_lip", "src"]])
            pool.append(ob.assign(src=0)[["uid", "speaker_id", "z", "log_lip", "src"]])
    if pool:
        p = pd.concat(pool)
        m = smf.ols("z ~ log_lip * src", p).fit(cov_type="cluster",
                                                cov_kwds={"groups": p.speaker_id})
        core.P["H4_diff"] = float(m.pvalues.get("log_lip:src", np.nan))
        out += [f"Direct test of equal slopes (z ~ log_lip * source, speaker-clustered): "
                f"interaction p = {core.P['H4_diff']:.3g}.", ""]
    return out


def item7(d):
    out = ["## 7. H5: Japanese minus English gap by judge", ""]
    tab = gaps(d)
    out += [md_table(tab), ""]
    core.P["H5_order"] = core.boot_order(d)
    out += [f"Ordering test (bootstrap p that SyncNet >= Stable >= Synchformer): "
            f"{core.P['H5_order']:.3g}.", ""]
    return out
