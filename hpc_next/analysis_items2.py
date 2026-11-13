"""Step 8 items 8, 9 and 11, plus the five headline bullets.

Item 8 is the observational T4 model. It runs once with MediaPipe measures and,
from item 9, once more with FAN measures.
"""
import numpy as np
import pandas as pd

import analysis_core as core
from analysis_core import JUDGES, LANGS, md_table, mixed, gaps, z
import statsmodels.formula.api as smf
from scipy.stats import pearsonr
from statsmodels.stats.mediation import Mediation
from statsmodels.stats.multitest import multipletests


def item8(d, suffix="mp", title="## 8. T4 observational model and mediation"):
    out = [f"{title} ({suffix.upper()})", ""]
    obs = d[(d.version == "r100") & (d.judge == "syncnet_v2")].copy()
    lip, cou = f"lip_speed_{suffix}", f"coupling_{suffix}"
    obs = obs.dropna(subset=[c for c in ("z", lip, cou, "group", "speaker_id", "uid")
                             if c in obs])
    for c in (lip, cou, "dover", "face_size_rel", "bitrate", "fps", "syll_rate",
              "labial_share", "rounding_share"):
        if c in obs:
            obs[f"{c}_z"] = z(obs[c])
    controls = [f"{c}_z" for c in ("dover", "face_size_rel", "bitrate", "fps", "syll_rate",
                                   "labial_share", "rounding_share") if f"{c}_z" in obs]
    form = f"z ~ C(group) + {lip}_z + {cou}_z" + "".join(f" + {c}" for c in controls)
    if "gender" in obs:
        form += " + C(gender)"
    if len(obs) > 20:
        m = mixed(obs, form)
        ci = m.conf_int()
        rows = [dict(term=t, coef=float(m.params[t]), lo=float(ci.loc[t, 0]),
                     hi=float(ci.loc[t, 1]), p=float(m.pvalues.get(t, np.nan)))
                for t in m.params.index if t in ci.index and
                (t.startswith(lip) or t.startswith(cou) or "group" in str(t))]
        out += ["Mixed model at r = 1.0: z ~ language + lip speed + coupling + DOVER + "
                "face size + bitrate + fps + speech rate + viseme mix + gender:", "",
                md_table(pd.DataFrame(rows)), ""]
    mm = obs[obs.group.isin(["en", "ja"])].copy()
    mm["is_ja"] = (mm.group == "ja").astype(float)
    cov = " + ".join(controls + (["C(gender)"] if "gender" in mm else [])) or "1"
    acme = {}
    for med in (f"{lip}_z", f"{cou}_z"):
        sub = mm.dropna(subset=["z", med, "is_ja"])
        if len(sub) < 20:
            continue
        try:
            res = Mediation(smf.ols(f"z ~ is_ja + {med} + {cov}", sub),
                            smf.ols(f"{med} ~ is_ja + {cov}", sub),
                            exposure="is_ja", mediator=med).fit(n_rep=300,
                                                                method="bootstrap")
            tab = res.summary()
            acme[med] = float(tab.loc["ACME (average)", "Estimate"])
            out += [f"Mediation via {med} (statsmodels Mediation, 300 bootstrap reps; "
                    "exposure = Japanese vs English):", "", "```",
                    tab.round(4).to_string(), "```", ""]
        except Exception as e:
            out += [f"Mediation via {med} failed: {type(e).__name__}: {e}", ""]
    if acme.get(f"{lip}_z") is not None:
        rows = [dict(rho=rho, indirect_effect=core.rho_sim(mm, f"{lip}_z", cov, rho))
                for rho in (0, 0.1, 0.2, 0.3)]
        out += ["Sensitivity: indirect effect with a simulated mediator-outcome residual "
                "correlation rho. This is our simple simulation, not the exact Imai medsens "
                "algorithm:", "", md_table(pd.DataFrame(rows)), ""]
    return out


def item9(d):
    out = ["## 9. Measurement check: MediaPipe vs FAN", ""]
    rows = []
    for lang in LANGS:
        s = d[(d.version == "r100") & (d.group == lang)].dropna(
            subset=["lip_speed_mp", "lip_speed_fan"])
        if len(s) > 2:
            r, p = pearsonr(s.lip_speed_mp, s.lip_speed_fan)
            rows.append(dict(language=lang, n=len(s), pearson_r=r, p=p))
    out += ["Pearson correlation of the two lip-speed series at r = 1.0:", "",
            md_table(pd.DataFrame(rows)), ""]
    out += item8(d, "fan", "### 8b. T4 model with FAN measures")
    return out


def item11():
    out = ["## 11. Holm correction across H1 to H5", ""]
    keys = [("H1", "T1_main_syncnet_v2"), ("H2", "H2_af"),
            ("H3", "T2_main_syncnet_v2"), ("H4", "H4_diff"), ("H5", "H5_order")]
    tab = pd.DataFrame([dict(H=h, p=core.P.get(k, np.nan)) for h, k in keys])
    tab = tab.dropna(subset=["p"])
    if len(tab):
        tab["p_holm"] = multipletests(tab.p, method="holm")[1]
    out += [md_table(tab), "", "Primary judge for H1 to H3 is SyncNet v2, so H2 uses the "
                "SyncNet v2 AF p-value. H4 is the equal-slope interaction. H5 is the "
                "bootstrap ordering test from item 7.", ""]
    return out


def headline(j):
    """Five plain bullets, built only from numbers the items computed."""
    def af_line(judge):
        pt, lo, hi, p = core.AF.get((judge, "ja", "r132"), (np.nan,) * 4)
        return (f"AF {pt:.3f} (95% CI {lo:.3f} to {hi:.3f}, p = {p:.3g})"
                if np.isfinite(pt) else "AF not available")
    g = gaps(j)
    order = ", ".join(f"{k} {v:+.3f}" for k, v in zip(g.judge, g.en_ja_gap)) if len(g) else "n/a"
    p1 = core.P.get("T1_main_syncnet_v2", np.nan)
    p3 = core.P.get("T2_main_syncnet_v2", np.nan)
    p4 = core.P.get("H4_diff", np.nan)
    p5 = core.P.get("H5_order", np.nan)
    return [
        f"- **H1 (score rises with r):** SyncNet v2 mixed-model log lip-speed p = {p1:.3g}.",
        f"- **H2 (AF for Japanese > 0):** SyncNet v2 {af_line('syncnet_v2')}.",
        f"- **H3 (score rises with k):** SyncNet v2 mixed-model p = {p3:.3g}.",
        f"- **H4 (interventional = observational slope):** equal-slope interaction "
        f"p = {p4:.3g}.",
        f"- **H5 (gap order SyncNet >= Stable >= Synchformer):** gaps {order}; "
        f"ordering bootstrap p = {p5:.3g}.",
    ]
