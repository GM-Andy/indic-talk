"""Audit-compliant analysis for FactorSync & baselines.

Supports:
  --permute_labels : dry run with within-dataset permuted language labels (Audit item 12).
Computes:
  - Calibration Excess (C1): FR(fixed clean 1% FA cutoff) - FR(dose own 1% FA cutoff), vs v_null sham & forehead control.
  - Hard-Shift AUC (+-3f, +-5f) and 20-Donor Swap AUC.
  - C2 Clean Familiarity Crossover: train-lang x test-lang diagonal advantage.
  - C5 Fix Comparison: 5-seed mean, all 5 individual seeds, stratified two-level bootstrap (seeds x speakers, 2000 draws),
    and paired arm differences (`contrasts_ci.csv`).
  - C6 Selective Abstention: per-language FRR and FAR among decided clips at 90% and 85% coverage.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

METRICS_CI = ("frr_1fa", "gap_sd", "calib_excess", "auc_swp", "auc_sh5")
HIGHER_BETTER = {"auc_swp", "auc_sh3", "auc_sh5"}


def _fast_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    n_p = len(pos)
    n_n = len(neg)
    if n_p == 0 or n_n == 0:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]), method="average")
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) * 0.5) / (n_p * n_n))


def _calib_stats(df: pd.DataFrame, score_col: str = "conf_local"):
    cal_pos = df[(df.calib == "1") & (df.pair == "pos") & (df.cond == "v_null")][score_col].values.astype(float)
    cal_swp = df[(df.calib == "1") & (df.pair == "swap") & (df.cond == "v_null")][score_col].values.astype(float)
    cal_pos = cal_pos[np.isfinite(cal_pos)]
    cal_swp = cal_swp[np.isfinite(cal_swp)]
    tau_1fa = float(np.quantile(cal_swp, 0.99)) if len(cal_swp) else np.nan
    tau_10fr = float(np.quantile(cal_pos, 0.10)) if len(cal_pos) else np.nan
    en_mu = float(np.mean(cal_pos)) if len(cal_pos) else np.nan
    en_sd = float(np.std(cal_pos) + 1e-8) if len(cal_pos) else 1.0
    return {"tau_1fa": tau_1fa, "tau_10fr": tau_10fr, "en_mu": en_mu, "en_sd": en_sd, "n_cal_swp": len(cal_swp)}


def eval_single_judge_df(df: pd.DataFrame, score_col: str = "conf_local", shift_col: str = "conf_loc2"):
    ev = df[df.calib == "0"].copy()
    for c in (score_col, shift_col, "ev_score", "coherence", "pred_offset"):
        if c in ev.columns:
            ev[c] = pd.to_numeric(ev[c], errors="coerce")
    df_num = df.copy()
    df_num[score_col] = pd.to_numeric(df_num[score_col], errors="coerce")
    cal = _calib_stats(df_num, score_col=score_col)
    tau = cal["tau_1fa"]
    tau10 = cal["tau_10fr"]
    en_mu, en_sd = cal["en_mu"], cal["en_sd"]

    rows = []
    for cond, g_cond in ev.groupby("cond"):
        en_swp_dose = g_cond[(g_cond.lang == "en") & (g_cond.pair == "swap")][score_col].dropna().values
        tau_dose = float(np.quantile(en_swp_dose, 0.99)) if len(en_swp_dose) else np.nan

        for lang, g in g_cond.groupby("lang"):
            pos = g[g.pair == "pos"][score_col].dropna().values
            pos_loc2 = g[g.pair == "pos"][shift_col].dropna().values
            swp = g[g.pair == "swap"][score_col].dropna().values
            sh3 = g[g.pair.isin(["shift_-3", "shift_3"])][shift_col].dropna().values
            sh5 = g[g.pair.isin(["shift_-5", "shift_5"])][shift_col].dropna().values

            frr_1fa = float(np.mean(pos < tau)) if len(pos) and np.isfinite(tau) else np.nan
            frr_dose_own = float(np.mean(pos < tau_dose)) if len(pos) and np.isfinite(tau_dose) else np.nan
            calib_excess = frr_1fa - frr_dose_own if np.isfinite(frr_dose_own) and np.isfinite(frr_1fa) else np.nan
            frr_10en = float(np.mean(pos < tau10)) if len(pos) and np.isfinite(tau10) else np.nan
            far_swp = float(np.mean(swp >= tau)) if len(swp) and np.isfinite(tau) else np.nan
            gap_sd = float((en_mu - np.mean(pos)) / en_sd) if len(pos) and np.isfinite(en_mu) else np.nan
            auc_swp = _fast_auc(pos, swp)
            auc_sh3 = _fast_auc(pos_loc2, sh3)
            auc_sh5 = _fast_auc(pos_loc2, sh5)
            rows.append(
                {
                    "cond": cond,
                    "lang": lang,
                    "n_pos": len(pos),
                    "n_swp": len(swp),
                    "frr_1fa": frr_1fa,
                    "frr_dose_own": frr_dose_own,
                    "calib_excess": calib_excess,
                    "frr_10en": frr_10en,
                    "far_swp": far_swp,
                    "gap_sd": gap_sd,
                    "auc_swp": auc_swp,
                    "auc_sh3": auc_sh3,
                    "auc_sh5": auc_sh5,
                }
            )
    return pd.DataFrame(rows), cal


def risk_coverage_analysis(df: pd.DataFrame, score_col: str = "conf_local", ev_col: str = "ev_score", coverages=(0.90, 0.85)):
    df_num = df.copy()
    for c in (score_col, ev_col):
        df_num[c] = pd.to_numeric(df_num[c], errors="coerce")
    ev = df_num[df_num.calib == "0"]
    cal = _calib_stats(df_num, score_col=score_col)
    tau = cal["tau_1fa"]

    cal_en_pos = df_num[(df_num.calib == "1") & (df_num.pair == "pos") & (df_num.cond == "v_null")][ev_col].dropna().values
    out = []
    for cond, g_cond in ev.groupby("cond"):
        for cov in coverages:
            ev_thr = float(np.quantile(cal_en_pos, 1.0 - cov)) if len(cal_en_pos) else -1e9
            for lang, g in g_cond.groupby("lang"):
                pos = g[g.pair == "pos"].dropna(subset=[score_col, ev_col])
                swp = g[g.pair == "swap"].dropna(subset=[score_col, ev_col])
                dec_pos = pos[pos[ev_col] >= ev_thr]
                dec_swp = swp[swp[ev_col] >= ev_thr]
                abstain_rate = 1.0 - (len(dec_pos) / max(1, len(pos)))
                frr_dec = float(np.mean(dec_pos[score_col].values < tau)) if len(dec_pos) and np.isfinite(tau) else np.nan
                far_dec = float(np.mean(dec_swp[score_col].values >= tau)) if len(dec_swp) and np.isfinite(tau) else np.nan
                frr_all = float(np.mean(pos[score_col].values < tau)) if len(pos) and np.isfinite(tau) else np.nan
                out.append(
                    {
                        "cond": cond,
                        "cov_target": cov,
                        "lang": lang,
                        "n_pos": len(pos),
                        "abstain_rate": abstain_rate,
                        "actual_cov": 1.0 - abstain_rate,
                        "frr_all": frr_all,
                        "frr_decided": frr_dec,
                        "far_decided": far_dec,
                    }
                )
    return pd.DataFrame(out)


def _index_judge_arrays(df: pd.DataFrame, strata: dict, score_col: str = "conf_local", shift_col: str = "conf_loc2"):
    """Pre-extract compact per-speaker numpy arrays indexed identically to strata[(lang, calib)]."""
    d = df.copy()
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d[shift_col] = pd.to_numeric(d[shift_col], errors="coerce")
    d["pgrp"] = np.where(
        d["pair"].isin(["shift_-3", "shift_3"]),
        "sh3",
        np.where(d["pair"].isin(["shift_-5", "shift_5"]), "sh5", d["pair"]),
    )

    spk_to_slot = {}
    for st, spk_arr in strata.items():
        for i, spk in enumerate(spk_arr):
            spk_to_slot[spk] = (st, i)

    conds = sorted(d["cond"].unique())
    by_spk = {}
    for (cond, spk, pgrp), g in d.groupby(["cond", "speaker_id", "pgrp"], sort=False):
        if spk not in spk_to_slot:
            continue
        col = shift_col if pgrp in ("sh3", "sh5") else score_col
        arr = g[col].dropna().to_numpy(dtype=np.float32)
        if pgrp == "pos":
            arr2 = g[shift_col].dropna().to_numpy(dtype=np.float32)
            by_spk[(cond, spk, "pos_loc2")] = arr2
        by_spk[(cond, spk, pgrp)] = arr

    empty = np.empty(0, dtype=np.float32)
    packed = {}
    for cond in conds:
        packed[cond] = {}
        for st, spk_arr in strata.items():
            packed[cond][st] = {
                "pos": [by_spk.get((cond, sp, "pos"), empty) for sp in spk_arr],
                "pos_loc2": [by_spk.get((cond, sp, "pos_loc2"), empty) for sp in spk_arr],
                "swap": [by_spk.get((cond, sp, "swap"), empty) for sp in spk_arr],
                "sh3": [by_spk.get((cond, sp, "sh3"), empty) for sp in spk_arr],
                "sh5": [by_spk.get((cond, sp, "sh5"), empty) for sp in spk_arr],
            }
    return packed, conds


def _eval_packed_draw(packed: dict, draw: dict, langs: list[str]) -> dict:
    """Compute all (cond, lang) metrics for one judge on one stratified speaker draw."""
    cal_st = ("en", "1")
    if "v_null" not in packed or cal_st not in draw or cal_st not in packed["v_null"]:
        return {}
    c_idx = draw[cal_st]
    cal_pos_l = [packed["v_null"][cal_st]["pos"][i] for i in c_idx]
    cal_swp_l = [packed["v_null"][cal_st]["swap"][i] for i in c_idx]
    cal_pos = np.concatenate(cal_pos_l) if cal_pos_l else np.empty(0)
    cal_swp = np.concatenate(cal_swp_l) if cal_swp_l else np.empty(0)
    if len(cal_pos) == 0 or len(cal_swp) == 0:
        return {}

    tau = float(np.quantile(cal_swp, 0.99))
    en_mu = float(np.mean(cal_pos))
    en_sd = float(np.std(cal_pos) + 1e-8)

    out = {}
    for cond, st_map in packed.items():
        en_st = ("en", "0")
        tau_dose = np.nan
        if en_st in draw and en_st in st_map:
            sw_en = np.concatenate([st_map[en_st]["swap"][i] for i in draw[en_st]])
            if len(sw_en):
                tau_dose = float(np.quantile(sw_en, 0.99))

        for lang in langs:
            st = (lang, "0")
            if st not in draw or st not in st_map:
                continue
            idx = draw[st]
            d = st_map[st]
            pos = np.concatenate([d["pos"][i] for i in idx])
            pos2 = np.concatenate([d["pos_loc2"][i] for i in idx])
            swp = np.concatenate([d["swap"][i] for i in idx])
            sh5 = np.concatenate([d["sh5"][i] for i in idx])
            if len(pos) == 0:
                continue
            frr = float(np.mean(pos < tau))
            frr_own = float(np.mean(pos < tau_dose)) if np.isfinite(tau_dose) else np.nan
            out[(cond, lang)] = {
                "frr_1fa": frr,
                "gap_sd": float((en_mu - np.mean(pos)) / en_sd),
                "calib_excess": frr - frr_own if np.isfinite(frr_own) else np.nan,
                "auc_swp": _fast_auc(pos, swp),
                "auc_sh5": _fast_auc(pos2, sh5),
            }
    return out


def _ci_bounds(vals: list[float]):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) >= 10:
        return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))
    return np.nan, np.nan


def analyse_dataset(g_ds: pd.DataFrame, dataset: str, n_boot: int, permute_labels: bool, seed: int = 0):
    if permute_labels:
        rng_p = np.random.default_rng(seed + 123)
        spk_lang = g_ds.groupby("speaker_id")["lang"].first()
        spks_u = spk_lang.index.to_numpy()
        langs_u = spk_lang.to_numpy().copy()
        rng_p.shuffle(langs_u)
        mapping = dict(zip(spks_u, langs_u))
        g_ds = g_ds.copy()
        g_ds["lang"] = g_ds["speaker_id"].map(mapping)
        en_spks = sorted(g_ds[g_ds.lang == "en"]["speaker_id"].unique())
        cal_spks = set(np.random.default_rng(0).choice(en_spks, size=len(en_spks) // 2, replace=False))
        g_ds["calib"] = np.where((g_ds.lang == "en") & (g_ds.speaker_id.isin(cal_spks)), "1", "0")

    g_ds = g_ds.copy()
    g_ds["arm"] = g_ds["judge"].str.replace(r"_s\d+$", "", regex=True)

    # Build shared speaker strata (lang, calib) across dataset
    spk_meta = g_ds.groupby("speaker_id")[["lang", "calib"]].first()
    strata = {}
    for (lg, cb), grp in spk_meta.groupby(["lang", "calib"]):
        strata[(lg, cb)] = np.array(sorted(grp.index.tolist()))
    langs = sorted(g_ds[g_ds.calib == "0"]["lang"].unique())

    seed_tables = []
    rc_tables = []
    arm_judges = {}
    judge_packed = {}
    arm_pt_map = {}  # arm -> {(cond, lang): dict of point means across seeds}

    for arm, g_arm in g_ds.groupby("arm"):
        judges = sorted(g_arm["judge"].unique())
        arm_judges[arm] = judges
        pts = []
        for j in judges:
            sdf = g_arm[g_arm["judge"] == j].copy()
            st, _ = eval_single_judge_df(sdf)
            st["dataset"] = dataset
            st["arm"] = arm
            st["judge"] = j
            seed_tables.append(st)
            pts.append(st)

            rc = risk_coverage_analysis(sdf)
            rc["dataset"] = dataset
            rc["arm"] = arm
            rc["judge"] = j
            rc_tables.append(rc)

            packed, _ = _index_judge_arrays(sdf, strata)
            judge_packed[j] = packed

        pt_df = pd.concat(pts, ignore_index=True).groupby(["cond", "lang"], as_index=False).mean(numeric_only=True)
        arm_pt_map[arm] = {(r.cond, r.lang): r._asdict() for r in pt_df.itertuples()}

    # Pre-plan contrast pairs present in this dataset
    all_arms = sorted(arm_judges.keys())
    contrast_pairs = []
    for a in all_arms:
        for b in ("stock_syncnet", "delta_cos", "snft_en", "snft_enja"):
            if b in all_arms and a != b:
                contrast_pairs.append((a, b))
    if "fs_enja" in all_arms and "fs_en" in all_arms:
        contrast_pairs.append(("fs_enja", "fs_en"))
    contrast_pairs = sorted(set(contrast_pairs))

    # Stratified two-level bootstrap (shared speaker draw across arms for paired contrasts!)
    rng = np.random.default_rng(seed + 7)
    arm_boot = {arm: {} for arm in all_arms}
    contrast_boot = {p: {} for p in contrast_pairs}
    has_c2 = ("snft_en" in all_arms and "snft_ja" in all_arms)
    c2_boot = {}  # cond -> {metric: []}

    for b in range(n_boot):
        draw = {st: rng.integers(0, len(arr), size=len(arr)) for st, arr in strata.items()}
        seed_picks = {arm: rng.integers(0, len(js), size=len(js)) for arm, js in arm_judges.items()}
        needed_judges = set()
        for arm, picks in seed_picks.items():
            for si in picks:
                needed_judges.add(arm_judges[arm][si])

        j_res = {j: _eval_packed_draw(judge_packed[j], draw, langs) for j in needed_judges}

        arm_draw = {}
        for arm, picks in seed_picks.items():
            js = arm_judges[arm]
            chosen = [j_res[js[si]] for si in picks]
            arm_draw[arm] = {}
            all_keys = set().union(*[c.keys() for c in chosen])
            for key in all_keys:
                arm_draw[arm][key] = {}
                for m in METRICS_CI:
                    vals = [c[key][m] for c in chosen if key in c and np.isfinite(c[key][m])]
                    mv = float(np.mean(vals)) if vals else np.nan
                    arm_draw[arm][key][m] = mv
                    arm_boot[arm].setdefault(key, {mk: [] for mk in METRICS_CI})[m].append(mv)

        for a, br in contrast_pairs:
            keys = set(arm_draw[a].keys()) & set(arm_draw[br].keys())
            for key in keys:
                contrast_boot[(a, br)].setdefault(key, {mk: [] for mk in METRICS_CI})
                for m in METRICS_CI:
                    va, vb = arm_draw[a][key][m], arm_draw[br][key][m]
                    if np.isfinite(va) and np.isfinite(vb):
                        contrast_boot[(a, br)][key][m].append(va - vb)

        if has_c2:
            for cond in set(k[0] for k in arm_draw["snft_en"].keys()):
                ken, kja = (cond, "en"), (cond, "ja")
                if all(k in arm_draw[a] for a in ("snft_en", "snft_ja") for k in (ken, kja)):
                    c2_boot.setdefault(cond, {mk: [] for mk in METRICS_CI})
                    for m in METRICS_CI:
                        e_en = arm_draw["snft_en"][ken][m]
                        j_en = arm_draw["snft_ja"][ken][m]
                        e_ja = arm_draw["snft_en"][kja][m]
                        j_ja = arm_draw["snft_ja"][kja][m]
                        if all(np.isfinite(v) for v in (e_en, j_en, e_ja, j_ja)):
                            if m in HIGHER_BETTER:
                                adv = 0.5 * ((e_en - j_en) + (j_ja - e_ja))
                            else:
                                adv = 0.5 * ((j_en - e_en) + (e_ja - j_ja))
                            c2_boot[cond][m].append(adv)

    # Assemble arm summary CI rows
    ci_rows = []
    for arm in all_arms:
        for key, pt in sorted(arm_pt_map[arm].items()):
            cond, lang = key
            row = dict(pt)
            row["dataset"] = dataset
            row["arm"] = arm
            row["n_seeds"] = len(arm_judges[arm])
            bmap = arm_boot[arm].get(key, {})
            for m in METRICS_CI:
                lo, hi = _ci_bounds(bmap.get(m, []))
                row[f"{m}_lo"] = lo
                row[f"{m}_hi"] = hi
            ci_rows.append(row)

    # Assemble paired contrast CI rows + C2 diagonal advantage rows
    con_rows = []
    for (a, br), kmap in contrast_boot.items():
        for (cond, lang), mmap in sorted(kmap.items()):
            pa = arm_pt_map[a].get((cond, lang))
            pb = arm_pt_map[br].get((cond, lang))
            if not (pa and pb):
                continue
            for m in METRICS_CI:
                diff_pt = pa[m] - pb[m] if np.isfinite(pa[m]) and np.isfinite(pb[m]) else np.nan
                lo, hi = _ci_bounds(mmap[m])
                con_rows.append(
                    {
                        "dataset": dataset,
                        "contrast": f"{a}_minus_{br}",
                        "cond": cond,
                        "lang": lang,
                        "metric": m,
                        "diff": diff_pt,
                        "ci_lo": lo,
                        "ci_hi": hi,
                    }
                )

    if has_c2:
        for cond, mmap in sorted(c2_boot.items()):
            ken, kja = (cond, "en"), (cond, "ja")
            if not all(k in arm_pt_map[a] for a in ("snft_en", "snft_ja") for k in (ken, kja)):
                continue
            for m in METRICS_CI:
                e_en = arm_pt_map["snft_en"][ken][m]
                j_en = arm_pt_map["snft_ja"][ken][m]
                e_ja = arm_pt_map["snft_en"][kja][m]
                j_ja = arm_pt_map["snft_ja"][kja][m]
                if m in HIGHER_BETTER:
                    pt_adv = 0.5 * ((e_en - j_en) + (j_ja - e_ja))
                else:
                    pt_adv = 0.5 * ((j_en - e_en) + (e_ja - j_ja))
                lo, hi = _ci_bounds(mmap[m])
                con_rows.append(
                    {
                        "dataset": dataset,
                        "contrast": "c2_crossover_diag_adv",
                        "cond": cond,
                        "lang": "en_vs_ja",
                        "metric": m,
                        "diff": pt_adv,
                        "ci_lo": lo,
                        "ci_hi": hi,
                    }
                )

    seed_df = pd.concat(seed_tables, ignore_index=True) if seed_tables else pd.DataFrame()
    rc_df = pd.concat(rc_tables, ignore_index=True) if rc_tables else pd.DataFrame()
    return seed_df, pd.DataFrame(ci_rows), rc_df, pd.DataFrame(con_rows)


def sanity_checks(arm_df: pd.DataFrame, permute_labels: bool):
    if permute_labels:
        sub = arm_df[arm_df.cond == "v_null"]
        bad = sub[sub["gap_sd"].abs() > 0.25]
        if len(bad):
            print(f"[WARN PERMUTED] {len(bad)} rows had |gap_sd| > 0.25 under label permutation!", flush=True)
        else:
            max_g = float(sub["gap_sd"].abs().max()) if len(sub) else 0.0
            print(f"[PASS PERMUTED] All v_null |gap_sd| <= {max_g:.3f} (<= 0.25 threshold).", flush=True)
    else:
        too_good_auc = arm_df[arm_df["auc_swp"] > 0.995]
        too_good_gap = arm_df[(arm_df["lang"] != "en") & (arm_df["gap_sd"] == 0.0)]
        if len(too_good_auc):
            print(f"[WARN TOO-GOOD] {len(too_good_auc)} rows have auc_swp > 0.995; verify for leaks.", flush=True)
        if len(too_good_gap):
            print(f"[WARN ZERO-GAP] {len(too_good_gap)} non-en rows have gap_sd == 0.0.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True, help="Directory with eval CSVs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--permute_labels", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(f"{a.results_dir}/*.csv"))
    print(f"Found {len(files)} result CSVs in {a.results_dir}", flush=True)
    all_dfs = []
    for fp in files:
        try:
            d = pd.read_csv(fp, dtype=str)
            if "judge" in d.columns and "pair" in d.columns:
                all_dfs.append(d)
        except Exception as e:
            print("Skip", fp, e)
    if not all_dfs:
        sys.exit("No valid eval CSVs found.")
    raw = pd.concat(all_dfs, ignore_index=True)
    if a.permute_labels:
        print("RUNNING LABEL-PERMUTED DRY RUN (Audit item 12)...", flush=True)

    seed_all, arm_all, rc_all, con_all = [], [], [], []
    for dataset, g_ds in raw.groupby("dataset"):
        st, aci, rc, con = analyse_dataset(g_ds, dataset, n_boot=a.n_boot, permute_labels=a.permute_labels)
        seed_all.append(st)
        arm_all.append(aci)
        rc_all.append(rc)
        if len(con):
            con_all.append(con)
        print(f"Analysed dataset={dataset}: {aci['arm'].nunique()} arms, {len(con)} contrast rows", flush=True)

    arm_df = pd.concat(arm_all, ignore_index=True)
    sanity_checks(arm_df, a.permute_labels)

    suf = "_permuted" if a.permute_labels else ""
    pd.concat(seed_all, ignore_index=True).to_csv(f"{a.out}/per_seed_metrics{suf}.csv", index=False)
    arm_df.to_csv(f"{a.out}/arm_summary_ci{suf}.csv", index=False)
    pd.concat(rc_all, ignore_index=True).to_csv(f"{a.out}/risk_coverage{suf}.csv", index=False)
    if con_all:
        pd.concat(con_all, ignore_index=True).to_csv(f"{a.out}/contrasts_ci{suf}.csv", index=False)
    print(f"Saved analysis tables to {a.out}", flush=True)


if __name__ == "__main__":
    main()
