"""Analysis script for PREREG_SELECTIVE_ADDENDUM_A1 (frozen-backbone FactorSync vs delta_cos & stock_syncnet).

Reads:
  - stock_syncnet & delta_cos (+ unfrozen fs_enja) from eval_csvs_clean/
  - fsfz_enja_aug_s0..4 & fsfz_enja_noaug_s0..4 from eval_csvs/
Verifies exact row counts, zero NaNs, and zero Split-B overlap before running
stratified two-level bootstrap (seeds x speakers, B=2000) with shared speaker draws.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorsync.analyse import (
    METRICS_CI,
    _ci_bounds,
    _eval_packed_draw,
    _index_judge_arrays,
    eval_single_judge_df,
)


def verify_and_load(clean_dir: str, a1_dir: str):
    dfs = []
    # 1. Baseline & unfrozen comparator from clean_dir
    for p, exp_tv, exp_vb in [
        ("stock_syncnet", 86550 * 2, 71750 * 2),
        ("fs_enja_s0", 86550, 71750),
        ("fs_enja_s1", 86550, 71750),
        ("fs_enja_s2", 86550, 71750),
        ("fs_enja_s3", 86550, 71750),
        ("fs_enja_s4", 86550, 71750),
    ]:
        for ds, suf, exp_n in [("talkvid", "talkvid", exp_tv), ("vb2_dev", "vb2", exp_vb)]:
            fp = f"{clean_dir}/{p}_{suf}.csv"
            df = pd.read_csv(fp, dtype=str)
            assert len(df) == exp_n, f"{fp}: expected {exp_n}, got {len(df)}"
            dfs.append(df)

    # 2. Addendum A1 arms (frozen backbone aug & noaug)
    bad = []
    for arm in ("fsfz_enja_aug", "fsfz_enja_noaug"):
        for s in range(5):
            j = f"{arm}_s{s}"
            for ds, suf, exp_n in [("talkvid", "talkvid", 86550), ("vb2_dev", "vb2", 71750)]:
                fp = f"{a1_dir}/{j}_{suf}.csv"
                if not os.path.exists(fp):
                    bad.append(f"MISSING {fp}")
                    continue
                df = pd.read_csv(fp, dtype=str)
                if len(df) != exp_n:
                    bad.append(f"ROW_COUNT {fp}: {len(df)} != {exp_n}")
                for c in ("conf_local", "conf_loc2"):
                    if pd.to_numeric(df[c], errors="coerce").isna().any():
                        bad.append(f"NAN {fp} col={c}")
                if ds == "vb2_dev":
                    leak = [sp for sp in df["speaker_id"].unique() if int(hashlib.sha1(sp.encode()).hexdigest(), 16) % 2 == 1]
                    if leak:
                        bad.append(f"SPLIT_B_LEAK {fp}: {leak[:3]}")
                dfs.append(df)
    assert not bad, f"Verification errors: {bad}"
    print("VERIFIED_A1_CSVS=20/20 BAD=0", flush=True)
    return pd.concat(dfs, ignore_index=True)


def run_a1_analysis(raw: pd.DataFrame, out_dir: str, n_boot: int = 2000, permute_labels: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    suf = "_permuted" if permute_labels else ""

    arm_ci_rows = []
    seed_rows = []
    hyp_boot = {
        "A1-H1_vb2_ja_degraded_aug_minus_delta_cos": [],
        "A1-H4_vb2_ja_degraded_aug_minus_noaug": [],
        "A1-H2_tv_vnull_auc_sh5_aug_minus_delta_cos": [],
        "A1-H2_vb2_vnull_auc_sh5_aug_minus_delta_cos": [],
        "A1-H2_tv_vnull_pooled_frr_aug_minus_delta_cos": [],
        "A1-H2_vb2_vnull_pooled_frr_aug_minus_delta_cos": [],
    }
    hyp_pt = {k: 0.0 for k in hyp_boot}
    norm_rows = []

    ds_boot = {}
    for dataset, g_ds in raw.groupby("dataset"):
        if permute_labels:
            rng_p = np.random.default_rng(123)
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

        spk_meta = g_ds.groupby("speaker_id")[["lang", "calib"]].first()
        strata = {(lg, cb): np.array(sorted(grp.index.tolist())) for (lg, cb), grp in spk_meta.groupby(["lang", "calib"])}
        langs = sorted(g_ds[g_ds.calib == "0"]["lang"].unique())

        arm_judges = {}
        judge_packed = {}
        arm_pt_map = {}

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
                seed_rows.append(st)
                pts.append(st)
                packed, _ = _index_judge_arrays(sdf, strata)
                judge_packed[j] = packed
            pt_df = pd.concat(pts, ignore_index=True).groupby(["cond", "lang"], as_index=False).mean(numeric_only=True)
            arm_pt_map[arm] = {(r.cond, r.lang): r._asdict() for r in pt_df.itertuples()}

        # Two-level bootstrap with shared speaker draws across arms
        rng = np.random.default_rng(7)
        all_arms = sorted(arm_judges.keys())
        arm_boot = {arm: {} for arm in all_arms}
        norm_boot = {}  # (cond, lang, metric) -> []
        ds_hyp = {k: [] for k in hyp_boot}

        for _ in range(n_boot):
            draw = {st: rng.integers(0, len(arr), size=len(arr)) for st, arr in strata.items()}
            seed_picks = {arm: rng.integers(0, len(js), size=len(js)) for arm, js in arm_judges.items()}
            needed = {arm_judges[arm][si] for arm, picks in seed_picks.items() for si in picks}
            j_res = {j: _eval_packed_draw(judge_packed[j], draw, langs) for j in needed}

            arm_draw = {}
            for arm, picks in seed_picks.items():
                js = arm_judges[arm]
                chosen = [j_res[js[si]] for si in picks]
                arm_draw[arm] = {}
                for key in set().union(*[c.keys() for c in chosen]):
                    arm_draw[arm][key] = {}
                    for m in METRICS_CI:
                        vals = [c[key][m] for c in chosen if key in c and np.isfinite(c[key][m])]
                        mv = float(np.mean(vals)) if vals else np.nan
                        arm_draw[arm][key][m] = mv
                        arm_boot[arm].setdefault(key, {mk: [] for mk in METRICS_CI})[m].append(mv)

            # delta_cos minus stock_syncnet paired contrast per (cond, lang)
            for key in set(arm_draw["delta_cos"].keys()) & set(arm_draw["stock_syncnet"].keys()):
                norm_boot.setdefault(key, {m: [] for m in METRICS_CI})
                for m in METRICS_CI:
                    v1, v0 = arm_draw["delta_cos"][key][m], arm_draw["stock_syncnet"][key][m]
                    if np.isfinite(v1) and np.isfinite(v0):
                        norm_boot[key][m].append(v1 - v0)

            # Addendum A1 preregistered estimands
            if dataset == "vb2_dev":
                doses = ("v_fps8", "v_crf34", "v_occ75")
                a1 = np.mean([arm_draw["fsfz_enja_aug"][(cd, "ja")]["frr_1fa"] - arm_draw["delta_cos"][(cd, "ja")]["frr_1fa"] for cd in doses])
                a4 = np.mean([arm_draw["fsfz_enja_aug"][(cd, "ja")]["frr_1fa"] - arm_draw["fsfz_enja_noaug"][(cd, "ja")]["frr_1fa"] for cd in doses])
                auc_d = np.mean([arm_draw["fsfz_enja_aug"][("v_null", l)]["auc_sh5"] - arm_draw["delta_cos"][("v_null", l)]["auc_sh5"] for l in langs])
                frr_d = np.mean([arm_draw["fsfz_enja_aug"][("v_null", l)]["frr_1fa"] - arm_draw["delta_cos"][("v_null", l)]["frr_1fa"] for l in langs])
                ds_hyp["A1-H1_vb2_ja_degraded_aug_minus_delta_cos"].append(a1)
                ds_hyp["A1-H4_vb2_ja_degraded_aug_minus_noaug"].append(a4)
                ds_hyp["A1-H2_vb2_vnull_auc_sh5_aug_minus_delta_cos"].append(auc_d)
                ds_hyp["A1-H2_vb2_vnull_pooled_frr_aug_minus_delta_cos"].append(frr_d)
            else:
                auc_d = np.mean([arm_draw["fsfz_enja_aug"][("v_null", l)]["auc_sh5"] - arm_draw["delta_cos"][("v_null", l)]["auc_sh5"] for l in langs])
                frr_d = np.mean([arm_draw["fsfz_enja_aug"][("v_null", l)]["frr_1fa"] - arm_draw["delta_cos"][("v_null", l)]["frr_1fa"] for l in langs])
                ds_hyp["A1-H2_tv_vnull_auc_sh5_aug_minus_delta_cos"].append(auc_d)
                ds_hyp["A1-H2_tv_vnull_pooled_frr_aug_minus_delta_cos"].append(frr_d)

        ds_boot[dataset] = ds_hyp

        # Point estimates
        for arm in all_arms:
            for key, pt in sorted(arm_pt_map[arm].items()):
                row = dict(pt)
                row["dataset"] = dataset
                row["arm"] = arm
                bmap = arm_boot[arm].get(key, {})
                for m in METRICS_CI:
                    lo, hi = _ci_bounds(bmap.get(m, []))
                    row[f"{m}_lo"] = lo
                    row[f"{m}_hi"] = hi
                arm_ci_rows.append(row)

        for (cond, lang), mmap in sorted(norm_boot.items()):
            p1, p0 = arm_pt_map["delta_cos"].get((cond, lang)), arm_pt_map["stock_syncnet"].get((cond, lang))
            if not (p1 and p0):
                continue
            for m in METRICS_CI:
                lo, hi = _ci_bounds(mmap[m])
                norm_rows.append({
                    "dataset": dataset, "cond": cond, "lang": lang, "metric": m,
                    "delta_cos": p1[m], "stock_syncnet": p0[m],
                    "diff": p1[m] - p0[m], "ci_lo": lo, "ci_hi": hi,
                })

        if dataset == "vb2_dev":
            doses = ("v_fps8", "v_crf34", "v_occ75")
            hyp_pt["A1-H1_vb2_ja_degraded_aug_minus_delta_cos"] = float(np.mean([arm_pt_map["fsfz_enja_aug"][(cd, "ja")]["frr_1fa"] - arm_pt_map["delta_cos"][(cd, "ja")]["frr_1fa"] for cd in doses]))
            hyp_pt["A1-H4_vb2_ja_degraded_aug_minus_noaug"] = float(np.mean([arm_pt_map["fsfz_enja_aug"][(cd, "ja")]["frr_1fa"] - arm_pt_map["fsfz_enja_noaug"][(cd, "ja")]["frr_1fa"] for cd in doses]))
            hyp_pt["A1-H2_vb2_vnull_auc_sh5_aug_minus_delta_cos"] = float(np.mean([arm_pt_map["fsfz_enja_aug"][("v_null", l)]["auc_sh5"] - arm_pt_map["delta_cos"][("v_null", l)]["auc_sh5"] for l in langs]))
            hyp_pt["A1-H2_vb2_vnull_pooled_frr_aug_minus_delta_cos"] = float(np.mean([arm_pt_map["fsfz_enja_aug"][("v_null", l)]["frr_1fa"] - arm_pt_map["delta_cos"][("v_null", l)]["frr_1fa"] for l in langs]))
        else:
            hyp_pt["A1-H2_tv_vnull_auc_sh5_aug_minus_delta_cos"] = float(np.mean([arm_pt_map["fsfz_enja_aug"][("v_null", l)]["auc_sh5"] - arm_pt_map["delta_cos"][("v_null", l)]["auc_sh5"] for l in langs]))
            hyp_pt["A1-H2_tv_vnull_pooled_frr_aug_minus_delta_cos"] = float(np.mean([arm_pt_map["fsfz_enja_aug"][("v_null", l)]["frr_1fa"] - arm_pt_map["delta_cos"][("v_null", l)]["frr_1fa"] for l in langs]))

    # Assemble A1-H1..H4 summary + A1-H3 max swap FA safety check
    seed_df = pd.concat(seed_rows, ignore_index=True)
    arm_df = pd.DataFrame(arm_ci_rows)
    degraded = arm_df[(arm_df.arm == "fsfz_enja_aug") & (arm_df.cond.isin(["v_fps8", "v_crf34", "v_crf40", "v_occ75"]))]
    max_far = degraded.sort_values("far_swp", ascending=False).iloc[0]

    hyp_rows = []
    for k, pt in hyp_pt.items():
        ds_k = "vb2_dev" if "vb2" in k else "talkvid"
        lo, hi = _ci_bounds(ds_boot[ds_k][k])
        hyp_rows.append({"estimand": k, "point": pt, "ci_lo": lo, "ci_hi": hi})
    hyp_rows.append({
        "estimand": f"A1-H3_max_swap_fa_aug ({max_far['dataset']}/{max_far['cond']}/{max_far['lang']})",
        "point": float(max_far["far_swp"]),
        "ci_lo": np.nan,
        "ci_hi": np.nan,
    })

    hyp_df = pd.DataFrame(hyp_rows)
    norm_df = pd.DataFrame(norm_rows)

    arm_df.to_csv(f"{out_dir}/a1_arm_summary_ci{suf}.csv", index=False)
    seed_df.to_csv(f"{out_dir}/a1_per_seed{suf}.csv", index=False)
    hyp_df.to_csv(f"{out_dir}/a1_hypotheses{suf}.csv", index=False)
    norm_df.to_csv(f"{out_dir}/a1_norm_vs_stock{suf}.csv", index=False)

    print(f"\n=== ADDENDUM A1 HYPOTHESES ({'PERMUTED' if permute_labels else 'REAL'}) ===")
    print(hyp_df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--out", default="/scratch/tanmay.mohan.ug24/indicsync_v2/factorsync/analysis_a1")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--permute_labels", action="store_true")
    a = ap.parse_args()

    raw = verify_and_load(f"{a.work}/factorsync/eval_csvs_clean", f"{a.work}/factorsync/eval_csvs")
    run_a1_analysis(raw, a.out, n_boot=a.n_boot, permute_labels=a.permute_labels)


if __name__ == "__main__":
    main()
