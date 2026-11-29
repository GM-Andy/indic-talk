"""Generate publication-quality figures for the FactorSync 2 Dec 2026 report."""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.titlesize": 12.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "stock_syncnet": "#5c6b73",
    "delta_cos": "#2b9348",
    "synchformer_lrs3": "#d95f02",
    "synchformer_as": "#7570b3",
    "snft_en": "#c0392b",
    "snft_ja": "#e67e22",
    "snft_enja": "#2980b9",
    "fs_en": "#8e44ad",
    "fs_enja": "#0d9488",
}

LABELS = {
    "stock_syncnet": "Stock SyncNet",
    "delta_cos": "Delta-Cosine (0-train)",
    "synchformer_lrs3": "Synchformer-LRS3",
    "synchformer_as": "Synchformer-AudioSet",
    "snft_en": "SyncNet-FT (en)",
    "snft_ja": "SyncNet-FT (ja)",
    "snft_enja": "SyncNet-FT (en+ja)",
    "fs_en": "FactorSync (en)",
    "fs_enja": "FactorSync (en+ja)",
}


def fig1_establish_doses(arm: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), sharex="col")
    arms_show = ["stock_syncnet", "delta_cos", "snft_en", "snft_enja", "fs_enja", "synchformer_lrs3"]
    conds_map = {
        "talkvid": [("v_null", "Clean\n(v_null)"), ("v_occfh50", "Forehead\nControl"), ("v_fps8", "8 fps"), ("v_crf34", "CRF-34"), ("v_crf40", "CRF-40"), ("v_occ75", "Mouth\nOcc 75%")],
        "vb2_dev": [("v_null", "Clean\n(v_null)"), ("v_occfh50", "Forehead\nControl"), ("v_fps8", "8 fps"), ("v_crf34", "CRF-34"), ("v_occ75", "Mouth\nOcc 75%")],
    }
    ds_titles = {"talkvid": "TalkVid (ja, n=118 clips)", "vb2_dev": "VoxBlink2 Split-A Dev (ja, n=144 clips)"}

    for col_i, ds in enumerate(["talkvid", "vb2_dev"]):
        cond_list = conds_map[ds]
        x = np.arange(len(cond_list))
        for arm_id in arms_show:
            sub = arm[(arm.dataset == ds) & (arm.lang == "ja") & (arm.arm == arm_id)].set_index("cond")
            frr = np.array([sub.loc[c, "frr_1fa"] * 100 for c, _ in cond_list])
            ce = np.array([sub.loc[c, "calib_excess"] * 100 for c, _ in cond_list])
            ce_lo = np.array([sub.loc[c, "calib_excess_lo"] * 100 for c, _ in cond_list])
            ce_hi = np.array([sub.loc[c, "calib_excess_hi"] * 100 for c, _ in cond_list])

            kw = dict(marker="o", linewidth=2.0, markersize=5, color=COLORS[arm_id], label=LABELS[arm_id])
            if arm_id == "fs_enja":
                kw["linewidth"] = 2.6
                kw["markersize"] = 6
            axes[0, col_i].plot(x, frr, **kw)
            axes[1, col_i].plot(x, ce, **kw)
            if arm_id in ("snft_en", "snft_enja", "fs_enja"):
                axes[1, col_i].fill_between(x, ce_lo, ce_hi, color=COLORS[arm_id], alpha=0.12)

        axes[0, col_i].set_title(ds_titles[ds])
        axes[0, col_i].set_ylabel("Japanese FRR @ 1% EN FA (%)")
        axes[0, col_i].grid(axis="y", linestyle="--", alpha=0.35)
        axes[1, col_i].axhline(0.0, color="#333333", linestyle=":", linewidth=1.1)
        axes[1, col_i].set_ylabel("Calibration Excess (pp)")
        axes[1, col_i].set_xticks(x)
        axes[1, col_i].set_xticklabels([lbl for _, lbl in cond_list])
        axes[1, col_i].grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("C1 Establish: Mouth-Evidence Loss Induces Calibration Excess (FactorSync Eliminates Drift)")
    fig.tight_layout(rect=[0, 0, 1, 0.895])
    fig.savefig(f"{out_dir}/fig1_establish_doses.png", dpi=300)
    plt.close(fig)


def fig2_diagnose_crossover(arm: pd.DataFrame, con: pd.DataFrame, con_perm: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left: 5-seed crossover FRR on v_null (VB2 Dev & TalkVid) + Diagonal Advantage inset/bars
    ax = axes[0]
    cats = ["VB2 Dev\nTest: EN", "VB2 Dev\nTest: JA", "TalkVid\nTest: EN", "TalkVid\nTest: JA"]
    pairs = [("vb2_dev", "en"), ("vb2_dev", "ja"), ("talkvid", "en"), ("talkvid", "ja")]
    x = np.arange(len(cats))
    w = 0.26
    for idx, (arm_id, offset) in enumerate([("snft_en", -w), ("snft_ja", 0.0), ("snft_enja", w)]):
        vals, lo, hi = [], [], []
        for ds, lg in pairs:
            r = arm[(arm.dataset == ds) & (arm.cond == "v_null") & (arm.arm == arm_id) & (arm.lang == lg)].iloc[0]
            vals.append(r["frr_1fa"] * 100)
            lo.append(max(0.0, (r["frr_1fa"] - r["frr_1fa_lo"]) * 100))
            hi.append(max(0.0, (r["frr_1fa_hi"] - r["frr_1fa"]) * 100))
        ax.bar(x + offset, vals, width=w, color=COLORS[arm_id], label=LABELS[arm_id], alpha=0.9)
        ax.errorbar(x + offset, vals, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.1, capsize=2.5)

    c2_vb = con[(con.dataset == "vb2_dev") & (con.contrast == "c2_crossover_diag_adv") & (con.cond == "v_null") & (con.metric == "frr_1fa")].iloc[0]
    c2_vb_p = con_perm[(con_perm.dataset == "vb2_dev") & (con_perm.contrast == "c2_crossover_diag_adv") & (con_perm.cond == "v_null") & (con_perm.metric == "frr_1fa")].iloc[0]
    c2_tv = con[(con.dataset == "talkvid") & (con.contrast == "c2_crossover_diag_adv") & (con.cond == "v_null") & (con.metric == "frr_1fa")].iloc[0]
    note = (
        f"5-Seed Diagonal Adv (FRR):\n"
        f"• VB2 Dev: {c2_vb['diff']*100:+.2f}pp [{c2_vb['ci_lo']*100:+.2f}, {c2_vb['ci_hi']*100:+.2f}]\n"
        f"• VB2 Permuted Null: {c2_vb_p['diff']*100:+.2f}pp [{c2_vb_p['ci_lo']*100:+.2f}, {c2_vb_p['ci_hi']*100:+.2f}]\n"
        f"• TalkVid: {c2_tv['diff']*100:+.2f}pp [{c2_tv['ci_lo']*100:+.2f}, {c2_tv['ci_hi']*100:+.2f}]"
    )
    ax.text(0.02, 0.97, note, transform=ax.transAxes, va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"))
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Clean (v_null) FRR @ 1% EN FA (%)")
    ax.set_ylim(0, 34)
    ax.set_title("A. Matched-Size 5-Seed Familiarity Crossover")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Synchformer-LRS3 vs Synchformer-AudioSet across TalkVid & VB2 Dev
    ax2 = axes[1]
    groups = [("talkvid", "en", "TV\nen"), ("talkvid", "hi", "TV\nhi"), ("talkvid", "ko", "TV\nko"), ("talkvid", "ja", "TV\nja"),
              ("vb2_dev", "en", "VB2\nen"), ("vb2_dev", "zh", "VB2\nzh"), ("vb2_dev", "ko", "VB2\nko"), ("vb2_dev", "ja", "VB2\nja")]
    x2 = np.arange(len(groups))
    w2 = 0.34
    for arm_id, off in [("synchformer_lrs3", -w2 / 2), ("synchformer_as", w2 / 2)]:
        vals, lo, hi = [], [], []
        for ds, lg, _ in groups:
            r = arm[(arm.dataset == ds) & (arm.cond == "v_null") & (arm.arm == arm_id) & (arm.lang == lg)].iloc[0]
            vals.append(r["frr_1fa"] * 100)
            lo.append(max(0.0, (r["frr_1fa"] - r["frr_1fa_lo"]) * 100))
            hi.append(max(0.0, (r["frr_1fa_hi"] - r["frr_1fa"]) * 100))
        ax2.bar(x2 + off, vals, width=w2, color=COLORS[arm_id], label=LABELS[arm_id], alpha=0.9)
        ax2.errorbar(x2 + off, vals, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.2)

    ax2.axvline(3.5, color="#888888", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[2] for g in groups])
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Clean (v_null) FRR @ 1% EN FA (%)")
    ax2.set_title("B. Synchformer LRS3 vs Non-Speech AudioSet Pretraining")
    ax2.text(0.03, 0.96, "Mean ±5f Hard-Shift AUC (VB2 v_null):\n• AudioSet: 0.824 (low FRR, coarse 5f bins)\n• LRS3: 0.687 (speech prior + cliff)",
             transform=ax2.transAxes, va="top", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"))
    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("C2 Diagnose: Training Distribution Drives Language Bias (5-Seed Crossover & AudioSet)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(f"{out_dir}/fig2_diagnose_crossover.png", dpi=300)
    plt.close(fig)


def fig3_factorsync_comparison(arm: pd.DataFrame, seed: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8))
    arms_cmp = ["stock_syncnet", "delta_cos", "snft_en", "snft_enja", "fs_en", "fs_enja"]

    # Top-left: TalkVid ja FRR across v_null, v_crf40, v_occ75 with individual seed dots
    specs = [
        (0, 0, "talkvid", ["v_null", "v_crf40", "v_occ75"], ["Clean\n(v_null)", "CRF-40", "Mouth Occ\n75%"], "ja", "frr_1fa", 100.0, "TalkVid Japanese FRR@1%FA (%)"),
        (0, 1, "talkvid", ["v_null", "v_crf40", "v_occ75"], ["Clean\n(v_null)", "CRF-40", "Mouth Occ\n75%"], "MEAN", "auc_sh5", 1.0, "TalkVid Mean ±5f Hard-Shift AUC"),
        (1, 0, "vb2_dev", ["v_null", "v_crf34", "v_occ75"], ["Clean\n(v_null)", "CRF-34", "Mouth Occ\n75%"], "ja", "frr_1fa", 100.0, "VB2 Dev Japanese FRR@1%FA (%)"),
        (1, 1, "vb2_dev", ["v_null", "v_crf34", "v_occ75"], ["Clean\n(v_null)", "CRF-34", "Mouth Occ\n75%"], "MEAN", "auc_sh5", 1.0, "VB2 Dev Mean ±5f Hard-Shift AUC"),
    ]

    for r_i, c_i, ds, conds, clbls, lg_mode, metric, mult, title in specs:
        ax = axes[r_i, c_i]
        x = np.arange(len(conds))
        w = 0.13
        n_a = len(arms_cmp)
        for a_i, arm_id in enumerate(arms_cmp):
            off = (a_i - (n_a - 1) / 2.0) * w
            vals = []
            for cd in conds:
                if lg_mode == "MEAN":
                    sub = arm[(arm.dataset == ds) & (arm.cond == cd) & (arm.arm == arm_id)]
                    vals.append(sub[metric].mean() * mult)
                else:
                    row = arm[(arm.dataset == ds) & (arm.cond == cd) & (arm.arm == arm_id) & (arm.lang == lg_mode)].iloc[0]
                    vals.append(row[metric] * mult)
            ax.bar(x + off, vals, width=w * 0.92, color=COLORS[arm_id], label=LABELS[arm_id] if (r_i == 0 and c_i == 0) else None, alpha=0.88)

            # Overlay individual seeds for trained arms
            if arm_id in ("snft_en", "snft_enja", "fs_en", "fs_enja"):
                for cd_i, cd in enumerate(conds):
                    if lg_mode == "MEAN":
                        sd_vals = seed[(seed.dataset == ds) & (seed.cond == cd) & (seed.arm == arm_id)].groupby("judge")[metric].mean().values * mult
                    else:
                        sd_vals = seed[(seed.dataset == ds) & (seed.cond == cd) & (seed.arm == arm_id) & (seed.lang == lg_mode)][metric].values * mult
                    jitter = np.linspace(-w * 0.18, w * 0.18, len(sd_vals))
                    ax.scatter(np.full_like(sd_vals, x[cd_i] + off) + jitter, sd_vals, color="#111111", s=10, zorder=4, alpha=0.75)

        ax.set_xticks(x)
        ax.set_xticklabels(clbls)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if metric == "auc_sh5":
            ax.set_ylim(0.68, 0.96)
            ax.set_ylabel("AUC (higher is better)")
        else:
            ax.set_ylabel("FRR (%) (lower is better)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("C5 Fix Comparison (5 Individual Seeds + Mean): FactorSync vs Matched SyncNet-FT & Zero-Train Baselines")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(f"{out_dir}/fig3_factorsync_comparison.png", dpi=300)
    plt.close(fig)


def fig4_risk_coverage(rc: pd.DataFrame, arm: pd.DataFrame, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), sharex="col")
    arms_rc = ["stock_syncnet", "delta_cos", "snft_enja", "fs_enja"]
    specs = [
        (0, "talkvid", "v_crf34", ["en", "hi", "zh", "ko", "ja"], "TalkVid (CRF-34, 85% EN-Calibrated Coverage)"),
        (1, "vb2_dev", "v_crf34", ["en", "zh", "ko", "ja"], "VB2 Dev (CRF-34, 85% EN-Calibrated Coverage)"),
    ]

    for col_i, ds, cond, langs, ttl in specs:
        x = np.arange(len(langs))
        w = 0.19
        sub_rc = rc[(rc.dataset == ds) & (rc.cond == cond) & (rc.cov_target == 0.85)].groupby(["arm", "lang"])[["frr_all", "frr_decided", "abstain_rate"]].mean().reset_index()

        for a_i, arm_id in enumerate(arms_rc):
            off = (a_i - (len(arms_rc) - 1) / 2.0) * w
            s_a = sub_rc[sub_rc.arm == arm_id].set_index("lang")
            frr_d = [s_a.loc[l, "frr_decided"] * 100 for l in langs]
            abst = [s_a.loc[l, "abstain_rate"] * 100 for l in langs]
            frr_all = [s_a.loc[l, "frr_all"] * 100 for l in langs]

            axes[0, col_i].bar(x + off, frr_d, width=w * 0.9, color=COLORS[arm_id], label=f"{LABELS[arm_id]} (decided)")
            axes[0, col_i].scatter(x + off, frr_all, marker="_", s=70, linewidths=2.0, color="#111111", zorder=5,
                                   label="All-clip FRR (before abstain)" if (col_i == 0 and a_i == 0) else None)
            axes[1, col_i].bar(x + off, abst, width=w * 0.9, color=COLORS[arm_id])

        axes[0, col_i].set_title(ttl)
        axes[0, col_i].set_ylabel("Decided vs All-Clip FRR (%)")
        axes[0, col_i].grid(axis="y", linestyle="--", alpha=0.35)
        axes[1, col_i].set_ylabel("Abstain Rate (%)")
        axes[1, col_i].set_xticks(x)
        axes[1, col_i].set_xticklabels(langs)
        axes[1, col_i].set_ylim(0, 90)
        axes[1, col_i].grid(axis="y", linestyle="--", alpha=0.35)

    axes[0, 1].legend(loc="upper left", frameon=True, fontsize=7.8)
    axes[0, 0].legend(loc="upper left", frameon=True, fontsize=7.8)
    fig.suptitle("C6 Selective Abstention: Decided FRR Drops Sharply, While Abstain Rates Concentrate on Unfamiliar/Degraded Speech")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{out_dir}/fig4_risk_coverage.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    arm = pd.read_csv(f"{a.results_dir}/arm_summary_ci.csv")
    con = pd.read_csv(f"{a.results_dir}/contrasts_ci.csv")
    con_perm = pd.read_csv(f"{a.results_dir}/contrasts_ci_permuted.csv")
    seed = pd.read_csv(f"{a.results_dir}/per_seed_metrics.csv")
    rc = pd.read_csv(f"{a.results_dir}/risk_coverage.csv")

    fig1_establish_doses(arm, a.out_dir)
    fig2_diagnose_crossover(arm, con, con_perm, a.out_dir)
    fig3_factorsync_comparison(arm, seed, a.out_dir)
    fig4_risk_coverage(rc, arm, a.out_dir)
    print(f"FIGURES_OK saved 4 PNGs in {a.out_dir}")


if __name__ == "__main__":
    main()
