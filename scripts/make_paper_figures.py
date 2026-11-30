"""Generate clean, non-overlapping publication figures for ArticSync-ACV."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


def _box(ax, x, y, w, h, title, sub="", fc="#eef4fb", ec="#2b5b84", lw=1.4, fontsize=9):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec=ec, lw=lw)
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=fontsize - 1.4, color="#333333")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color="#111111")


def _arrow(ax, x0, y0, x1, y1, color="#444444", lw=1.4):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.36", color=color, lw=lw))


def plot_architecture(out_path: Path):
    fig, ax = plt.subplots(figsize=(14.2, 5.4), dpi=220)
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Column 1: Feature Backbones + MultiVSR-LoRA
    _box(ax, 0.20, 3.65, 2.55, 1.05, "VTP 3D ResNet (Frozen)", "512-d lip shape (25 Hz)", fc="#eaf2f8", ec="#2471a3")
    _box(ax, 0.20, 2.25, 2.55, 1.05, "MultiVSR 12L-Transformer", "+ LoRA r=16 adapters (2.65M)\n768-d contextual articulatory", fc="#e8f6f3", ec="#117864")
    _box(ax, 0.20, 0.55, 2.55, 1.05, "MMS-300M L15 (Frozen)", "1024-d speech features (25 Hz)", fc="#fef5e7", ec="#d35400")

    _arrow(ax, 1.47, 3.63, 1.47, 3.33)

    # Column 2: Articulatory Stems (H=16 heads x 16d)
    _box(ax, 3.25, 2.75, 2.40, 1.35, "Visual Articulatory Stem", "Linear + DWConv1d(k=3) + LN\nz_v [T, H=16, d=16]", fc="#f4ecf7", ec="#7d3c98")
    _box(ax, 3.25, 0.55, 2.40, 1.15, "Audio Articulatory Stem", "Linear + DWConv1d(k=3) + LN\nz_a [T, H=16, d=16]", fc="#fdebd0", ec="#ca6f1e")

    _arrow(ax, 2.77, 4.15, 3.23, 3.65)
    _arrow(ax, 2.77, 2.78, 3.23, 3.25)
    _arrow(ax, 2.77, 1.08, 3.23, 1.08)

    # Column 3: 3D Multi-Head Cost Volume + 2D Deconv
    _box(ax, 6.15, 1.65, 2.35, 1.75, "Multi-Head Cost Volume\n+ 2D Deconv (ACV-Net)", "V [H=16, T_q, 31 lags]\n3x Res2D (3x3 + d=2 lag)\nF_vol [C=64, T_q, 31]", fc="#ebf5fb", ec="#1f618d")
    _arrow(ax, 5.67, 3.40, 6.13, 2.75)
    _arrow(ax, 5.67, 1.12, 6.13, 2.15)

    # Column 4: 2D-Texture Null Head (top) & Peak-Confidence Pool (bottom) -> zero crossing arrows
    _box(ax, 8.98, 2.65, 2.35, 1.35, "2D-Texture Null Head", "Global max/mean/std (F_vol)\n+ lag entropy stats\n-> logit_null (swap state 31)", fc="#f9ebea", ec="#922b21")
    _box(ax, 8.98, 0.75, 2.35, 1.45, "Peak-Confidence Pool\n+ Cross-Lag Attention", "Peak/margin/entropy weights\n1-layer lag Transformer\n[31, C=64] -> logits_lag", fc="#f2f4f4", ec="#2c3e50")

    _arrow(ax, 8.52, 2.75, 8.96, 3.25)
    _arrow(ax, 8.52, 2.10, 8.96, 1.50)

    # Column 5: 32-State Posterior Outputs
    _box(ax, 11.80, 2.60, 2.20, 1.55, "32-State Lag-or-Null\nBayesian Log-Odds", "S = lse(|d|<=1)\n  - lse(|d|>=3 U NULL)\nSync vs Shift + Swap", fc="#fdedec", ec="#c0392b")
    _box(ax, 11.80, 0.70, 2.20, 1.35, "40ms Offset Estimator", "d_hat = argmax_d logits_lag\n[-15, +15] frames\nMulti-positive CE", fc="#eafaf1", ec="#1e8449")

    _arrow(ax, 11.35, 3.32, 11.78, 3.45)
    _arrow(ax, 11.35, 1.85, 11.78, 2.95)
    _arrow(ax, 11.35, 1.35, 11.78, 1.35)

    ax.text(7.1, 5.10, "ArticSync-ACV Architecture: MultiVSR-LoRA, 3D Cost-Volume Deconvolution, and 32-State Posterior",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#111111")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_11lang(lb_b1: pd.DataFrame, lb_zs: pd.DataFrame, out_path: Path, flagship: str = "ArticSync-ACV-FT"):
    """Compare 11 languages across VoxBlink2 Split-B1 (5 langs) and ZeroShot-6Lang (6 langs) at 1% 5f-Shift FAR."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=220)
    plt.rcParams.update({"font.size": 9.2})

    sub_b1 = lb_b1[lb_b1["cond"] == "v_null"].set_index("arm")
    if flagship not in sub_b1.index:
        flagship = "ArticSync-ACV"
    langs_b1 = ["en", "hi", "ja", "ko", "zh"]
    lbl_b1 = ["EN", "HI", "JA", "KO (unseen)", "ZH (unseen)"]

    models = [
        ("stock_syncnet", "SyncNet-v2", "#8c969e"),
        ("avh_base_en", "AV-HuBERT Base", "#762a83"),
        ("synchformer_as_p0", "Synchformer-AS p(0)", "#e67e22"),
        ("ArticSync-ACV-ENJA", "ArticSync-ACV (EN+JA)", "#27ae60"),
        (flagship, f"{flagship}", "#c0392b"),
    ]
    x = np.arange(len(langs_b1))
    w = 0.16
    for i, (arm, lbl, col) in enumerate(models):
        if arm not in sub_b1.index:
            continue
        vals = [float(sub_b1.loc[arm, f"mfrr_sh5_1pct_{l}"]) if f"mfrr_sh5_1pct_{l}" in sub_b1.columns else float(sub_b1.loc[arm, f"frr_sh5_{l}"]) for l in langs_b1]
        ax1.bar(x + (i - 2) * w, vals, width=w, color=col, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbl_b1)
    ax1.set_ylabel("Matched FRR @ 1% 5f-Shift FAR (%) [lower better]")
    ax1.set_title("A. Held-Out VoxBlink2 Split-B1 (1,816 clips, 965 speakers)", fontsize=10.5)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.0)

    sub_zs = lb_zs[lb_zs["cond"] == "v_null"].set_index("arm")
    langs_zs = ["en", "es", "pt", "ru", "ar", "fr"]
    lbl_zs = ["EN", "ES (unseen)", "PT (unseen)", "RU (unseen)", "AR (unseen)", "FR (unseen)"]
    x2 = np.arange(len(langs_zs))
    for i, (arm, lbl, col) in enumerate(models):
        if arm not in sub_zs.index:
            continue
        vals = [float(sub_zs.loc[arm, f"mfrr_sh5_1pct_{l}"]) if f"mfrr_sh5_1pct_{l}" in sub_zs.columns else float(sub_zs.loc[arm, f"frr_sh5_{l}"]) for l in langs_zs]
        ax2.bar(x2 + (i - 2) * w, vals, width=w, color=col, label=lbl)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbl_zs)
    ax2.set_ylabel("Matched FRR @ 1% 5f-Shift FAR (%) [lower better]")
    ax2.set_title("B. Zero-Shot 6-Language Holdout (730 clips, 609 speakers)", fontsize=10.5)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_operating_frontier(lb_b1: pd.DataFrame, out_path: Path):
    """Dual matched-FAR Pareto frontier and Shift Precision vs Offset MAE."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3), dpi=220)
    sub = lb_b1[lb_b1["cond"] == "v_null"].set_index("arm")

    specs = [
        ("ArticSync-ACV-FT", "#c0392b", "*", 130, "ArticSync-ACV-FT"),
        ("ArticSync-ACV", "#e74c3c", "o", 80, "ArticSync-ACV"),
        ("ArticSync-ACV-NoAug", "#16a085", "^", 70, "ArticSync-ACV-NoAug"),
        ("ArticSync-ACV-EN", "#2980b9", "s", 65, "ArticSync-ACV-EN"),
        ("BiEncoder-1D", "#8e44ad", "d", 65, "BiEncoder-1D"),
        ("ArticSync-CCA", "#f39c12", "P", 70, "ArticSync-CCA (CPU)"),
        ("synchformer_as_p0", "#e67e22", "v", 75, "Synchformer-AS p(0)"),
        ("avh_base_en", "#762a83", "D", 70, "AV-HuBERT Base"),
        ("delta_cos", "#34495e", "X", 65, "SyncNet DeltaCos"),
        ("stock_syncnet", "#7f8c8d", "X", 65, "SyncNet-v2"),
    ]
    for arm, col, mk, sz, lbl in specs:
        if arm not in sub.index:
            continue
        r = sub.loc[arm]
        ax1.scatter([r["mfrr_swap_1pct"]], [r["mfrr_sh5_1pct"]], c=col, marker=mk, s=sz, zorder=4)
        ax1.annotate(lbl, (r["mfrr_swap_1pct"], r["mfrr_sh5_1pct"]), xytext=(5, 4), textcoords="offset points", fontsize=8.0)

        if "off_rel_mae_ms" in r and np.isfinite(r["off_rel_mae_ms"]):
            ax2.scatter([r["off_rel_mae_ms"]], [r["auc_sh5"]], c=col, marker=mk, s=sz, zorder=4)
            ax2.annotate(lbl, (r["off_rel_mae_ms"], r["auc_sh5"]), xytext=(5, 4), textcoords="offset points", fontsize=8.0)

    ax1.set_xlabel("Clean Matched FRR @ 1% Swap FAR (%) [lower better]")
    ax1.set_ylabel("Clean Matched FRR @ 1% 5f-Shift FAR (%) [lower better]")
    ax1.set_title("A. Matched-FAR Operating Frontier on Split-B1", fontsize=10.5)
    ax1.grid(True, alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xlabel("Relative Offset Tracking MAE (ms) [lower better]")
    ax2.set_ylabel("In-Sync vs +-5f Shift AUC [higher better]")
    ax2.set_title("B. Temporal Shift Precision vs Offset MAE (ms)", fontsize=10.5)
    ax2.grid(True, alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_bilingual_and_ablations(bil_df: pd.DataFrame, lb_b1: pd.DataFrame, lat_df: pd.DataFrame, out_bil: Path, out_abl: Path, flagship: str = "ArticSync-ACV-FT"):
    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=220)
    pairs = ["hi_vs_en", "ja_vs_en", "ko_vs_en", "zh_vs_en"]
    lbls = ["HI vs EN\n(same spk)", "JA vs EN\n(same spk)", "KO vs EN\n(same spk)", "ZH vs EN\n(same spk)"]
    arms = [
        ("stock_syncnet", "SyncNet-v2", "#8c969e"),
        ("avh_base_en", "AV-HuBERT Base", "#762a83"),
        ("synchformer_as_p0", "Synchformer-AS p(0)", "#e67e22"),
        ("ArticSync-ACV-ENJA", "ArticSync-ACV-ENJA", "#27ae60"),
        (flagship, flagship, "#c0392b"),
    ]
    x = np.arange(len(pairs))
    w = 0.16
    pv = bil_df.pivot(index="arm", columns="pair", values="delta_frr_sh5_pp")
    for i, (arm, lbl, col) in enumerate(arms):
        if arm not in pv.index:
            continue
        vals = [float(pv.loc[arm, p]) if p in pv.columns else 0.0 for p in pairs]
        ax.bar(x + (i - 2) * w, vals, width=w, color=col, label=lbl)
    ax.axhline(0.0, color="#333333", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Within-Speaker Non-EN - EN FRR Gap (pp) [0 = unbiased]")
    ax.set_title("Within-Speaker Bilingual Control (131 Speakers, Zero Mic/Camera Confound)", fontsize=10.5)
    ax.grid(True, axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(out_bil, dpi=220)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), dpi=220)
    sub = lb_b1[lb_b1["cond"] == "v_null"].set_index("arm")
    abl_arms = [
        "ArticSync-ACV-FT",
        "ArticSync-ACV",
        "ArticSync-ACV-NoAug",
        "ArticSync-ACV-NoPeakPool",
        "ArticSync-ACV-NoNullHead",
        "ArticSync-ACV-NoDeconv",
        "ArticSync-ACV-ENJA",
        "ArticSync-ACV-EN",
        "ArticSync-ACV-Lite",
        "BiEncoder-1D",
        "ArticSync-CCA",
    ]
    kept = [a for a in abl_arms if a in sub.index]
    y = np.arange(len(kept))
    vals_hi = [float(sub.loc[a, "mfrr_sh5_1pct_hi"]) for a in kept]
    vals_pl = [float(sub.loc[a, "mfrr_sh5_1pct"]) for a in kept]
    ax1.barh(y - 0.18, vals_pl, height=0.35, color="#3288bd", label="Pooled 5-Lang Matched FRR@1%Shift")
    ax1.barh(y + 0.18, vals_hi, height=0.35, color="#d73027", label="Hindi Matched FRR@1%Shift")
    ax1.set_yticks(y)
    ax1.set_yticklabels(kept)
    ax1.invert_yaxis()
    ax1.set_xlabel("Split-B1 Clean Matched FRR @ 1% 5f-Shift FAR (%) [lower better]")
    ax1.set_title("A. Architecture Ladder and Component Ablations", fontsize=10.5)
    ax1.grid(True, axis="x", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.0)

    if not lat_df.empty:
        lat_d = lat_df.set_index("tier")
        tiers = [t for t in ("BiEncoder-1D", "ArticSync-ACV-Lite", "ArticSync-ACV", "ArticSync-ACV-FT") if t in lat_d.index]
        for t in tiers:
            if t not in sub.index:
                continue
            frr = float(sub.loc[t, "mfrr_sh5_1pct"])
            ms = float(lat_d.loc[t, "ms_per_clip"])
            ax2.scatter([ms], [frr], s=95, label=f"{t} ({ms:.2f} ms, {int(lat_d.loc[t,'trainable_params']):,} params)")
        ax2.set_xlabel("Adapter + Head Latency (ms / 4s clip, CUDA)")
        ax2.set_ylabel("Pooled Matched FRR @ 1% 5f-Shift FAR (%)")
        ax2.set_title("B. Accuracy vs Compute Tier", fontsize=10.5)
        ax2.grid(True, alpha=0.25)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.legend(loc="best", fontsize=8.0)
    plt.tight_layout()
    plt.savefig(out_abl, dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="/scratch/tanmay.mohan.ug24/indicsync_v2/articsync_v3/results_holdout")
    ap.add_argument("--out_dir", default="/scratch/tanmay.mohan.ug24/indicsync_v2/articsync_v3/figures")
    ap.add_argument("--flagship", default="ArticSync-ACV-FT")
    ap.add_argument("--arch_only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_architecture(out_dir / "fig1_architecture.png")
    if args.arch_only:
        print("WROTE fig1_architecture.png")
        return

    res = Path(args.results_dir)
    lb = pd.read_csv(res / "leaderboard_holdout.csv")
    lb_b1 = lb[lb["dataset"] == "vb2_b1"]
    lb_zs = lb[lb["dataset"] == "zeroshot_6lang"]
    bil = pd.read_csv(res / "bilingual_within_speaker.csv")
    lat = pd.read_csv(res / "latency_tiers.csv")

    plot_11lang(lb_b1, lb_zs, out_dir / "fig2_11lang_sota.png", flagship=args.flagship)
    plot_operating_frontier(lb_b1, out_dir / "fig3_operating_frontier.png")
    plot_bilingual_and_ablations(bil, lb_b1, lat, out_dir / "fig4_bilingual_causal.png", out_dir / "fig5_ablations_compute.png", flagship=args.flagship)
    print("WROTE all 5 publication figures")


if __name__ == "__main__":
    main()
