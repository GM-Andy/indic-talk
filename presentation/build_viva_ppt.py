"""Build ArticSync_Viva.pptx with live dev benchmark charts and crisp rendered equations."""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "research/factorsync/results/articsync_v3/leaderboard_dev.csv"
FIG_DIR = ROOT / "research/factorsync/figures"
OUT_PPTX = Path(__file__).resolve().parent / "ArticSync_Viva.pptx"
ASSETS_DIR = Path(r"C:\Users\tanma\.gemini\antigravity\brain\b782bc97-fc7a-4aae-be0c-1ba40fdd59b7\scratch\viva_assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Color Palette
C_NAVY = "#0F2942"
C_TEAL = "#0F766E"
C_TEAL_LIGHT = "#E6F4F1"
C_TERRA = "#C2410C"
C_TERRA_LIGHT = "#FFF1EB"
C_BG = "#FAFAF8"
C_CARD = "#FFFFFF"
C_CARD_ALT = "#F1F5F9"
C_BORDER = "#CBD5E1"
C_INK = "#1E293B"
C_MUTED = "#475569"

RGB_NAVY = RGBColor(0x0F, 0x29, 0x42)
RGB_TEAL = RGBColor(0x0F, 0x76, 0x6E)
RGB_TEAL_LIGHT = RGBColor(0xE6, 0xF4, 0xF1)
RGB_TERRA = RGBColor(0xC2, 0x41, 0x0C)
RGB_TERRA_LIGHT = RGBColor(0xFF, 0xF1, 0xEB)
RGB_BG = RGBColor(0xFA, 0xFA, 0xF8)
RGB_CARD = RGBColor(0xFF, 0xFF, 0xFF)
RGB_CARD_ALT = RGBColor(0xF1, 0xF5, 0xF9)
RGB_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
RGB_INK = RGBColor(0x1E, 0x29, 0x3B)
RGB_MUTED = RGBColor(0x47, 0x55, 0x69)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RGB_BLUE_LIGHT = RGBColor(0xEB, 0xF3, 0xFA)
RGB_AMBER = RGBColor(0xB4, 0x53, 0x09)
RGB_AMBER_LIGHT = RGBColor(0xFE, 0xF3, 0xC7)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["mathtext.fontset"] = "dejavusans"


def _draw_box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=C_BORDER, lw=1.6, title_color=C_NAVY, body_color=C_INK, title_fs=11, body_fs=9.2, ls="-"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center", fontsize=body_fs, color=body_color, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_color)


def _draw_arrow(ax, x1, y1, x2, y2, color=C_MUTED, lw=1.8):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color, linewidth=lw, shrinkA=2, shrinkB=2,
    )
    ax.add_patch(arr)


def render_eq(filename: str, latex: str, figsize=(6.0, 0.72), fontsize=13.5, color=C_NAVY, bg="none") -> Path:
    out = ASSETS_DIR / filename
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    ax.axis("off")
    if bg != "none":
        fig.patch.set_facecolor(bg)
    ax.text(0.5, 0.5, latex, ha="center", va="center", fontsize=fontsize, color=color, transform=ax.transAxes)
    plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05, transparent=(bg == "none"))
    plt.close(fig)
    return out


def make_slide2_io() -> Path:
    out = ASSETS_DIR / "slide2_io.png"
    fig, ax = plt.subplots(figsize=(11.8, 3.85), dpi=300)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # Inputs
    _draw_box(
        ax, 0.2, 2.25, 3.1, 1.35,
        "Visual Stream (Lips)",
        "25 fps RGB face crop (224x224)\n60 to 150 frames (2.4 s to 6.0 s)",
        fc="#FFFFFF", ec=C_NAVY, lw=1.8, title_fs=11.5, body_fs=9.5,
    )
    _draw_box(
        ax, 0.2, 0.45, 3.1, 1.35,
        "Acoustic Stream (Speech)",
        "16 kHz mono audio waveform\nZero-centered normalized float",
        fc="#FFFFFF", ec=C_NAVY, lw=1.8, title_fs=11.5, body_fs=9.5,
    )

    # Model
    _draw_box(
        ax, 4.15, 0.70, 3.65, 2.65,
        "ArticSync-ACV-Lite",
        "Frozen MultiVSR + MMS-300M\nMulti-Head Cost Volume [16, Tq, 31]\n3x Lag-Equivariant 2D Deconv\nPeak Pool + 2D-Texture Null Head",
        fc=C_TEAL_LIGHT, ec=C_TEAL, lw=2.3, title_color=C_TEAL, title_fs=13.0, body_fs=9.6,
    )

    # Outputs
    _draw_box(
        ax, 8.45, 2.25, 3.40, 1.35,
        "1. Sync Log-Odds S_sync(v, a)",
        "Real scalar score rejecting both\nwrong-speaker swaps & >=3f shifts",
        fc="#FFFFFF", ec=C_TEAL, lw=1.8, title_color=C_TEAL, title_fs=10.2, body_fs=9.2,
    )
    _draw_box(
        ax, 8.45, 0.45, 3.40, 1.35,
        "2. Discrete Frame Offset d_hat",
        "40 ms grid over [-15, +15] frames\n([-600 ms, +600 ms] shift range)",
        fc="#FFFFFF", ec=C_TEAL, lw=1.8, title_color=C_TEAL, title_fs=10.2, body_fs=9.2,
    )

    _draw_arrow(ax, 3.35, 2.92, 4.10, 2.35, color=C_NAVY, lw=2.0)
    _draw_arrow(ax, 3.35, 1.12, 4.10, 1.70, color=C_NAVY, lw=2.0)
    _draw_arrow(ax, 7.85, 2.35, 8.40, 2.92, color=C_TEAL, lw=2.0)
    _draw_arrow(ax, 7.85, 1.70, 8.40, 1.12, color=C_TEAL, lw=2.0)

    plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def make_slide6_arch() -> Path:
    out = ASSETS_DIR / "slide6_acv_arch.png"
    fig, ax = plt.subplots(figsize=(13.6, 4.7), dpi=300)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    fig.patch.set_facecolor(C_BG)

    # Col 1: Encoders
    _draw_box(
        ax, 0.15, 2.75, 2.75, 1.65,
        "MultiVSR (Frozen)",
        "VTP + 12L Transformer\n[B, T, 768] at 25 Hz\n(ACV-FT: r=16 LoRA, 2.65M)",
        fc="#EBF3FA", ec="#2563EB", lw=1.7, title_fs=9.8, body_fs=8.0,
    )
    _draw_box(
        ax, 0.15, 0.45, 2.75, 1.65,
        "MMS-300M L15 (Frozen)",
        "Multilingual speech encoder\nInterpolated to [B, T, 1024]\n(1,100+ languages)",
        fc="#FFF4EB", ec="#D97706", lw=1.7, title_color="#9A3412", title_fs=9.6, body_fs=8.0,
    )

    # Col 2: Stems
    _draw_box(
        ax, 3.35, 2.82, 2.65, 1.50,
        "Delta-RMS + Visual Stem",
        "Linear -> DWConv1d(k=3)\nz_v: [B, T, H=16, d=16]\nL2 normalized per head",
        fc="#FFFFFF", ec=C_NAVY, lw=1.5, title_fs=8.6, body_fs=7.8,
    )
    _draw_box(
        ax, 3.35, 0.52, 2.65, 1.50,
        "Delta-RMS + Audio Stem",
        "Linear -> DWConv1d(k=3)\nz_a: [B, T, H=16, d=16]\nL2 normalized per head",
        fc="#FFFFFF", ec=C_NAVY, lw=1.5, title_fs=8.6, body_fs=7.8,
    )

    # Col 3: Cost Volume + Deconv
    _draw_box(
        ax, 6.40, 1.00, 3.08, 2.85,
        "Cost Volume + 2D Deconv",
        "V_{h,t,d} = <z_{v,t,h}, z_{a,t+d,h}>\nV: [16, Tq, 31] (d in -15..+15)\nStem 3x3 + 3x ACVDeconv2D\n(3x3 + 1x3 dil=2 lag contrast)\nOutput F_vol: [64, Tq, 31]",
        fc=C_TEAL_LIGHT, ec=C_TEAL, lw=2.1, title_color=C_TEAL, title_fs=9.4, body_fs=7.4,
    )

    # Col 4: Upper Null Head, Lower Peak Pool + Lag Attn
    _draw_box(
        ax, 9.90, 2.75, 2.55, 1.65,
        "2D-Texture Null Head",
        "Global max, mean, std(F_vol)\n+ lag max, mean, -entropy\n-> logit_null (State 31)",
        fc=C_TERRA_LIGHT, ec=C_TERRA, lw=1.7, title_color=C_TERRA, title_fs=9.3, body_fs=7.8,
    )
    _draw_box(
        ax, 9.90, 0.45, 2.55, 1.90,
        "Peak Pool + Lag Attn",
        "Weights from peak, margin,\n-entropy(p_u) -> [64, 31]\n1L Lag Transformer -> [31]",
        fc="#FFFFFF", ec=C_NAVY, lw=1.7, title_fs=9.3, body_fs=7.8,
    )

    # Col 5: Bayesian Outputs
    _draw_box(
        ax, 12.95, 2.45, 2.08, 1.95,
        "Bayesian Log-Odds",
        "LogMeanExp |d|<=2\nvs LogMeanExp |d|>=4\nunion NULL (swap)\n-> S_sync(v, a)",
        fc=C_TEAL_LIGHT, ec=C_TEAL, lw=2.0, title_color=C_TEAL, title_fs=9.3, body_fs=7.8,
    )
    _draw_box(
        ax, 12.95, 0.45, 2.08, 1.60,
        "40 ms Offset d_hat",
        "argmax_d logits_lag\nin [-15, +15] frames\nMAE < 7 ms on dev",
        fc="#ECFDF5", ec="#059669", lw=1.7, title_color="#065F46", title_fs=9.3, body_fs=7.8,
    )

    # Arrows (clean gaps between columns)
    _draw_arrow(ax, 2.94, 3.57, 3.31, 3.57, color=C_NAVY)
    _draw_arrow(ax, 2.94, 1.27, 3.31, 1.27, color=C_NAVY)
    _draw_arrow(ax, 6.04, 3.45, 6.36, 2.85, color=C_NAVY)
    _draw_arrow(ax, 6.04, 1.35, 6.36, 1.95, color=C_NAVY)
    _draw_arrow(ax, 9.52, 3.05, 9.86, 3.50, color=C_TERRA)
    _draw_arrow(ax, 9.52, 1.90, 9.86, 1.45, color=C_NAVY)
    _draw_arrow(ax, 12.49, 3.55, 12.91, 3.55, color=C_TERRA)
    _draw_arrow(ax, 12.49, 1.75, 12.91, 2.85, color=C_NAVY)
    _draw_arrow(ax, 12.49, 1.22, 12.91, 1.22, color="#059669")

    plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


def make_slide7_costvol_intuition() -> Path:
    out = ASSETS_DIR / "slide7_costvol_intuition.png"
    rng = np.random.default_rng(7)
    T, L = 40, 31
    lags = np.arange(-15, 16)
    speech_energy = 0.35 + 0.65 * np.maximum(0, np.sin(np.linspace(0, 4.5 * np.pi, T)))[:, None]

    # Sync ridge at d=0
    sync = 0.08 * rng.normal(size=(T, L)) + speech_energy * np.exp(-0.5 * ((lags[None, :] - 0.0) / 1.4) ** 2)
    # 5-frame shift ridge at d=+5
    shift5 = 0.08 * rng.normal(size=(T, L)) + speech_energy * np.exp(-0.5 * ((lags[None, :] - 5.0) / 1.4) ** 2)
    # Swap speckle
    swap = 0.14 * rng.normal(size=(T, L)) + 0.18 * rng.uniform(0, 1, size=(T, L))

    fig, axes = plt.subplots(1, 3, figsize=(6.2, 3.6), dpi=300, sharey=True)
    fig.patch.set_facecolor(C_BG)
    panels = [
        (sync, "In-Sync (d = 0)", C_TEAL),
        (shift5, "5-Frame Shift (d = +5)", C_TERRA),
        (swap, "Wrong Speaker (Swap)", C_MUTED),
    ]
    for idx, (mat, ttl, col) in enumerate(panels):
        ax = axes[idx]
        ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=-0.1, vmax=1.05, extent=[-15, 15, T, 0])
        ax.axvline(0, color="#0F2942", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_title(ttl, fontsize=9.8, fontweight="bold", color=col, pad=6)
        ax.set_xlabel("Lag d (frames)", fontsize=8.5, color=C_INK)
        ax.set_xticks([-15, -5, 0, 5, 15])
        ax.tick_params(labelsize=8, colors=C_INK)
    axes[0].set_ylabel("Time Frame t", fontsize=8.8, color=C_INK)
    fig.suptitle("Conceptual 2D Cost Volume V(t, d) Before Temporal Pooling", fontsize=10.5, fontweight="bold", color=C_NAVY, y=0.99)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def make_slide10_bench_chart(df: pd.DataFrame) -> Path:
    out = ASSETS_DIR / "slide10_sota_bench.png"
    conds = ["v_null", "v_crf34", "v_fps8", "v_occ75"]
    cond_labels = ["Clean", "CRF-34\n(unseen)", "8 fps", "75% Mouth\nOcc"]
    models = [
        ("ArticSync-ACV-Lite", "ArticSync-ACV-Lite (Ours)", C_TEAL),
        ("BiEncoder-1D", "BiEncoder-1D", "#2563EB"),
        ("ArticSync-CCA", "ArticSync-CCA", "#64748B"),
        ("avh_base_en", "AV-HuBERT Base", "#D97706"),
        ("synchformer_as_p0", "Synchformer-AS p(0)", "#7C3AED"),
        ("delta_cos", "Delta-Cosine", "#94A3B8"),
        ("stock_syncnet", "SyncNet-v2", C_TERRA),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.1, 3.65), dpi=300, sharey=False)
    fig.patch.set_facecolor(C_BG)

    x = np.arange(len(conds))
    w = 0.115
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2.0) * w

    for ax, (ds, title) in zip(axes, [("vb2_dev", "VoxBlink2 Split-A Dev (n=574 clips)"), ("talkvid", "TalkVid (n=577 clips)")]):
        sub = df[df["dataset"] == ds]
        ax.set_facecolor("#FFFFFF")
        for m_idx, (arm, label, color) in enumerate(models):
            vals, errs = [], []
            for c in conds:
                row = sub[(sub["arm"] == arm) & (sub["cond"] == c)]
                v = float(row["mfrr_swap_1pct"].iloc[0])
                sd = row["mfrr_swap_1pct_std"].iloc[0]
                e = float(sd) if pd.notna(sd) and arm == "ArticSync-ACV-Lite" else 0.0
                vals.append(v)
                errs.append(e)
            bars = ax.bar(
                x + offsets[m_idx], vals, width=w * 0.94, color=color, edgecolor="none",
                label=label if ax is axes[0] else None, zorder=3,
                yerr=errs if arm == "ArticSync-ACV-Lite" else None,
                error_kw=dict(ecolor=C_NAVY, lw=1.0, capsize=2, zorder=4),
            )
            if arm == "ArticSync-ACV-Lite":
                for b, v, err in zip(bars, vals, errs):
                    ax.text(b.get_x() + b.get_width() / 2, v + err + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_TEAL)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=C_NAVY, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(cond_labels, fontsize=8.8, color=C_INK)
        ax.grid(axis="y", linestyle="--", alpha=0.45, color=C_BORDER, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8.5, colors=C_INK)
        ax.set_ylim(0, 28 if ds == "vb2_dev" else 14.5)

    axes[0].set_ylabel("Matched 1% Swap FAR: FRR (%)  [lower better]", fontsize=9.0, fontweight="bold", color=C_NAVY)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.08, 1.24), ncol=7, frameon=False, fontsize=8.0, handlelength=1.2, columnspacing=1.0)
    plt.subplots_adjust(wspace=0.14, top=0.79)
    plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def make_slide11_ablations(df: pd.DataFrame) -> Path:
    out = ASSETS_DIR / "slide11_ablations.png"
    sub = df[df["dataset"] == "vb2_dev"]
    arms = [
        ("ArticSync-CCA", "ArticSync-CCA (Linear Floor)"),
        ("ArticSync-ACV-NoDeconv", "No 2D Deconv (1x1 only)"),
        ("ArticSync-ACV-EN", "English-Only Training"),
        ("ArticSync-ACV-NoPeakPool", "No Peak-Confidence Pool"),
        ("ArticSync-ACV-NoAug", "No Degraded Augmentation"),
        ("ArticSync-ACV-NoNullHead", "No 2D-Texture Null Head"),
        ("ArticSync-ACV", "Dual-Stream (+VTP)"),
        ("ArticSync-ACV-Lite", "ArticSync-ACV-Lite (Locked)"),
    ]
    labels, clean_v, crf_v = [], [], []
    for arm, lbl in arms:
        r_c = sub[(sub["arm"] == arm) & (sub["cond"] == "v_null")].iloc[0]
        r_d = sub[(sub["arm"] == arm) & (sub["cond"] == "v_crf34")].iloc[0]
        labels.append(lbl)
        clean_v.append(float(r_c["mfrr_swap_1pct"]))
        crf_v.append(float(r_d["mfrr_swap_1pct"]))

    y = np.arange(len(arms))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.0, 4.7), dpi=300)
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor("#FFFFFF")

    colors_clean = [C_NAVY if a != "ArticSync-ACV-Lite" else C_TEAL for a, _ in arms]
    colors_crf = ["#CBD5E1" if a != "ArticSync-ACV-Lite" else "#5EEAD4" for a, _ in arms]
    edge_crf = [C_MUTED if a != "ArticSync-ACV-Lite" else C_TEAL for a, _ in arms]

    b1 = ax.barh(y + h / 2, clean_v, height=h, color=colors_clean, label="Clean FRR (%)", zorder=3)
    b2 = ax.barh(y - h / 2, crf_v, height=h, color=colors_crf, edgecolor=edge_crf, linewidth=0.9, label="Unseen CRF-34 FRR (%)", zorder=3)

    for idx, (vc, vd) in enumerate(zip(clean_v, crf_v)):
        fw = "bold" if idx == len(arms) - 1 else "normal"
        col = C_TEAL if idx == len(arms) - 1 else C_INK
        ax.text(vc + 0.15, y[idx] + h / 2, f"{vc:.2f}%", va="center", ha="left", fontsize=8.3, fontweight=fw, color=col)
        ax.text(vd + 0.15, y[idx] - h / 2, f"{vd:.2f}%", va="center", ha="left", fontsize=8.3, fontweight=fw, color=col)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, color=C_INK)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(C_TEAL)
    ax.set_xlim(0, 12.2)
    ax.set_xlabel("Matched 1% Swap FAR: FRR (%) on VB2 Dev  [lower better]", fontsize=9.0, fontweight="bold", color=C_NAVY)
    ax.set_title("Component Ablation Ladder (3-Seed Mean on VB2 Dev)", fontsize=10.8, fontweight="bold", color=C_NAVY, pad=24)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color=C_BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=8.8)
    plt.tight_layout()
    plt.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


# ---------------- PPTX Helpers ----------------

def set_slide_bg(slide, rgb: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb


def add_header(slide, eyebrow: str, title: str, slide_num: int, total_slides: int = 11):
    set_slide_bg(slide, RGB_BG)

    tb_ey = slide.shapes.add_textbox(Inches(0.55), Inches(0.18), Inches(9.5), Inches(0.24))
    p = tb_ey.text_frame.paragraphs[0]
    tb_ey.text_frame.word_wrap = True
    r = p.add_run()
    r.text = eyebrow.upper()
    r.font.name = "Segoe UI"
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.color.rgb = RGB_TEAL

    tb_ti = slide.shapes.add_textbox(Inches(0.55), Inches(0.38), Inches(12.2), Inches(0.46))
    p2 = tb_ti.text_frame.paragraphs[0]
    tb_ti.text_frame.word_wrap = True
    r2 = p2.add_run()
    r2.text = title
    r2.font.name = "Segoe UI"
    r2.font.size = Pt(22)
    r2.font.bold = True
    r2.font.color.rgb = RGB_NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.88), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = RGB_BORDER
    line.line.fill.background()

    # Footer
    tb_f1 = slide.shapes.add_textbox(Inches(0.55), Inches(7.13), Inches(9.0), Inches(0.26))
    pf1 = tb_f1.text_frame.paragraphs[0]
    rf1 = pf1.add_run()
    rf1.text = "ArticSync-ACV  |  Cross-Lingual Audio-Visual Lip-Sync Judge & 40 ms Offset Estimator"
    rf1.font.name = "Segoe UI"
    rf1.font.size = Pt(9.5)
    rf1.font.color.rgb = RGB_MUTED

    tb_f2 = slide.shapes.add_textbox(Inches(11.3), Inches(7.13), Inches(1.48), Inches(0.26))
    pf2 = tb_f2.text_frame.paragraphs[0]
    pf2.alignment = PP_ALIGN.RIGHT
    rf2 = pf2.add_run()
    rf2.text = f"{slide_num} / {total_slides}"
    rf2.font.name = "Segoe UI"
    rf2.font.size = Pt(9.5)
    rf2.font.bold = True
    rf2.font.color.rgb = RGB_NAVY


def add_card(slide, x, y, w, h, title=None, lines=None, fill=RGB_CARD, border=RGB_BORDER, title_color=RGB_NAVY, accent_top=None, title_pt=13.5, body_pt=11.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill
    card.line.color.rgb = border
    card.line.width = Pt(1.0)

    if accent_top is not None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.02), Inches(y + 0.02), Inches(w - 0.04), Inches(0.06))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_top
        bar.line.fill.background()

    top_pad = 0.14 if accent_top is not None else 0.10
    if title:
        tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + top_pad), Inches(w - 0.32), Inches(0.36))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.name = "Segoe UI"
        r.font.size = Pt(title_pt)
        r.font.bold = True
        r.font.color.rgb = title_color

    if lines:
        y_body = y + top_pad + (0.36 if title else 0.02)
        tb2 = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y_body), Inches(w - 0.32), Inches(h - (y_body - y) - 0.10))
        tf2 = tb2.text_frame
        tf2.word_wrap = True
        tf2.margin_left = tf2.margin_right = tf2.margin_top = tf2.margin_bottom = 0
        for i, txt in enumerate(lines):
            p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
            p.space_after = Pt(4)
            r = p.add_run()
            r.text = txt
            r.font.name = "Segoe UI"
            r.font.size = Pt(body_pt)
            r.font.color.rgb = RGB_INK


def style_cell(cell, text, font_pt=10.8, bold=False, color=RGB_INK, fill=None, align=PP_ALIGN.LEFT):
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(0.09)
    cell.margin_right = Inches(0.09)
    cell.margin_top = Inches(0.05)
    cell.margin_bottom = Inches(0.05)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = "Segoe UI"
    r.font.size = Pt(font_pt)
    r.font.bold = bold
    r.font.color.rgb = color


def add_img_fit(slide, path: Path, x, y, w, h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    box_ratio = w / h
    img_ratio = iw / ih
    if img_ratio > box_ratio:
        fw = w
        fh = w / img_ratio
        fx = x
        fy = y + (h - fh) / 2.0
    else:
        fh = h
        fw = h * img_ratio
        fy = y
        fx = x + (w - fw) / 2.0
    slide.shapes.add_picture(str(path), Inches(fx), Inches(fy), Inches(fw), Inches(fh))


def build_deck():
    df = pd.read_csv(CSV_PATH)

    # Render figures & equations
    p_io = make_slide2_io()
    p_arch = make_slide6_arch()
    p_cvol = make_slide7_costvol_intuition()
    p_sota = make_slide10_bench_chart(df)
    p_ablation = make_slide11_ablations(df)

    eq_syncnet = render_eq("eq_syncnet.png", r"$L_{\mathrm{SyncNet}} = y\,\|v - a\|_2^2 + (1-y)\max(0,\, m - \|v - a\|_2)^2$", figsize=(5.4, 0.55), fontsize=12.5)
    eq_avh = render_eq("eq_avh.png", r"$L_{\mathrm{AVH}} = -\sum_{t \in M} \log p(z_t \mid \tilde{V}, \tilde{A})$   (LRS3 English clusters)", figsize=(5.4, 0.55), fontsize=12.5)
    eq_synch = render_eq("eq_synch.png", r"$L_{\mathrm{Synch}} = -\sum_{c=-10}^{+10} \mathbf{1}[c=c^*]\log\mathrm{softmax}(z)_c$   (score by $p(0)$)", figsize=(5.4, 0.55), fontsize=12.5)

    eq_vol = render_eq("eq_vol.png", r"$V_{h,t,d} = \langle z_{v,t,h},\, z_{a,t+d,h} \rangle,\quad H=16,\; d \in [-15,+15]$", figsize=(5.6, 0.55), fontsize=12.5, color=C_TEAL)
    eq_deconv = render_eq("eq_deconv.png", r"$F^{(l+1)} = F^{(l)} + \mathrm{GELU}\!\left(\mathrm{GN}\!\left(\mathrm{Conv}_{3\times 3}(F^{(l)}) + \mathrm{Conv}_{1\times 3,\,\mathrm{dil}=2}(F^{(l)})\right)\right)$", figsize=(5.8, 0.60), fontsize=11.5)
    eq_pool = render_eq("eq_pool.png", r"$w_t = \mathrm{softmax}\!\left(g([m_t,\, m_t-\bar{u}_t,\, -H(p_t),\, \max_d F_{\mathrm{vol}}])\right)$", figsize=(5.5, 0.58), fontsize=12.0)
    eq_null = render_eq("eq_null.png", r"$L_{\mathrm{null}} = \mathrm{MLP}\!\left([\max F_{\mathrm{vol}},\, \bar{F}_{\mathrm{vol}},\, \sigma(F_{\mathrm{vol}}),\, \max L,\, \bar{L},\, -H(p_{\mathrm{lag}})]\right)$", figsize=(5.7, 0.58), fontsize=11.0, color=C_TERRA)
    eq_logodds = render_eq("eq_logodds.png", r"$S_{\mathrm{sync}} = \left(\mathrm{lse}_{|d|\leq 2}\, L_d - \log K_{\mathrm{in}}\right) - \mathrm{logaddexp}\!\left(\mathrm{lse}_{|d|\geq 4}\, L_d - \log K_{\mathrm{out}},\, L_{\mathrm{null}}\right)$", figsize=(11.2, 0.62), fontsize=12.5, color=C_TEAL)
    eq_losses = render_eq("eq_losses.png", r"$\mathcal{L} = \lambda_f \mathcal{L}_{\mathrm{frame}} + \lambda_p \mathcal{L}_{\mathrm{post}}^{(32)} + \lambda_o \mathcal{L}_{\mathrm{logodds}} + \lambda_d \mathcal{L}_{\mathrm{deg}}(8\mathrm{fps, fade})$", figsize=(10.5, 0.62), fontsize=13.5, color=C_NAVY)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------- SLIDE 1: TITLE ----------
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, RGB_NAVY)

    accent_line = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.45), Inches(1.4), Inches(0.08))
    accent_line.fill.solid()
    accent_line.fill.fore_color.rgb = RGBColor(0x2D, 0xD4, 0xBF)
    accent_line.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.85), Inches(1.75), Inches(11.6), Inches(1.1))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "ArticSync-ACV"
    r.font.name = "Segoe UI"
    r.font.size = Pt(44)
    r.font.bold = True
    r.font.color.rgb = RGB_WHITE

    tb2 = s1.shapes.add_textbox(Inches(0.85), Inches(2.65), Inches(11.4), Inches(1.1))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    r2 = p2.add_run()
    r2.text = "Cross-Lingual Audio-Visual Lip-Sync Judge via 2D Articulatory Cost Volumes\nand Calibrated 32-State Bayesian Log-Odds"
    r2.font.name = "Segoe UI"
    r2.font.size = Pt(21)
    r2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    metrics_s1 = [
        ("4.04% FRR", "VB2 Dev Clean @ 1% Swap FAR\n(vs 7.55% AV-HuBERT, 15.11% SyncNet-v2)"),
        ("11 Languages", "7 Strictly Unseen in Training\n+ 131 Bilingual Same-Speaker Controls"),
        ("40 ms Grid", "31 Discrete Frame Lags + NULL State\n98.97% +-1f Relative Offset Accuracy"),
    ]
    for i, (big, sub) in enumerate(metrics_s1):
        cx = 0.85 + i * 3.95
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(cx), Inches(4.55), Inches(3.65), Inches(1.55))
        card.adjustments[0] = 0.05
        card.fill.solid()
        card.fill.fore_color.rgb = RGBColor(0x16, 0x38, 0x57)
        card.line.color.rgb = RGBColor(0x2D, 0xD4, 0xBF)
        card.line.width = Pt(1.2)
        tbc = s1.shapes.add_textbox(Inches(cx + 0.20), Inches(4.70), Inches(3.25), Inches(1.25))
        tfc = tbc.text_frame
        tfc.word_wrap = True
        pc1 = tfc.paragraphs[0]
        rc1 = pc1.add_run()
        rc1.text = big
        rc1.font.name = "Segoe UI"
        rc1.font.size = Pt(23)
        rc1.font.bold = True
        rc1.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
        pc2 = tfc.add_paragraph()
        pc2.space_before = Pt(4)
        rc2 = pc2.add_run()
        rc2.text = sub
        rc2.font.name = "Segoe UI"
        rc2.font.size = Pt(11.5)
        rc2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    tbf = s1.shapes.add_textbox(Inches(0.85), Inches(6.60), Inches(11.5), Inches(0.4))
    pf = tbf.text_frame.paragraphs[0]
    rf = pf.add_run()
    rf.text = "Course Project Viva  |  Locked Dev Architecture: ArticSync-ACV-Lite (MultiVSR + MMS-300M -> ACV-Net)"
    rf.font.name = "Segoe UI"
    rf.font.size = Pt(12)
    rf.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    # ---------- SLIDE 2: INTRODUCTION (30s) ----------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Introduction (0:00 - 0:30)", "Problem Formulation: Direct Input-to-Output Mapping", 2)
    add_img_fit(s2, p_io, 0.65, 1.05, 12.03, 3.85)

    add_card(
        s2, 0.55, 5.05, 5.95, 1.85,
        title="Why Two Joint Rejection Modes Matter",
        lines=[
            "Real lip-sync failure happens in two distinct ways: wrong-speaker audio swaps (identity mismatch) and shifted audio (>=3 frames out of sync).",
            "Our model outputs one calibrated scalar S_sync(v, a) that rejects both failure modes, alongside an explicit 40 ms lag estimate d_hat.",
        ],
        accent_top=RGB_TEAL, title_pt=13, body_pt=11.5,
    )
    add_card(
        s2, 6.75, 5.05, 6.03, 1.85,
        title="Deployment Constraint",
        lines=[
            "Real clips vary in language, H.264 compression, frame rate (8 fps), and partial mouth occlusion.",
            "ArticSync-ACV-Lite must remain calibrated under one threshold across languages and degradations without per-language retuning.",
        ],
        accent_top=RGB_NAVY, title_pt=13, body_pt=11.5,
    )

    # ---------- SLIDE 3: DATASET & OBSERVATIONS (30s) ----------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Dataset & Observations (0:30 - 1:00)", "Strict Speaker-Disjoint Partitions Across 11 Languages", 3)

    tbl_shape = s3.shapes.add_table(5, 4, Inches(0.55), Inches(1.12), Inches(7.25), Inches(3.85))
    tbl = tbl_shape.table
    tbl.columns[0].width = Inches(1.55)
    tbl.columns[1].width = Inches(2.55)
    tbl.columns[2].width = Inches(1.20)
    tbl.columns[3].width = Inches(1.95)
    headers = ["Partition", "Sources & Languages", "Size", "Role"]
    for j, htxt in enumerate(headers):
        style_cell(tbl.cell(0, j), htxt, font_pt=11, bold=True, color=RGB_WHITE, fill=RGB_NAVY)

    rows_s3 = [
        ("Pretrained\nBackbones", "MultiVSR (LRS2, LRS3, MultiTalk);\nMMS-300M L15 (1,100+ langs)", "768-d MVSR\n1024-d MMS", "Articulatory visual & multilingual phonetic features"),
        ("Train (Split-A\nOnly)", "MultiTalk (4,096) + VoxBlink2 (2,282)\nEN (2,435), JA (3,087), HI (856)", "6,378 clips\n1,277 spks", "Head + LoRA training; KO, ZH, ES, PT, RU, AR, FR unseen"),
        ("Validation Dev", "TalkVid (577, 5 langs) +\nVoxBlink2 Split-A Dev (574, 4 langs)", "1,151 clips\n592 spks", "Architecture verification & checkpoint freeze"),
        ("Held-Out Test\n(Split-B1 + B2)", "VB2-B1 (1,816, 495 HI) + Bilingual (501)\n+ 6-Lang ZeroShot (730) + LatentSync (240)", "3,287 test\n+1,720 B2", "Single confirmatory pass (Split-B2 sealed)"),
    ]
    for i, row in enumerate(rows_s3, start=1):
        bg = RGB_CARD if i % 2 == 1 else RGB_CARD_ALT
        for j, val in enumerate(row):
            style_cell(tbl.cell(i, j), val, font_pt=10.2, bold=(j == 0), color=(RGB_TEAL if i == 3 and j == 0 else RGB_INK), fill=bg)

    add_card(
        s3, 0.55, 5.15, 7.25, 1.75,
        title="Why Speaker-Disjoint Isolation Required Extra Verification",
        lines=[
            "Every VoxBlink2 speaker hashes deterministically: sha1(raw_spk) % 4 == 3 (~1,720 clips) stays sealed in Split-B2.",
            "Training (sha1 % 2 == 0) has zero overlap with VB2 Dev, Bilingual-B1, or Split-B1; 7 test languages never appear in training.",
        ],
        fill=RGB_TEAL_LIGHT, border=RGB_TEAL, title_color=RGB_TEAL, title_pt=12.5, body_pt=11.0,
    )

    obs_cards = [
        ("Observation 1: Forehead vs Mouth Control",
         "Forehead occlusion stays within 1.4 pp of clean FRR, while 75% mouth occlusion spikes SyncNet-v2 to 25% to 41% FRR. Errors track real lip evidence loss, not codec glitches.",
         RGB_NAVY),
        ("Observation 2: Bilingual Same-Speaker Control",
         "131 speakers recorded in both English and non-English (501 clips) isolate language mismatch from face shape, camera, and room acoustics.",
         RGB_TEAL),
        ("Observation 3: Fair Matched-1%-FAR Scoring",
         "Calibration thresholds drift under blur and 8 fps. Evaluating every model at exact 1% swap FAR and 1% 5-frame shift FAR removes threshold cheating (and fixes Synchformer p(0)).",
         RGB_TERRA),
    ]
    for idx, (ctitle, cbody, ccol) in enumerate(obs_cards):
        add_card(s3, 8.05, 1.12 + idx * 1.97, 4.73, 1.82, title=ctitle, lines=[cbody], accent_top=ccol, title_pt=12.3, body_pt=10.8)

    # ---------- SLIDE 4: ESTABLISH & DIAGNOSE ----------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Establish & Diagnose", "Why Prior Lip-Sync Judges Fail Across Languages and Degradations", 4)
    add_img_fit(s4, FIG_DIR / "fig1_establish_doses.png", 0.55, 1.04, 6.02, 4.30)
    add_img_fit(s4, FIG_DIR / "fig2_diagnose_crossover.png", 6.76, 1.04, 6.02, 4.30)

    add_card(
        s4, 0.55, 5.45, 6.02, 1.50,
        title="Establish: Mouth-Evidence Loss Induces Calibration Excess",
        lines=[
            "Top: Under 8 fps, CRF-34/40 compression, and 75% mouth occlusion, Japanese FRR jumps steeply while Forehead Control stays flat.",
            "Bottom: Standard SyncNet drifts by up to +10 to +14 pp above English; calibration degrades faster on unseen languages.",
        ],
        accent_top=RGB_TERRA, title_pt=12.0, body_pt=10.6,
    )
    add_card(
        s4, 6.76, 5.45, 6.02, 1.50,
        title="Diagnose: Training Distribution Drives Language Bias",
        lines=[
            "Left (5-seed crossover): Training SyncNet-FT strictly on EN vs JA creates a +4.17 pp [+0.67, +7.58] diagonal home-language advantage on VB2 Dev.",
            "Right: AudioSet non-speech pretraining eliminates speech bias (AUC 0.824) at the cost of coarse 0.2 s bins; LRS3 English pretraining retains speech bias.",
        ],
        accent_top=RGB_TEAL, title_pt=12.0, body_pt=10.6,
    )

    # ---------- SLIDE 5: CLOSEST SOTA BASELINES (2 min) ----------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "3. Closest SOTA Baselines (1:00 - 3:00)", "Architectures, Loss Functions, and Structural Failure Modes", 5)

    cards_s5 = [
        ("1. SyncNet-v2 (Dual 5-Frame CNN)",
         "5-frame (96x96) VGG-M lip CNN + 20-frame MFCC audio CNN. Compares unnormalized Euclidean distances across [-15, +15] lags.",
         "Weakness: Feature L2 norms collapse under 8 fps frame drops, compression blur, or unseen phonemes. Also evaluated with Delta-Cosine norm.",
         eq_syncnet, RGB_TERRA),
        ("2. AV-HuBERT Base (LRS3 Masked Clusters)",
         "12-layer Transformer pretrained on LRS3 English via masked audio-visual prediction of K-means phonetic clusters. Scored via unimodal cosine C(d).",
         "Weakness: Strongest baseline on clean English (0% to 2.78% FRR), but non-English phonemes and CRF-34 compression spike FRR to 15.90% on VB2 Dev.",
         eq_avh, RGB_NAVY),
        ("3. Synchformer (AudioSet & LRS3)",
         "MotionFormer video + AST audio sparse segments fused by a 21-class offset Transformer over 0.2 s bins ([-2.0 s, +2.0 s]).",
         "Fair scoring fix: Scored by p(offset=0), not max over {-1,0,+1} (which accepted 99% of 5-frame shifts). Coarse 0.2 s bins miss sub-5f shifts (MAE > 325 ms).",
         eq_synch, RGB_TEAL),
        ("4. Frozen-Backbone Floor: CCA & BiEncoder-1D",
         "ArticSync-CCA fits closed-form regularized CCA (reg=0.05, 2s CPU fit) on frozen MultiVSR+MMS features. BiEncoder-1D adds a learned 1D dot-product MLP.",
         "Takeaway: Linear CCA reaches 6.56% FRR on VB2 Dev (beating AV-HuBERT's 7.55%), proving frozen features are rich, yet 1D collapse leaves CRF-34 robustness behind (6.49%-9.54%).",
         None, RGB_AMBER),
    ]
    coords_s5 = [(0.55, 1.06), (6.78, 1.06), (0.55, 4.06), (6.78, 4.06)]
    for (cx, cy), (ct, desc, weak, eq_img, col) in zip(coords_s5, cards_s5):
        add_card(s5, cx, cy, 6.00, 2.86, title=ct, fill=RGB_CARD, border=RGB_BORDER, accent_top=col, title_pt=13.0)
        tb = s5.shapes.add_textbox(Inches(cx + 0.16), Inches(cy + 0.52), Inches(5.68), Inches(0.88))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = desc
        r.font.name = "Segoe UI"
        r.font.size = Pt(10.8)
        r.font.color.rgb = RGB_INK

        if eq_img is not None:
            add_img_fit(s5, eq_img, cx + 0.22, cy + 1.38, 5.56, 0.52)
            y_w = cy + 1.96
            h_w = 0.80
        else:
            y_w = cy + 1.50
            h_w = 1.24
        tbw = s5.shapes.add_textbox(Inches(cx + 0.16), Inches(y_w), Inches(5.68), Inches(h_w))
        tfw = tbw.text_frame
        tfw.word_wrap = True
        tfw.margin_left = tfw.margin_right = tfw.margin_top = tfw.margin_bottom = 0
        pw = tfw.paragraphs[0]
        rw = pw.add_run()
        rw.text = weak
        rw.font.name = "Segoe UI"
        rw.font.size = Pt(10.4)
        rw.font.color.rgb = RGB_MUTED

    # ---------- SLIDE 6: ARCHITECTURE OVERVIEW ----------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "4. Proposed Architecture (3:00 - 7:00)", "ArticSync-ACV-Lite: Keeping the Full 2D Articulatory Cost Surface", 6)
    add_img_fit(s6, p_arch, 0.55, 1.00, 12.23, 4.35)

    add_card(
        s6, 0.55, 5.45, 3.92, 1.48,
        title="Why Single-Stream ACV-Lite?",
        lines=["Dropping raw 512-d VTP keeps only contextual MultiVSR + MMS, cutting dev seed std by 3.6x (1.09 -> 0.30) and beating dual-stream across 9/9 conditions."],
        fill=RGB_TEAL_LIGHT, border=RGB_TEAL, title_color=RGB_TEAL, title_pt=12.2, body_pt=10.8,
    )
    add_card(
        s6, 4.70, 5.45, 3.92, 1.48,
        title="Core Novelty Over 1D Baselines",
        lines=["1D dot products erase which frames and which articulatory subspaces carry sync. ACV-Net filters the full [16, Tq, 31] time-lag surface in 2D."],
        accent_top=RGB_NAVY, title_pt=12.2, body_pt=10.8,
    )
    add_card(
        s6, 8.85, 5.45, 3.93, 1.48,
        title="Optional MultiVSR-LoRA Tier (ACV-FT)",
        lines=["Rank-16 LoRA adapters (2.65M params across 12 layers) run on cached VTP for GPU fine-tuning without raw video re-decoding."],
        accent_top=RGB_TERRA, title_pt=12.2, body_pt=10.8,
    )

    # ---------- SLIDE 7: COMPONENT DEEP DIVE 1/2 ----------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "4.1 Component Deep Dive (1/2)", "Multi-Head Articulatory Cost Volume & Lag-Equivariant 2D Deconvolution", 7)

    add_card(
        s7, 0.55, 1.06, 5.85, 2.75,
        title="Step A: Delta-RMS + Narrow Stems + Cost Volume",
        lines=[
            "Per-clip Delta-RMS centers and scales each channel over time, removing clip gain and background bias.",
            "Visual and Audio stems (Linear -> DWConv1d(k=3) -> LayerNorm) project into H=16 L2-normalized subspaces (d=16 each).",
            "Cross-correlating every frame t across 31 integer lags d produces V in R^[16, Tq, 31] without throwing away local temporal evidence.",
        ],
        accent_top=RGB_TEAL, title_pt=12.8, body_pt=10.9,
    )
    add_img_fit(s7, eq_vol, 0.72, 3.22, 5.50, 0.50)

    add_card(
        s7, 0.55, 3.95, 5.85, 2.95,
        title="Step B: Lag-Equivariant 2D Deconvolution (ACVDeconvBlock2D)",
        lines=[
            "Stem Conv2d(3x3) lifts 16 heads to 64 channels, followed by 3 residual blocks pairing a 3x3 (time, lag) conv with a 1x3 dilated (d=2) lag conv.",
            "Why this works: real speech exhibits coarticulation smear across +-2 frames; center-surround lag filtering sharpens the diagonal ridge while suppressing flat swap noise.",
            "Zero absolute lag position embeddings preserve exact shift equivariance. Removing Deconv degrades VB2 CRF-34 FRR from 6.43% to 10.47%.",
        ],
        accent_top=RGB_NAVY, title_pt=12.8, body_pt=10.8,
    )
    add_img_fit(s7, eq_deconv, 0.68, 6.26, 5.60, 0.56)

    add_card(s7, 6.62, 1.06, 6.16, 5.84, title="Visual Intuition: Why 2D Cost Surfaces Separate All 3 Cases", accent_top=RGB_TERRA, title_pt=12.8)
    add_img_fit(s7, p_cvol, 6.76, 1.55, 5.88, 3.70)
    tbc7 = s7.shapes.add_textbox(Inches(6.80), Inches(5.38), Inches(5.80), Inches(1.40))
    tfc7 = tbc7.text_frame
    tfc7.word_wrap = True
    for i, ln in enumerate([
        "In-Sync (left): bright sustained vertical ridge pinned at d = 0.",
        "5-Frame Shift (middle): equally sharp ridge, displaced to d = +5 -> rejected by |d| <= 2 posterior odds and accurately localized.",
        "Wrong Speaker (right): flat noisy speckle everywhere -> detected globally by our 2D-Texture Null Head."
    ]):
        p = tfc7.paragraphs[0] if i == 0 else tfc7.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = ln
        r.font.name = "Segoe UI"
        r.font.size = Pt(10.8)
        r.font.color.rgb = RGB_INK

    # ---------- SLIDE 8: COMPONENT DEEP DIVE 2/2 ----------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "4.2 Component Deep Dive (2/2)", "Peak-Confidence Pooling, 2D-Texture Null Head & Prior-Balanced Log-Odds", 8)

    add_card(
        s8, 0.55, 1.08, 5.98, 3.30,
        title="Step C: Cross-Modal Peak-Confidence Pool + Lag Attention",
        lines=[
            "Silent pauses and blurred frames lack sync signal. Instead of uniform mean pooling, we score each frame t using 3 statistics computed directly from the 2D volume F_vol:",
            "  1) Peak height m_t = max_d u_{t,d}   2) Margin r_t = m_t - mean_d(u_t)   3) Negative lag entropy -H(p_t).",
            "Softmax weights concentrate pooling on crisp lip-audio frames, then 1 pre-LN Transformer layer lets all 31 candidate lags compete globally -> logits_lag [31].",
            "Ablation proof: removing Peak Pool raises VB2 CRF-34 FRR from 6.43% to 7.89%.",
        ],
        accent_top=RGB_NAVY, title_pt=12.8, body_pt=10.8,
    )
    add_img_fit(s8, eq_pool, 0.72, 3.76, 5.65, 0.52)

    add_card(
        s8, 6.75, 1.08, 6.03, 3.30,
        title="Step D: 2D-Texture Null Head (Dedicated State 31)",
        lines=[
            "A shifted clip still contains a bright ridge somewhere in d in [-15, +15]; a swapped speaker clip contains no ridge anywhere.",
            "Rather than trusting 1D lag logits alone, Null MLP takes global 2D texture summary statistics from F_vol ([amax, mean, std] in 64-d) plus lag peak, mean, and entropy -> logit_null (state 31).",
            "Ablation proof: replacing Null MLP with a scalar bias drops swap AUROC (0.996 -> 0.988) and raises clean FRR (4.04% -> 4.77%).",
        ],
        accent_top=RGB_TERRA, title_pt=12.8, body_pt=10.8,
    )
    add_img_fit(s8, eq_null, 6.92, 3.76, 5.70, 0.52)

    add_card(
        s8, 0.55, 4.58, 12.23, 2.38,
        title="Step E: Prior-Balanced LogMeanExp Bayesian Log-Odds (Fixing the +log(24) Hypothesis Bias)",
        lines=[
            "Why we fixed naive logsumexp: summing 24 out-of-sync lags against 1 NULL state created a +log(24) = +3.18 nat bias. Subtracting log(K_in) and log(K_out) gives exact equal-prior likelihood ratios, while |d| <= 2 tolerates +-80 ms ITU broadcast mux jitter (matching TalkVid -1.6f and VB2 +1.2f empirical offsets).",
        ],
        fill=RGB_TEAL_LIGHT, border=RGB_TEAL, title_color=RGB_TEAL, title_pt=13.0, body_pt=11.0,
    )
    add_img_fit(s8, eq_logodds, 0.95, 5.95, 11.40, 0.75)

    # ---------- SLIDE 9: TRAINING LOSSES & AUGMENTATION ----------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "4.3 Training Objective", "Four-Term Multi-Objective Supervision Without Seeing Test Compression", 9)

    add_card(s9, 0.55, 1.05, 12.23, 0.95, fill=RGB_CARD_ALT, border=RGB_BORDER)
    add_img_fit(s9, eq_losses, 0.95, 1.15, 11.40, 0.75)

    loss_cards = [
        ("1. Auxiliary Frame InfoNCE (L_frame)",
         "Applied directly to raw Multi-Head Cost Volume mean before 2D deconv.",
         "Separates aligned frame t from both cross-speaker frames in the batch AND hard near-lag offsets (|d| in [2, 5]) via +0.4 margin.",
         RGB_NAVY),
        ("2. 32-State Lag-or-Null CE (L_post)",
         "Concatenates logits_lag (31 lags) and logit_null (state 31) into one 32-class distribution.",
         "In-sync uses multi-positive CE over |d| <= 1; k-frame shifts supervise |d - k| <= 1; random speaker swaps target state 31 (NULL).",
         RGB_TEAL),
        ("3. Unified Log-Odds + Tail Guard (L_logodds)",
         "Applies BCE directly to S_sync on positives, swaps, and shifts (1.0x weight for |k|>=4).",
         "Adds quadratic ReLU(S_sync + 2)^2 hinge penalty to push the worst 1% false-accept tail below -2.0 nats for 1%-FAR robustness.",
         RGB_TERRA),
        ("4. Degraded-View Consistency (L_deg)",
         "Applies 8 fps frame-hold + feature variance/SNR fade cleanly on cached features.",
         "H.264 CRF-34 video compression is NEVER seen during training, so CRF-34 tests genuine generalization under real codec artifacts.",
         RGB_AMBER),
    ]
    coords_s9 = [(0.55, 2.20), (6.78, 2.20), (0.55, 4.65), (6.78, 4.65)]
    for (cx, cy), (lt, l1, l2, lcol) in zip(coords_s9, loss_cards):
        add_card(s9, cx, cy, 6.00, 2.28, title=lt, lines=[l1, l2], accent_top=lcol, title_pt=13.0, body_pt=11.3)

    # ---------- SLIDE 10: SOTA BENCHMARKS (DEV) ----------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "4.4 Benchmarks (Development Validation)", "ArticSync-ACV-Lite Outperforms SOTA Baselines Across Conditions", 10)
    add_img_fit(s10, p_sota, 0.55, 1.00, 12.23, 3.60)

    # Summary Table directly from CSV
    t10_shape = s10.shapes.add_table(7, 8, Inches(0.55), Inches(4.70), Inches(12.23), Inches(2.26))
    t10 = t10_shape.table
    widths10 = [2.45, 1.35, 1.35, 1.35, 1.35, 1.45, 1.45, 1.48]
    for j, w in enumerate(widths10):
        t10.columns[j].width = Inches(w)

    hdr10 = ["Model (VB2 Dev / TalkVid)", "Clean FRR", "CRF-34 FRR", "8 fps FRR", "75% Occ FRR", "Swap AUROC", "TalkVid Hindi", "Rel Offset +-1f"]
    for j, h in enumerate(hdr10):
        style_cell(t10.cell(0, j), h, font_pt=10.2, bold=True, color=RGB_WHITE, fill=RGB_NAVY, align=(PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))

    vb2 = df[df["dataset"] == "vb2_dev"]
    tv = df[df["dataset"] == "talkvid"]
    def fv(dsub, arm, cond, col):
        return float(dsub[(dsub["arm"] == arm) & (dsub["cond"] == cond)][col].iloc[0])

    rows_s10 = [
        ("ArticSync-ACV-Lite (Ours, 3 seeds)", "ArticSync-ACV-Lite"),
        ("BiEncoder-1D (Ours, 3 seeds)", "BiEncoder-1D"),
        ("ArticSync-CCA (Linear Floor)", "ArticSync-CCA"),
        ("AV-HuBERT Base (LRS3)", "avh_base_en"),
        ("Synchformer-AS (AudioSet, p0)", "synchformer_as_p0"),
        ("SyncNet-v2 (Stock L2)", "stock_syncnet"),
    ]
    for idx, (label, arm) in enumerate(rows_s10, start=1):
        is_ours = arm == "ArticSync-ACV-Lite"
        bg = RGB_TEAL_LIGHT if is_ours else (RGB_CARD if idx % 2 == 1 else RGB_CARD_ALT)
        col = RGB_TEAL if is_ours else RGB_INK
        vals = [
            label,
            f"{fv(vb2,arm,'v_null','mfrr_swap_1pct'):.2f}% / {fv(tv,arm,'v_null','mfrr_swap_1pct'):.2f}%",
            f"{fv(vb2,arm,'v_crf34','mfrr_swap_1pct'):.2f}% / {fv(tv,arm,'v_crf34','mfrr_swap_1pct'):.2f}%",
            f"{fv(vb2,arm,'v_fps8','mfrr_swap_1pct'):.2f}% / {fv(tv,arm,'v_fps8','mfrr_swap_1pct'):.2f}%",
            f"{fv(vb2,arm,'v_occ75','mfrr_swap_1pct'):.2f}% / {fv(tv,arm,'v_occ75','mfrr_swap_1pct'):.2f}%",
            f"{fv(vb2,arm,'v_null','auc_swap'):.3f} / {fv(tv,arm,'v_null','auc_swap'):.3f}",
            f"{fv(tv,arm,'v_null','mfrr_swap_1pct_hi'):.2f}%",
            f"{fv(vb2,arm,'v_null','off_rel_acc1'):.1f}% / {fv(tv,arm,'v_null','off_rel_acc1'):.1f}%",
        ]
        for j, v in enumerate(vals):
            style_cell(t10.cell(idx, j), v, font_pt=9.8, bold=(is_ours or j == 0), color=col, fill=bg, align=(PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))

    # ---------- SLIDE 11: ABLATIONS & CONFIRMATORY STATUS ----------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "4.5 Component Verification & Confirmatory Pipeline", "Every Custom Module Contributes; Confirmatory Split-B1 Queued on HPC", 11)
    add_img_fit(s11, p_ablation, 0.55, 1.04, 7.15, 4.90)

    add_card(
        s11, 0.55, 6.04, 7.15, 0.94,
        title="Headline Takeaways on Dev (VB2 Dev, 3-Seed Mean +- Std)",
        lines=["Each component cuts unseen CRF-34 error: CCA 9.54% -> NoDeconv 10.47% -> NoPeakPool 7.89% -> NoAug 7.75% -> Lite 6.43% (std 0.30 across 3 seeds)."],
        fill=RGB_TEAL_LIGHT, border=RGB_TEAL, title_color=RGB_TEAL, title_pt=11.8, body_pt=10.5,
    )

    add_card(
        s11, 7.92, 1.04, 4.86, 2.85,
        title="Pre-Registered Confirmatory Runs on HPC",
        lines=[
            "Checkpoints are frozen prior to viewing any held-out Split-B1 clip.",
            "In progress now on HPC: ArticSync-ACV-FT (MultiVSR rank-16 LoRA) + full SOTA baselines across VB2 Split-B1 (1,816 clips, 495 Hindi), Bilingual-B1 (501 clips), ZeroShot-6Lang (730 clips: ES, PT, RU, AR, FR, EN), and LatentSync-1.6 (240 clips).",
            "Final paper reports paired speaker bootstrap CIs (B=1,000) and matched 1% 5-frame-shift FAR alongside 1% swap FAR.",
        ],
        accent_top=RGB_NAVY, title_pt=12.5, body_pt=10.7,
    )
    add_card(
        s11, 7.92, 4.05, 4.86, 2.93,
        title="Honest Scope & Known Tradeoffs",
        lines=[
            "5-frame shift @ 1% swap FAR remains harder than speaker swaps (VB2 Dev: 41.05% sh5 FA @ 1% swap, 0.910 sh5 AUROC vs 0.887 Synchformer-AS and 0.866 AV-HuBERT). Tighter +-5f operating trade-offs come from ACV-FT LoRA + strict calibration.",
            "Hindi dev validation comes from TalkVid (0.83% FRR vs 1.67% AV-HuBERT, 5.83% SyncNet-v2); VB2 Split-B1 adds 495 unseen Hindi clips.",
            "Split-B2 (~1,720 clips) remains 100% untouched.",
        ],
        accent_top=RGB_TERRA, title_pt=12.5, body_pt=10.6,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
