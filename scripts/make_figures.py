"""Draw the report and slide figures from the result CSVs.

    python scripts/make_figures.py --results results/heldout --out figures
    python scripts/make_figures.py --results results/dev --out figures/dev --dev

Every number on a figure is read from a CSV in --results; nothing is typed in by hand.
Metric: real clips wrongly rejected (%) when each judge's threshold is set so that 1% of
held-out English wrong-speaker pairs are accepted ("mfrr_swap_1pct" in the CSVs).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

PAPER, INK, QUIET, GRID = "#F6F2EA", "#1D1B18", "#6B655C", "#DDD6C8"
FAIL = "#B0463A"

# One colour per judge, the same on every figure. Baselines that matter less stay grey.
JUDGES = {
    "stock_syncnet": ("SyncNet (2016)", "#6E6A64"),
    "avh_base_en": ("AV-HuBERT (English)", "#3F5FA8"),
    "synchformer_as_p0": ("Synchformer", "#9A6A00"),
    "ArticSync-ACV-Lite": ("ArticSync (ours)", "#00897B"),
}
CONDS = [("v_null", "clean"), ("v_fps8", "8 fps"), ("v_crf34", "heavy\ncompression"), ("v_occ75", "mouth 75%\ncovered")]
LANG_NAMES = {"en": "English", "hi": "Hindi", "ja": "Japanese", "ko": "Korean", "zh": "Mandarin",
              "es": "Spanish", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic", "fr": "French"}
ABLATIONS = [  # (arm without the part, what was removed); each compared with the full ArticSync-ACV
    ("BiEncoder-1D", "whole lag-by-time head\n(plain dot-product curve)"),
    ("ArticSync-ACV-NoDeconv", "2D convolution over\ntime and lag"),
    ("ArticSync-ACV-NoPeakPool", "peak-confidence\npooling"),
    ("ArticSync-ACV-NoNullHead", "wrong-speaker\nstate"),
    ("ArticSync-ACV-NoAug", "low-evidence\ntraining views"),
]


def setup_style(font_dir: Path | None):
    if font_dir and font_dir.is_dir():
        for f in font_dir.glob("*.ttf"):
            font_manager.fontManager.addfont(str(f))
    names = {f.name for f in font_manager.fontManager.ttflist}
    serif = "Source Serif 4" if "Source Serif 4" in names else "DejaVu Serif"
    plt.rcParams.update({
        "font.family": serif, "font.size": 12, "axes.facecolor": PAPER, "figure.facecolor": PAPER,
        "axes.edgecolor": QUIET, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": QUIET,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.8, "savefig.facecolor": PAPER, "savefig.dpi": 220,
    })


def row(lb, dataset, arm, cond):
    r = lb[(lb.dataset == dataset) & (lb.arm == arm) & (lb.cond == cond)]
    return r.iloc[0] if len(r) else None


def fig_language_gap(lb, dataset, out):
    """Clean clips, per language: how many real clips each judge rejects."""
    langs = [c.split("_")[-1] for c in lb.columns if c.startswith("mfrr_swap_1pct_") and len(c.split("_")[-1]) == 2]
    langs = [l for l in ["en", "hi", "ja", "ko", "zh", "es", "pt", "ru", "ar", "fr"] if l in langs]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    offs = {k: (i - 1.5) * 0.16 for i, k in enumerate(JUDGES)}
    shown = []
    for arm, (name, col) in JUDGES.items():
        r = row(lb, dataset, arm, "v_null")
        if r is None:
            continue
        xs, ys = [], []
        for i, l in enumerate(langs):
            v = r.get(f"mfrr_swap_1pct_{l}")
            if pd.notna(v):
                xs.append(i + offs[arm]); ys.append(v)
        ax.scatter(xs, ys, s=58, color=col, zorder=3, edgecolor=PAPER, linewidth=1.5)
        shown.append((name, col))
    ax.set_xticks(range(len(langs)), [LANG_NAMES[l] for l in langs])
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_ylim(bottom=0)
    for k, (name, col) in enumerate(shown):
        ax.text(1.0, 0.98 - 0.07 * k, name, color=col, transform=ax.transAxes, ha="right", va="top", fontsize=11.5)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_degradations(lb, dataset, out):
    """Pooled over languages: rejection rate as visual evidence is degraded."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for arm, (name, col) in JUDGES.items():
        ys = [row(lb, dataset, arm, c) for c, _ in CONDS]
        if any(y is None for y in ys):
            continue
        ys = [y["mfrr_swap_1pct"] for y in ys]
        ax.plot(range(len(CONDS)), ys, color=col, lw=2, marker="o", ms=7, zorder=3)
        ax.text(len(CONDS) - 1 + 0.08, ys[-1], f"{name}  {ys[-1]:.1f}%", color=col, va="center", fontsize=11.5)
    ax.set_xticks(range(len(CONDS)), [n for _, n in CONDS])
    ax.set_xlim(-0.2, len(CONDS) + 0.9)
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_ablation(lb, dataset, out):
    """Change in rejections when one part of ArticSync-ACV is removed (mean over conditions)."""
    conds = [c for c, _ in CONDS if row(lb, dataset, "ArticSync-ACV", c) is not None]
    full = {c: row(lb, dataset, "ArticSync-ACV", c)["mfrr_swap_1pct"] for c in conds}
    labels, deltas = [], []
    for arm, what in ABLATIONS:
        rs = [row(lb, dataset, arm, c) for c in conds]
        if any(r is None for r in rs):
            continue
        labels.append(what)
        deltas.append(sum(r["mfrr_swap_1pct"] - full[c] for r, c in zip(rs, conds)) / len(conds))
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(labels) + 1.4))
    ys = range(len(labels))[::-1]
    cols = [FAIL if d < 0 else JUDGES["ArticSync-ACV-Lite"][1] for d in deltas]
    ax.barh(list(ys), deltas, color=cols, height=0.55)
    for y, d in zip(ys, deltas):
        ax.text(d + (0.05 if d >= 0 else -0.05), y, f"{d:+.2f} pp", va="center", ha="left" if d >= 0 else "right", fontsize=11, color=INK)
    span = max(abs(d) for d in deltas) if deltas else 1.0
    ax.set_xlim(min(0, min(deltas, default=0)) - 0.35 * span, max(0, max(deltas, default=0)) + 0.35 * span)
    ax.axvline(0, color=QUIET, lw=1)
    ax.set_yticks(list(ys), labels)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("extra real clips rejected without this part (percentage points; right = the part helps)")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_tradeoff(lb, dataset, out):
    """Clean clips: rejecting real clips vs accepting audio shifted by 5 frames, same threshold."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for arm, (name, col) in JUDGES.items():
        r = row(lb, dataset, arm, "v_null")
        if r is None:
            continue
        ax.scatter(r["msh5_fa_at_1pct_swap"], r["mfrr_swap_1pct"], s=90, color=col, zorder=3, edgecolor=PAPER, linewidth=1.5)
        ax.annotate(name, (r["msh5_fa_at_1pct_swap"], r["mfrr_swap_1pct"]), xytext=(8, 6), textcoords="offset points", color=col, fontsize=11.5)
    ax.set_xlabel("5-frame (200 ms) shifts wrongly accepted (%)")
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_xlim(0, ax.get_xlim()[1] * 1.25); ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=True)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


LANG_COLS = {"en": "#1D1B18", "ja": "#B0463A", "ko": "#3F5FA8", "zh": "#9A6A00"}


def fig_establish(arms, out):
    """Stock SyncNet, VoxBlink2 dev: rejections per language as the mouth gets harder to see.
    The forehead patch is the control: it hides as many pixels as possible away from the mouth."""
    conds = [("v_null", "clean"), ("v_occfh50", "forehead\ncovered"), ("v_fps8", "8 fps"),
             ("v_crf34", "heavy\ncompression"), ("v_occ75", "mouth 75%\ncovered")]
    d = arms[(arms.dataset == "vb2_dev") & (arms.arm == "stock_syncnet")]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for lang, col in LANG_COLS.items():
        ys = [100 * d[(d.cond == c) & (d.lang == lang)].frr_1fa.iloc[0] for c, _ in conds]
        ax.plot(range(len(conds)), ys, color=col, lw=2, marker="o", ms=7, zorder=3)
        ax.text(len(conds) - 1 + 0.08, ys[-1], LANG_NAMES[lang], color=col, va="center", fontsize=11.5)
    ax.axvspan(0.6, 1.4, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.set_xticks(range(len(conds)), [n for _, n in conds])
    ax.set_xlim(-0.2, len(conds) - 0.2)
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_crossover(arms, out):
    """SyncNet fine-tuned on English only vs Japanese only (equal clip counts, 5 seeds), clean VoxBlink2 dev.
    Error bars: 95% speaker-bootstrap intervals."""
    d = arms[(arms.dataset == "vb2_dev") & (arms.cond == "v_null")]
    trained = [("snft_en", "fine-tuned on English", "#3F5FA8"), ("snft_ja", "fine-tuned on Japanese", "#B0463A")]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for k, (arm, name, col) in enumerate(trained):
        xs, ys, lo, hi = [], [], [], []
        for i, lang in enumerate(["en", "ja"]):
            r = d[(d.arm == arm) & (d.lang == lang)].iloc[0]
            xs.append(i + (k - 0.5) * 0.08); ys.append(100 * r.frr_1fa)
            lo.append(100 * (r.frr_1fa - r.frr_1fa_lo)); hi.append(100 * (r.frr_1fa_hi - r.frr_1fa))
        ax.errorbar(xs, ys, yerr=[lo, hi], color=col, lw=2, marker="o", ms=8, capsize=0, elinewidth=1.2, zorder=3)
        ax.text(xs[-1] + 0.06, ys[-1], name, color=col, va="center", fontsize=11.5)
    ax.set_xticks([0, 1], ["tested on English", "tested on Japanese"])
    ax.set_xlim(-0.3, 1.9)
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_architecture(out):
    """ArticSync-ACV-Lite, left to right, with tensor shapes (T frames at 25 fps). Frozen encoders in grey."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(14.5, 4.2))
    ax.set_xlim(0, 14.5); ax.set_ylim(0.3, 4.2); ax.axis("off")
    teal = JUDGES["ArticSync-ACV-Lite"][1]

    def box(x, y, w, h, title, shape, frozen=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="#E9E4DA" if frozen else PAPER, ec=QUIET if frozen else teal, lw=1.6))
        n = title.count("\n")
        ax.text(x + w / 2, y + h / 2 + 0.16 + 0.1 * n, title, ha="center", va="center", fontsize=11.5, color=INK, linespacing=1.15)
        ax.text(x + w / 2, y + h / 2 - 0.22 - 0.1 * n, shape, ha="center", va="center", fontsize=9.5, color=QUIET, family="IBM Plex Mono")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=QUIET, lw=1.3, shrinkA=0, shrinkB=0))

    ax.text(0.85, 3.15, "lip frames\n25 fps", ha="center", va="center", fontsize=11.5, color=INK)
    ax.text(0.85, 1.25, "audio\n16 kHz", ha="center", va="center", fontsize=11.5, color=INK)
    box(1.8, 2.7, 1.7, 0.9, "MultiVSR", "T x 768", frozen=True)
    box(1.8, 0.8, 1.7, 0.9, "MMS-300M", "T x 1024", frozen=True)
    box(3.9, 2.7, 1.9, 0.9, "normalise + stem", "T x 16 x 16")
    box(3.9, 0.8, 1.9, 0.9, "normalise + stem", "T x 16 x 16")
    box(6.3, 1.5, 1.8, 1.4, "cost volume", "16 x T x 31")
    box(8.5, 1.5, 1.8, 1.4, "2D conv x 3,\npeak pooling", "64 x 31")
    box(10.7, 2.45, 2.0, 0.9, "lag attention", "31 lag logits")
    box(10.7, 1.05, 2.0, 0.9, "wrong-speaker head", "1 logit")
    box(13.0, 1.5, 1.4, 1.4, "score S", "1 number")
    for y in (3.15, 1.25):
        arrow(1.4, y, 1.8, y); arrow(3.5, y, 3.9, y)
    arrow(5.8, 3.15, 6.3, 2.6); arrow(5.8, 1.25, 6.3, 1.8)
    arrow(8.1, 2.2, 8.5, 2.2); arrow(10.3, 2.45, 10.7, 2.9); arrow(10.3, 1.95, 10.7, 1.5)
    arrow(12.7, 2.9, 13.0, 2.45); arrow(12.7, 1.5, 13.0, 1.95)
    ax.text(1.8, 3.9, "grey: frozen encoders pretrained on many languages; green: trained here", fontsize=10, color=QUIET)
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)


def fig_cost_volume(cv, out):
    """Time-by-lag similarity (mean over the 16 heads) for one held-out clip: real, +5 frames, wrong speaker."""
    uid = cv.uid.iloc[0]
    pairs = [("real", "real pair"), ("shifted_5", "audio 5 frames late"), ("wrong_speaker", "another speaker's audio")]
    d = cv[cv.uid == uid]
    vmax = d.sim.abs().quantile(0.99)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (key, name) in zip(axes, pairs):
        m = d[d.pair == key].pivot(index="t", columns="lag", values="sim")
        ax.imshow(m.values, aspect="auto", cmap="BrBG", vmin=-vmax, vmax=vmax, origin="lower",
                  extent=[m.columns.min() - 0.5, m.columns.max() + 0.5, -0.5, len(m) - 0.5])
        ax.set_title(name, fontsize=12, color=INK)
        ax.set_xlabel("lag (frames)")
        ax.grid(False)
    axes[0].set_ylabel("lip frame")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/heldout")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--fonts", default="", help="Folder of .ttf files (Source Serif 4) to register")
    ap.add_argument("--dev", action="store_true", help="Read the dev leaderboard instead of the held-out one")
    a = ap.parse_args()
    setup_style(Path(a.fonts) if a.fonts else None)
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    diag = Path("results/diagnosis/arm_summary_ci.csv")
    if not a.dev:  # figures that do not depend on the evaluation split
        fig_architecture(out / "architecture.png")
    if not a.dev and diag.exists():
        arms = pd.read_csv(diag)
        fig_establish(arms, out / "establish.png")
        fig_crossover(arms, out / "crossover.png")
    if a.dev:
        lb = pd.read_csv(res / "leaderboard_dev.csv")
        main_ds = "vb2_dev"
    else:
        lb = pd.concat([pd.read_csv(p) for p in sorted(res.glob("leaderboard_holdout_*.csv"))], ignore_index=True)
        main_ds = "vb2_b1"
    fig_language_gap(lb, main_ds, out / "language_gap.png")
    fig_degradations(lb, main_ds, out / "degradations.png")
    fig_ablation(lb, main_ds, out / "ablation.png")
    fig_tradeoff(lb, main_ds, out / "tradeoff.png")
    cv_p = res / "cost_volume_examples.csv"
    if cv_p.exists():
        fig_cost_volume(pd.read_csv(cv_p), out / "cost_volume.png")
    if "zeroshot_6lang" in set(lb.dataset):
        fig_language_gap(lb, "zeroshot_6lang", out / "language_gap_unseen.png")
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
