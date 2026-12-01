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
    "BiEncoder-1D": ("ArticSync (ours)", "#00897B"),
}
# Grouped bar charts show more judges; the grey is a deliberate neutral for the oldest baseline.
BAR_JUDGES = {
    "stock_syncnet": ("SyncNet (2016)", "#ABA59B"),
    "synchformer_as_p0": ("Synchformer", "#9A6A00"),
    "avh_base_en": ("AV-HuBERT (English)", "#3F5FA8"),
    "ArticSync-ACV-Lite": ("ArticSync + cost-volume head", "#7B4FA0"),
    "BiEncoder-1D": ("ArticSync (ours)", "#00897B"),
}
LADDER = [  # (arm, what it is); read left to right, each step adds one thing to the one before
    ("ArticSync-CCA", "frozen multilingual\nencoders + linear fit\n(no training)"),
    ("BiEncoder-1D", "ArticSync:\n+ trained projection\nand pairs"),
    ("ArticSync-ACV-Lite", "+ cost-volume head\n(and one lip\nencoder, not two)"),
    ("ArticSync-ACV-FT", "+ fine-tuned\nlip encoder"),
]


def grouped_bars(ax, groups, judges, value, fmt=None):
    """One bar per judge inside each group, bars touching, a gap between groups.
    value(arm, group) -> number or None. Values are printed above each bar."""
    n = len(judges)
    w = 0.8 / n
    top = 0.0
    for k, (arm, (name, col)) in enumerate(judges.items()):
        xs, ys = [], []
        for i, g in enumerate(groups):
            v = value(arm, g)
            if v is not None and pd.notna(v):
                xs.append(i - 0.4 + w * (k + 0.5)); ys.append(v); top = max(top, v)
        ax.bar(xs, ys, width=w, color=col, label=name, edgecolor=PAPER, linewidth=0.8, zorder=3)
        for x, y in zip(xs, ys):
            t = fmt(y) if fmt else (f"{y:.0f}" if y >= 10 else f"{y:.1f}")
            ax.text(x, y + top * 0.012, t, ha="center", va="bottom", fontsize=8, color=INK, family="IBM Plex Mono")
    ax.set_xticks(range(len(groups)))
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.16), ncol=n, frameon=False, fontsize=10.5,
              handlelength=1.0, handletextpad=0.4, columnspacing=1.2)
    return top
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
    """Clean clips, per language: share of real clips each judge rejects at the matched threshold."""
    here = lb[lb.dataset == dataset]
    langs = [l for l in LANG_NAMES if f"mfrr_swap_1pct_{l}" in here and here[f"mfrr_swap_1pct_{l}"].notna().any()]

    def value(arm, lang):
        r = row(lb, dataset, arm, "v_null")
        return None if r is None else r.get(f"mfrr_swap_1pct_{lang}")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    top = grouped_bars(ax, langs, BAR_JUDGES, value)
    ax.set_xticklabels([LANG_NAMES[l] for l in langs])
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_ylim(0, top * 1.1)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_degradations(lb, dataset, out):
    """Pooled over languages: rejection rate as visual evidence is degraded."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ends = []
    for arm, (name, col) in JUDGES.items():
        ys = [row(lb, dataset, arm, c) for c, _ in CONDS]
        if any(y is None for y in ys):
            continue
        ys = [y["mfrr_swap_1pct"] for y in ys]
        ax.plot(range(len(CONDS)), ys, color=col, lw=2, marker="o", ms=7, zorder=3)
        ends.append([ys[-1], ys[-1], f"{name}  {ys[-1]:.1f}%", col])
    ends.sort(key=lambda e: e[0])  # push end labels apart so close lines stay readable
    for k in range(1, len(ends)):
        ends[k][1] = max(ends[k][1], ends[k - 1][1] + 4.5)
    for _, y, text, col in ends:
        ax.text(len(CONDS) - 1 + 0.08, y, text, color=col, va="center", fontsize=11.5)
    ax.set_xticks(range(len(CONDS)), [n for _, n in CONDS])
    ax.set_xlim(-0.2, len(CONDS) + 0.9)
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_ylim(bottom=0)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_ladder(lb, datasets, out):
    """Clean clips: our model built up one step at a time, on each evaluation set."""
    names = {"vb2_b1": ("held-out speakers, 5 languages", INK), "zeroshot_6lang": ("6 unseen languages", "#00897B"),
             "vb2_dev": ("VoxBlink2 dev", INK), "talkvid": ("TalkVid dev", "#00897B")}
    sets = {d: names[d] for d in datasets}
    fig, ax = plt.subplots(figsize=(10, 4.8))
    top = grouped_bars(ax, [a for a, _ in LADDER], sets,
                       lambda d, a: (lambda r: None if r is None else r["mfrr_swap_1pct"])(row(lb, d, a, "v_null")))
    ax.set_xticklabels([w for _, w in LADDER], fontsize=10.5)
    ax.set_ylabel("real clips wrongly rejected (%)")
    ax.set_ylim(0, top * 1.12)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_head_parts(lb, datasets, out):
    """Held-out change in rejections when one part of ArticSync-ACV is removed (mean over conditions).
    One dot per held-out set. Positive: removing the part rejects more real clips, so the part helps."""
    names = {"vb2_b1": ("held-out speakers, 5 languages", INK), "zeroshot_6lang": ("6 unseen languages", "#00897B"),
             "vb2_dev": ("VoxBlink2 dev", INK), "talkvid": ("TalkVid dev", "#00897B")}
    fig, ax = plt.subplots(figsize=(9, 0.8 * len(ABLATIONS) + 1.6))
    ys = list(range(len(ABLATIONS)))[::-1]
    lo, hi = 0.0, 0.0
    for k, ds in enumerate(datasets):
        conds = [c for c, _ in CONDS if row(lb, ds, "ArticSync-ACV", c) is not None]
        full = {c: row(lb, ds, "ArticSync-ACV", c)["mfrr_swap_1pct"] for c in conds}
        for y, (arm, _) in zip(ys, ABLATIONS):
            rs = [row(lb, ds, arm, c) for c in conds]
            if not conds or any(r is None for r in rs):
                continue
            d = sum(r["mfrr_swap_1pct"] - full[c] for r, c in zip(rs, conds)) / len(conds)
            lo, hi = min(lo, d), max(hi, d)
            ax.scatter(d, y + (0.12 if k == 0 else -0.12), s=70, color=names[ds][1], zorder=3, edgecolor=PAPER, linewidth=1.5)
            ax.text(d, y + 0.34 if k == 0 else y - 0.34, f"{d:+.1f}", ha="center", va="center", fontsize=9.5, color=names[ds][1])
    ax.axvline(0, color=QUIET, lw=1)
    span = max(hi - lo, 1.0)
    ax.set_xlim(lo - 0.15 * span, hi + 0.15 * span)
    ax.set_ylim(-0.6, len(ABLATIONS) - 0.2)
    ax.set_yticks(ys, [w for _, w in ABLATIONS])
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("change in real clips rejected when the part is removed (percentage points)\nleft of 0: the model does better without it")
    for k, ds in enumerate(datasets):
        ax.text(1.0, 1.02 + 0.07 * k, names[ds][0], color=names[ds][1], transform=ax.transAxes, ha="right", fontsize=11)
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
        if lang in ("en", "ja"):  # call out the clean-video gap next to the points it refers to
            ax.text(-0.1, ys[0], f"{ys[0]:.1f}%", color=col, va="center", ha="right", fontsize=12, fontweight="bold")
    ax.axvspan(0.6, 1.4, color=GRID, alpha=0.45, lw=0, zorder=0)
    ax.text(1.0, ax.get_ylim()[1] * 0.97, "control:\nlips visible", ha="center", va="top", fontsize=10.5, color="#6E675C")
    ax.set_xticks(range(len(conds)), [n for _, n in conds])
    ax.set_xlim(-0.75, len(conds) - 0.2)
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
    """ArticSync (arm BiEncoder-1D), left to right, with tensor shapes (T frames at 25 fps). Frozen encoders in grey."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(15.5, 4.8))
    ax.set_xlim(0, 15.5); ax.set_ylim(0.0, 4.8); ax.axis("off")
    teal = JUDGES["BiEncoder-1D"][1]

    def box(x, y, w, h, title, shape, kind="trained"):
        fc, ec = {"frozen": ("#E9E4DA", QUIET), "fixed": (PAPER, INK), "trained": (PAPER, teal)}[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + 0.24 + (h - 0.24) / 2 + 0.04, title, ha="center", va="center", fontsize=11.5, color=INK, linespacing=1.15)
        ax.text(x + w / 2, y + 0.2, shape, ha="center", va="center", fontsize=9.5, color=QUIET, family="IBM Plex Mono")
        return x, y, w, h

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=QUIET, lw=1.3, shrinkA=0, shrinkB=0))

    ax.text(0.7, 3.3, "lip frames\n25 fps", ha="center", va="center", fontsize=11.5, color=INK)
    ax.text(0.7, 0.95, "audio\n16 kHz", ha="center", va="center", fontsize=11.5, color=INK)
    box(1.6, 3.4, 1.8, 0.85, "MultiVSR", "T x 768", "frozen")
    box(1.6, 2.35, 1.8, 0.85, "VTP", "T x 512", "frozen")
    box(1.6, 0.5, 1.8, 0.85, "MMS-300M", "T x 1024", "frozen")
    box(3.9, 2.75, 1.9, 1.05, "normalise\nper clip", "T x 1280", "fixed")
    box(3.9, 0.4, 1.9, 1.05, "normalise\nper clip", "T x 1024", "fixed")
    box(6.3, 2.75, 2.1, 1.05, "stem", "T x 256, length 1")
    box(6.3, 0.4, 2.1, 1.05, "stem", "T x 256, length 1")
    box(8.9, 1.35, 2.3, 1.55, "similarity at 31\ndelays, averaged\nover frames", "31 numbers", "fixed")
    box(11.7, 2.4, 2.0, 0.95, "x learned scale", "31 delay logits")
    box(11.7, 0.9, 2.0, 0.95, "wrong speaker", "1 learned number")
    box(14.1, 1.45, 1.3, 1.3, "score S", "1 number", "fixed")
    arrow(1.25, 3.5, 1.6, 3.8); arrow(1.25, 3.1, 1.6, 2.8); arrow(1.25, 0.95, 1.6, 0.95)
    arrow(3.4, 3.8, 3.9, 3.45); arrow(3.4, 2.8, 3.9, 3.1); arrow(3.4, 0.93, 3.9, 0.93)
    arrow(5.8, 3.27, 6.3, 3.27); arrow(5.8, 0.93, 6.3, 0.93)
    arrow(8.4, 3.27, 8.9, 2.6); arrow(8.4, 0.93, 8.9, 1.65)
    arrow(11.2, 2.4, 11.7, 2.85); arrow(13.7, 2.85, 14.1, 2.4); arrow(13.7, 1.35, 14.1, 1.8)
    ax.text(1.6, 4.6, "grey: frozen, pretrained elsewhere;  black: fixed arithmetic;  green: trained here", fontsize=10, color=QUIET)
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
        for lag in (0, 5):
            ax.axvline(lag, color=INK, lw=0.8, ls=(0, (3, 3)), alpha=0.6)
        ax.set_title(name, fontsize=12, color=INK)
        ax.set_xlabel("lag (frames)")
        ax.grid(False)
    axes[0].set_ylabel("lip frame")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_language_bias(bias, out):
    """Clean Split-B1: highest minus lowest per-language rejection rate, against the 95th percentile of
    10,000 speaker-level shuffles of the language labels (language_bias_test.csv)."""
    b = bias[(bias.dataset == "vb2_b1") & (bias.cond == "v_null")].set_index("judge")
    arms = [a for a in BAR_JUDGES if a in b.index]
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(arms) + 1.4))
    for i, arm in enumerate(arms):
        name, col = BAR_JUDGES[arm]
        r = b.loc[arm]
        y = len(arms) - 1 - i
        ax.barh(y, r.spread, height=0.55, color=col, zorder=2)
        ax.plot([r.spread_null_95] * 2, [y - 0.38, y + 0.38], color=INK, lw=2, zorder=3)
        p = r.p_spread
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"
        ax.text(max(r.spread, r.spread_null_95) + 0.6, y, f"{r.spread:.1f} points   {ptxt}", va="center", fontsize=11, color=INK)
    ax.set_yticks(range(len(arms)), [BAR_JUDGES[a][0] for a in reversed(arms)])
    ax.set_xlabel("gap between the most and least rejected language (points)")
    ax.set_xlim(0, b.loc[arms, "spread"].max() * 1.45)
    ax.text(0.99, 1.02, "black tick: 95% of gaps when languages are shuffled across speakers", transform=ax.transAxes,
            ha="right", fontsize=10, color=QUIET)
    ax.grid(axis="y", visible=False)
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
    sets = [d for d in (main_ds, "talkvid" if a.dev else "zeroshot_6lang") if d in set(lb.dataset)]
    fig_ladder(lb, sets, out / "ladder.png")
    fig_head_parts(lb, sets, out / "head_parts.png")
    fig_tradeoff(lb, main_ds, out / "tradeoff.png")
    cv_p = res / "cost_volume_examples.csv"
    if cv_p.exists():
        fig_cost_volume(pd.read_csv(cv_p), out / "cost_volume.png")
    bias_p = res / "language_bias_test.csv"
    if bias_p.exists():
        fig_language_bias(pd.read_csv(bias_p), out / "language_bias.png")
    if "zeroshot_6lang" in set(lb.dataset):
        fig_language_gap(lb, "zeroshot_6lang", out / "language_gap_unseen.png")
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
