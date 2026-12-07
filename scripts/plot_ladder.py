"""Figure for the head, objective and scoring ladder (scripts/analyze_ladder.py output).

Two panels sharing the arm axis: pooled false rejection and the language gap G, each a point with its 95%
speaker-clustered bootstrap interval. Arms are coloured by family; every arm is named on the axis.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ORDER = [  # (arm, label, family)
    ("stock_syncnet", "SyncNet, released", "released"),
    ("SN-ML", "SyncNet head", "syncnet"),
    ("SN-ML+LO", "SyncNet head + our score", "syncnet"),
    ("synchformer_lrs3_p0", "Synchformer LRS3, released", "released"),
    ("synchformer_as_p0", "Synchformer AudioSet, released", "released"),
    ("SN-ML-WS", "SyncNet head, shift-then-encode", "syncnet"),
    ("SF-ML", "Synchformer head", "synchformer"),
    ("SF-ML+LO", "Synchformer head + our score", "synchformer"),
    ("SF-ML-Obj", "Synchformer head + our objective and score", "synchformer"),
    ("SF-ML-WS", "Synchformer head, shift-then-encode", "synchformer"),
    ("SF-ML-WS2", "Synchformer head, two-stage recipe", "synchformer"),
    ("SF-ML-Obj-WS", "Synchformer head + our objective, shift-then-encode", "synchformer"),
    ("BiEncoder-1D", "ArticSync", "ours"),
    ("BiEncoder-1D-WS", "ArticSync, shift-then-encode", "ours"),
    ("BiEncoder-1D-SFEnc-LRS3", "ArticSync head, Synchformer LRS3 encoders", "ours"),
    ("BiEncoder-1D-SFEnc-AS", "ArticSync head, Synchformer AudioSet encoders", "ours"),
    ("SF-SFEnc-LRS3", "Synchformer head, Synchformer LRS3 encoders", "synchformer"),
    ("SF-SFEnc-AS", "Synchformer head, Synchformer AudioSet encoders", "synchformer"),
]
COLOR = {"ours": "#257de0", "synchformer": "#f47230", "syncnet": "#00b894", "released": "#8c8c8c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="ladder_<ds>_<cond>.csv")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="", help="arm=label pairs separated by ';' to plot only these, in this order (top first)")
    args = ap.parse_args()
    df = pd.read_csv(args.csv).set_index("arm")
    rows = [(a, l, f) for a, l, f in ORDER if a in df.index]
    if args.arms:
        fam = {a: f for a, _, f in ORDER}
        rows = [(a, l, fam[a]) for a, l in (x.split("=", 1) for x in args.arms.split(";")) if a in df.index][::-1]

    plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.42 * len(rows) + 1.3), sharey=True)
    for ax, (k, name) in zip(axes, [("frr_pooled", "False rejection, all languages (%)"),
                                     ("G", "Language gap G: non-English minus English (points)")]):
        for y, (a, _, fam) in enumerate(rows):
            r = df.loc[a]
            ax.plot([r[f"{k}_lo"], r[f"{k}_hi"]], [y, y], color=COLOR[fam], lw=2, solid_capstyle="round")
            ax.plot(r[k], y, "o", ms=8, color=COLOR[fam], mec="white", mew=2)
            ax.annotate(f"{r[k]:.1f}", (r[k], y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT2,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        if k == "G":
            ax.axvline(0, color=TEXT2, lw=1, zorder=0)
        ax.set_xlabel(name)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([l for _, l, _ in rows])
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    if args.title:
        fig.suptitle(args.title, x=0.01, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
