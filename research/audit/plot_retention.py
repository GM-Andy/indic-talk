"""Figures for experiment 2. Usage: python plot_retention.py RESULTS_DIR"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(sys.argv[1])
res = pd.read_csv(R / "retention_at_3.csv")
sw = pd.read_csv(R / "retention_sweep.csv")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"en": "#257de0", "ja": "#f47230", "ko": "#00b894", "zh": "#f2a600", "hi": "#ee7fac"}
NAME = {"en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "hi": "Hindi"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: extra removal vs English at LSE-C 3.0, per dataset
m = res[(res.set == "all_real_clips") & (res.lang != "en")]
order = ["TalkVid", "VoxBlink2-A", "MultiTalk"]
fig, axes = plt.subplots(1, 3, figsize=(9.2, 4.2), sharex=True,
                         gridspec_kw={"width_ratios": [4, 3.4, 12]})
for ax, ds in zip(axes, order):
    g = m[m.dataset == ds].sort_values("excess_removed")
    y = range(len(g))
    for yi, r in zip(y, g.itertuples()):
        c = COL.get(r.lang, INK2)
        ax.plot([100 * r.exc_lo, 100 * r.exc_hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(100 * r.excess_removed, yi, "o", ms=6, color=c, mec="white", mew=1.5)
    ax.set_yticks(list(y)); ax.set_yticklabels(g.lang)
    ax.axvline(0, color=INK2, lw=1)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(f"{ds}", color=INK, fontsize=10, loc="left")
    ax.set_ylim(-0.7, len(g) - 0.3)
axes[1].set_xlabel("Extra real clips removed vs English (points), 95% CI", color=INK)
fig.suptitle("SyncNet filter at LSE-C < 3.0 (LatentSync, VoxDub): in-sync clips removed beyond English",
             x=0.01, ha="left", color=INK, fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(R / "fig_excess_removed.png", dpi=200)

# Figure 2: retention vs threshold, VoxBlink2-A and TalkVid
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
for ax, ds in zip(axes, ["VoxBlink2-A", "TalkVid"]):
    g = sw[sw.dataset == ds]
    for l in [x for x in ["en", "zh", "hi", "ko", "ja"] if x in set(g.lang)]:
        h = g[g.lang == l]
        ax.fill_between(h.threshold, 100 * h.lo, 100 * h.hi, color=COL[l], alpha=0.15, lw=0)
        ax.plot(h.threshold, 100 * h.retained, color=COL[l], lw=2, label=NAME[l])
    ax.axvline(3.0, color=INK2, lw=1, ls="--")
    ax.text(3.08, 88, "3.0: LatentSync,\nVoxDub", color=INK2, fontsize=8)
    ax.set_xlim(0, 7.2); ax.set_ylim(0, 102)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title(ds, loc="left", color=INK, fontsize=10)
    ax.set_xlabel("SyncNet confidence cutoff (LSE-C)")
axes[0].set_ylabel("Real clips kept (%)")
for a in axes:
    a.legend(frameon=False, loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(R / "fig_retention_sweep.png", dpi=200)
