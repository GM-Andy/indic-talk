"""Step 8 analysis: every item 1 to 11 of HPC_AGENT_PROMPT Step 8.

Reads results/judges.csv (long: uid, version, audio_shift, judge, score, ...),
results/phonetic.csv, results/asd.csv, results/preprocess.csv and the clip table.
Writes results/summary.md and three PNGs. A missing input or empty subset prints a
warning and the item says "not available"; no number is ever invented.

Usage: python 05_analyse.py [--results DIR] [--table CSV] [--multitalk]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common
import analysis_core as core
import analysis_items as it
import analysis_items2 as it2
from analysis_core import JUDGES, NAME, LANGS


def item10(R):
    """Items 1, 2, 3 and 7 on MultiTalk, if 06 to 10 wrote the replication files."""
    jm_path, tab_path = R / "judges_multitalk.csv", R / "multitalk_clips.csv"
    if not (jm_path.exists() and tab_path.exists()):
        return ["## 10. Replication on MultiTalk", "",
                "_not available (no MultiTalk runs)_", ""]
    saved_p, saved_af = dict(core.P), dict(core.AF)
    try:
        jm, mm = core.prep(R, tab_path, judges="judges_multitalk.csv")
        part = it.item1(jm, mm) + it.item2(jm) + it.item3(jm) + it.item7(jm)
    finally:                      # keep H1 to H5 from the main set for item 11
        core.P.clear()
        core.P.update(saved_p)
        core.AF.clear()
        core.AF.update(saved_af)
    part = [x.replace("## ", "### ", 1) if x.startswith("## ") else x for x in part]
    return ["## 10. Replication on MultiTalk", ""] + part


def plots(d, R):
    g = d[(d.kind == "T1") & (~d.is_null)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, judge in zip(axes, JUDGES):
        s = g[g.judge == judge]
        for lang in LANGS:
            t = s[s.group == lang].groupby("level").z.agg(["mean", "sem"]).dropna()
            if len(t):
                ax.errorbar(t.index, t["mean"], yerr=1.96 * t["sem"], marker="o",
                            capsize=2, label=lang)
        ax.set_title(NAME[judge], fontsize=8)
        ax.set_xlabel("playback rate r")
        ax.axhline(0, color="0.7", lw=0.8)
    axes[0].set_ylabel("standardised score")
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(R / "fig_dose_response.png", dpi=120)
    plt.close(fig)

    rows = [(j, *core.boot_af(d, j)[:3]) for j in JUDGES]
    rows = [r for r in rows if np.isfinite(r[1])]
    if rows:
        fig, ax = plt.subplots(figsize=(5, 3))
        x = np.arange(len(rows))
        ax.bar(x, [r[1] for r in rows],
               yerr=[[r[1] - r[2] for r in rows], [r[3] - r[1] for r in rows]], capsize=4)
        ax.set_xticks(x, [NAME[r[0]] for r in rows], rotation=15, fontsize=7)
        ax.set_ylabel("attributable fraction (ja, r=1.32)")
        ax.axhline(0, color="0.5", lw=0.8)
        fig.tight_layout()
        fig.savefig(R / "fig_af.png", dpi=120)
        plt.close(fig)

    tab = core.gaps(d)
    if len(tab):
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(np.arange(len(tab)), tab.en_ja_gap, yerr=1.96 * tab.se, capsize=4)
        ax.set_xticks(np.arange(len(tab)), [NAME[j] for j in tab.judge], rotation=15, fontsize=7)
        ax.set_ylabel("English minus Japanese (z)")
        ax.axhline(0, color="0.5", lw=0.8)
        fig.tight_layout()
        fig.savefig(R / "fig_gap.png", dpi=120)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    ap.add_argument("--table", default=None)
    ap.add_argument("--multitalk", action="store_true")
    a = ap.parse_args()
    R = Path(a.results or common.results_dir())
    if a.multitalk:
        os.environ["CLIP_SET"] = "multitalk"
        a.table = a.table or str(R / "multitalk_clips.csv")
    T = Path(a.table or common.clip_table())
    j, meta = core.prep(R, T, judges="judges_multitalk.csv" if a.multitalk else "judges.csv")
    out = ["# IndicSync causal study: results", "",
           f"Clips: {j.uid.nunique()}, speakers: {j.speaker_id.nunique()}, scored rows: "
           f"{len(j)}.", ""]
    out += it.item1(j, meta) + it.item2(j) + it.item3(j) + it.item4(j) + it.item5(j)
    out += it.item6(j) + it.item7(j) + it2.item8(j) + it2.item9(j)
    out += item10(R) + it2.item11()
    head = it2.headline(j)
    out = out[:4] + ["## Headline answers", ""] + head + [""] + out[4:]
    name = "summary_multitalk.md" if a.multitalk else "summary.md"
    (R / name).write_text("\n".join(out) + "\n")
    plots(j, R)
    print("\n".join(head))
    print("wrote", R / name)


if __name__ == "__main__":
    main()
