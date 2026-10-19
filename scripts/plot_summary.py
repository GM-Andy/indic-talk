"""Figures from analyze_offsets.py output: Sync-C per language, offset accuracy by window length,
and the share of real clips a SyncNet confidence filter would keep."""

import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HIGHLIGHT = {"Hindi": "#d1495b", "English": "#30638e"}
OTHER = "#9aa5b1"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="directory with summary.json and clips.csv")
    p.add_argument("--title", default="")
    args = p.parse_args()
    s = json.load(open(os.path.join(args.run, "summary.json")))
    clips = list(csv.DictReader(open(os.path.join(args.run, "clips.csv"))))
    langs = sorted(s["languages"], key=lambda l: s["languages"][l]["sync_c"]["mean"])
    col = [HIGHLIGHT.get(l, OTHER) for l in langs]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))

    # 1. Sync-C per language with CI
    m = [s["languages"][l]["sync_c"]["mean"] for l in langs]
    lo = [m[i] - s["languages"][l]["sync_c"]["ci"][0] for i, l in enumerate(langs)]
    hi = [s["languages"][l]["sync_c"]["ci"][1] - m[i] for i, l in enumerate(langs)]
    ax[0].barh(langs, m, xerr=[lo, hi], color=col, capsize=2)
    ax[0].set_xlabel("Sync-C on real, in-sync clips (higher = more confident)")
    ax[0].set_title("Confidence on real speech")

    # 2. offset accuracy vs window length, Hindi vs English vs others pooled
    widths = sorted(int(k.split("w")[-1]) for k in s["languages"][langs[0]] if k.startswith("offset_acc_w"))
    for l in langs:
        ys = [s["languages"][l][f"offset_acc_w{w}"]["mean"] for w in widths]
        is_hl = l in HIGHLIGHT
        ax[1].plot([w / 25 for w in widths], ys, marker="o" if is_hl else None,
                   color=HIGHLIGHT.get(l, OTHER), lw=2.5 if is_hl else 0.8, alpha=1 if is_hl else 0.6,
                   label=l if is_hl else None)
    ax[1].set_xlabel("window length (s)")
    ax[1].set_ylabel("share of windows with offset found (±1 frame)")
    ax[1].set_title("Timing: can SyncNet find the true offset?")
    ax[1].legend()

    # 3. survival under a confidence threshold
    th = np.linspace(0, 10, 101)
    by = {}
    for r in clips:
        by.setdefault(r["language"], []).append(float(r["sync_c"]))
    for l in langs:
        v = np.array(by[l])
        is_hl = l in HIGHLIGHT
        ax[2].plot(th, [(v >= t).mean() for t in th], color=HIGHLIGHT.get(l, OTHER),
                   lw=2.5 if is_hl else 0.8, alpha=1 if is_hl else 0.6, label=l if is_hl else None)
    for t, name in ((3, "LatentSync"), (4, "PVSync")):
        ax[2].axvline(t, ls="--", color="k", lw=0.8)
        ax[2].text(t + 0.1, 0.05, f"{name} cut-off", rotation=90, fontsize=8)
    ax[2].set_xlabel("Sync-C threshold")
    ax[2].set_ylabel("share of real clips kept")
    ax[2].set_title("What a data filter would keep")
    ax[2].legend()

    fig.suptitle(args.title)
    fig.tight_layout()
    out = os.path.join(args.run, "summary.png")
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
