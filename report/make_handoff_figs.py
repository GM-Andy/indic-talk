"""Figures and numbers for report/handoff.tex (21 Nov 2026 handoff).

Inputs (all derived statistics, no video):
  hpc_next/results_hpc/judges.csv          per-row judge scores, 577 usable clips
  hpc_next/results_hpc/summary_t1.md        05_analyse.py output on the T1 (speed) half
  hpc_next/results_hpc/manip_check_smoke.csv 13_manip_check.py smoke, 1 clip per language
  hpc_next/results_hpc/sacct_jobs.txt       Slurm accounting for every job we ran
Writes report/fig/fig_h_*.pdf and report/handoff_numbers.tex.
Run from the repo root: uv run --no-project --with pandas --with matplotlib --with scipy \
    --with statsmodels python report/make_handoff_figs.py
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
H = ROOT / "hpc_next/results_hpc"
OUT = ROOT / "report/fig"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "hpc_next"))

LANGS = ["en", "hi", "ja", "ko", "zh"]
NAME = {"en": "English", "hi": "Hindi", "ja": "Japanese", "ko": "Korean", "zh": "Chinese"}
# validated categorical palette, fixed order (same as report/make_figs.py). Contrast WARN on
# the light surface -> every language is also named in text (tick or direct label).
COL = dict(zip(LANGS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
JUDGES = ["syncnet_v2", "stable_syncnet", "synchformer"]
JNAME = {"syncnet_v2": "SyncNet v2 (0.2 s window)", "stable_syncnet": "StableSyncNet (0.64 s)",
         "synchformer": "Synchformer (4.8 s)"}
# sequential blue (one hue, light -> dark) for the speed dose: slow, null, fast
VCOL = {"r076": "#9ec5f4", "r1null": "#3987e5", "r132": "#104281"}
VNAME = {"r076": "slowed 0.76x", "r1null": "unchanged (RIFE null)", "r132": "sped up 1.32x"}
STATUS = {"COMPLETED": "#0ca30c", "FAILED": "#d03b3b", "CANCELLED": "#fab219", "RUNNING": "#3987e5"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 220,
})
nums = {}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def md_tables(path):
    """Every markdown table in summary.md, keyed by the nearest preceding heading."""
    out, head, rows = {}, None, []
    for line in Path(path).read_text().splitlines() + [""]:
        if line.startswith("#"):
            head = line.strip("# ").strip()
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip("|").split("|")])
        elif rows:
            body = [r for r in rows[2:]]
            df = pd.DataFrame(body, columns=rows[0])
            out.setdefault(head, []).append(df)
            rows = []
    return out


T = md_tables(H / "summary_t1.md")
sec = lambda key: next(v for k, v in T.items() if k.startswith(key))  # noqa: E731
num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731

# ---------------------------------------------------------------- 1. rejection by judge
tab_rule = sec("1. Baseline")[0]
tab_rej = sec("1. Baseline")[1]
fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True,
                         gridspec_kw={"width_ratios": [1, 1, 1, 1]})
ax = axes[0]
for i, L in enumerate(LANGS):
    r = tab_rule[tab_rule.language == L].iloc[0]
    n, p = int(r.n), float(r.latentsync_rule)
    lo, hi = wilson(round(p * n), n)
    ax.bar(i, p, width=0.66, color=COL[L], edgecolor="white", linewidth=2)
    ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color=INK2, capsize=2, lw=0.8)
    ax.text(i, hi + 0.03, f"{p:.0%}", ha="center", va="bottom", fontsize=7, color=INK2)
ax.set_title("Clip table,\nLatentSync rule")
ax.set_ylabel("Share of clips rejected")
for ax, jd in zip(axes[1:], JUDGES):
    for i, L in enumerate(LANGS):
        r = tab_rej[(tab_rej.judge == jd) & (tab_rej.language == L)].iloc[0]
        n, p = int(r.n), float(r.reject_rate)
        k = round(p * n)
        lo, hi = wilson(k, n)
        ax.bar(i, p, width=0.66, color=COL[L], edgecolor="white", linewidth=2)
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], color=INK2, capsize=2, lw=0.8)
        ax.text(i, hi + 0.03, f"{p:.0%}", ha="center", va="bottom", fontsize=7, color=INK2)
        nums[f"rej{jd.replace('_', '')}{L}"] = f"{p:.0%}".replace("%", r"\%")
    ax.axhline(0.10, color=INK2, lw=0.8, ls="--")
    ax.set_title(JNAME[jd].replace(" (", "\n("))
for ax in axes:
    ax.set_xticks(range(5), [NAME[L] for L in LANGS], rotation=40, ha="right")
    ax.set_ylim(0, 1.0)
fig.savefig(OUT / "fig_h_reject.pdf")
plt.close(fig)

# ---------------------------------------------------------------- 2. dose response (T1)
import analysis_core as core  # noqa: E402

j, _ = core.prep(H, ROOT / "team_per_clip_hpc.csv")
j = j.drop_duplicates(["uid", "version", "audio_shift", "judge"], keep="last")
j = j[j.kind == "T1"]
nums["nclips"] = j.uid.nunique()
nums["nspk"] = j.speaker_id.nunique()
nums["nrows"] = f"{len(j):,}".replace(",", "{,}")
X = {"r076": 0.76, "r1null": 1.0, "r132": 1.32}
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
for ax, jd in zip(axes, JUDGES):
    d0 = j[(j.judge == jd) & (j.audio_shift == 0)]
    ends = []
    for L in LANGS:
        g = d0[d0.group == L]
        m = [g[g.version == v].z.mean() for v in X]
        se = [g[g.version == v].z.std() / np.sqrt(g[g.version == v].uid.nunique()) for v in X]
        ax.errorbar(list(X.values()), m, yerr=1.96 * np.array(se), color=COL[L], lw=2,
                    elinewidth=0.9, marker="o", ms=4.5, capsize=0, mec="white", mew=1)
        ends.append([m[-1], NAME[L]])
    # direct labels at the line ends, nudged apart so they never overlap
    ends.sort()
    gapmin = 0.075 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gapmin)
    for y, lab in ends:
        ax.text(1.36, y, lab, color=INK2, fontsize=6.5, va="center")
    ax.set_xticks(list(X.values()), ["0.76x\nslowed", "1.0x\nnull", "1.32x\nsped up"])
    ax.set_xlim(0.7, 1.55)
    ax.set_title(JNAME[jd])
axes[0].set_ylabel("Mean judge score (z, higher = more in sync)")
fig.savefig(OUT / "fig_h_dose.pdf")
plt.close(fig)

# ---------------------------------------------------------------- 3. attributable fraction
af = sec("3. Attributable")[0]
fig, ax = plt.subplots(figsize=(6.4, 2.5))
rows = []
for jd in JUDGES:
    for contrast, lab in (("ja sped up r=1.32", "Japanese sped up 1.32x"),
                          ("en slowed r=0.76", "English slowed 0.76x (mirror)")):
        r = af[(af.judge == jd) & (af.contrast == contrast)].iloc[0]
        rows.append((f"{JNAME[jd].split(' (')[0]}: {lab}", float(r.AF), float(r.CI_low),
                     float(r.CI_high), "ja" if contrast.startswith("ja") else "en", r.p))
rows.append(("SyncNet v2, Kaggle run (48 clips): Japanese sped up", 0.59, 0.0, 1.38, "kag", ""))
for i, (lab, pt, lo, hi, kind, p) in enumerate(rows[::-1]):
    c = COL["ja"] if kind == "ja" else (COL["en"] if kind == "en" else "#8a8984")
    ax.plot([max(lo, -1.5), min(hi, 3.0)], [i, i], color=c, lw=2, solid_capstyle="round")
    ax.plot(pt, i, "o", color=c, ms=6, mec="white", mew=1.2)
    if hi > 3.0:
        ax.annotate("", xy=(3.08, i), xytext=(2.95, i), arrowprops=dict(arrowstyle="->", color=c, lw=1))
    if lo < -1.5:
        ax.annotate("", xy=(-1.58, i), xytext=(-1.45, i), arrowprops=dict(arrowstyle="->", color=c, lw=1))
    ax.text(3.2, i, f"{pt:+.2f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=6.5, color=INK2)
ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=7)
ax.axvline(0, color=INK2, lw=0.8)
ax.axvline(1, color=INK2, lw=0.8, ls=":")
ax.text(1.02, len(rows) - 0.45, "removes the\nwhole gap", fontsize=6.5, color=INK2, va="top")
ax.text(0.02, len(rows) - 0.45, "no effect", fontsize=6.5, color=INK2, va="top")
ax.set_xlim(-1.6, 3.1)
ax.set_xlabel("Attributable fraction of the Japanese excess rejection (point, 95% bootstrap CI)")
fig.savefig(OUT / "fig_h_af.pdf")
plt.close(fig)
r = af[(af.judge == "syncnet_v2") & (af.contrast == "ja sped up r=1.32")].iloc[0]
nums["afsn"], nums["afsnlo"], nums["afsnhi"] = (f"{float(r.AF) * 100:.0f}", f"{float(r.CI_low) * 100:.0f}",
                                                f"{float(r.CI_high) * 100:.0f}")
r = af[(af.judge == "syncnet_v2") & (af.contrast == "en slowed r=0.76")].iloc[0]
nums["afmir"], nums["afmirlo"], nums["afmirhi"] = (f"{float(r.AF) * 100:.0f}", f"{float(r.CI_low) * 100:.0f}",
                                                   f"{float(r.CI_high) * 100:.0f}")

# ---------------------------------------------------------------- 4. offset accuracy
oa = sec("4. Offset")[0]
oa["accuracy"] = num(oa.accuracy)
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4), sharey=True)
for ax, jd in zip(axes, JUDGES):
    for vi, v in enumerate(["r076", "r1null", "r132"]):
        g = oa[(oa.judge == jd) & (oa.version == v)].set_index("language").reindex(LANGS)
        ax.plot(np.arange(5) + (vi - 1) * 0.2, g.accuracy, "o", color=VCOL[v], ms=6, mec="white", mew=1,
                label=VNAME[v])
    ax.set_xticks(range(5), [NAME[L] for L in LANGS], rotation=40, ha="right")
    ax.set_title(JNAME[jd])
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Offset found within 1 frame")
axes[0].legend(loc="lower left", fontsize=6.5, handletextpad=0.2)
fig.savefig(OUT / "fig_h_offset.pdf")
plt.close(fig)

# ---------------------------------------------------------------- 5. gap by judge (H5)
gap = sec("7. H5")[0]
fig, ax = plt.subplots(figsize=(5.2, 1.6))
for i, jd in enumerate(JUDGES[::-1]):
    r = gap[gap.judge == jd].iloc[0]
    g, se = float(r.en_ja_gap), float(r.se)
    ax.barh(i, g, height=0.55, color="#3987e5")
    ax.errorbar(g, i, xerr=1.96 * se, color=INK2, capsize=2, lw=0.8)
    ax.text(g + 1.96 * se + 0.04, i, f"{g:.2f} SD", va="center", fontsize=7, color=INK2)
    nums[f"gap{jd.replace('_', '')}"] = f"{g:.2f}"
ax.set_yticks(range(3), [JNAME[jd] for jd in JUDGES[::-1]], fontsize=7)
ax.set_xlabel("English minus Japanese mean score (z units), unedited clips")
ax.set_xlim(0, 1.9)
fig.savefig(OUT / "fig_h_gap.pdf")
plt.close(fig)

# ---------------------------------------------------------------- 6. manipulation check
mc = pd.read_csv(H / "manip_check_smoke.csv")
order = ["r076", "r1null", "r132", "k140"]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
for ax, (col, tgt, title) in zip(axes, (("video_scale", "target_scale", "Video time scale"),
                                        ("audio_scale", "target_scale", "Audio time scale"),
                                        ("amp_ratio", "target_amp", "Mouth-opening amplitude"))):
    for i, v in enumerate(order):
        g = mc[mc.version == v]
        if g.empty:
            continue
        t = float(g[tgt].iloc[0])
        ax.plot([i - 0.32, i + 0.32], [t, t], color=INK2, lw=1, ls="--")
        xs = i + np.linspace(-0.18, 0.18, len(g))
        ax.plot(xs, g[col], "o", color="#2a78d6", ms=5, mec="white", mew=1)
    ax.set_xticks(range(len(order)), ["0.76x", "null", "1.32x", "warp\nk=1.4"])
    ax.set_title(title)
axes[0].set_ylabel("Ratio to the unedited clip")
axes[2].set_ylim(0.9, 1.5)
axes[2].text(3.0, 1.43, "target 1.4", fontsize=6.5, color=INK2, ha="center", va="bottom")
fig.savefig(OUT / "fig_h_manip.pdf")
plt.close(fig)
k = mc[mc.version == "k140"].amp_ratio
nums["warpamp"] = f"{k.median():.2f}"
nums["warpamplo"], nums["warpamphi"] = f"{k.min():.2f}", f"{k.max():.2f}"

# ---------------------------------------------------------------- 7. training data language
fig, ax = plt.subplots(figsize=(5.6, 1.6))
tr = [("SyncNet v2: LRS2 (BBC TV)", 1.00, "all English"),
      ("StableSyncNet: VoxCeleb2 (+ HDTF)", 0.53, "~53% English, VoxCeleb2 [estimate]"),
      ("Synchformer ckpt: LRS3 (TED)", 1.00, "all English")]
for i, (lab, share, note) in enumerate(tr[::-1]):
    ax.barh(i, share, height=0.55, color="#2a78d6")
    ax.barh(i, 1 - share, left=share, height=0.55, color="#cde2fb")
    ax.text(1.02, i, note, va="center", fontsize=7, color=INK2)
ax.set_yticks(range(3), [t[0] for t in tr[::-1]], fontsize=7)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
ax.set_xlabel("Share of training speech in English (dark) vs other languages (light)")
fig.savefig(OUT / "fig_h_trainlang.pdf")
plt.close(fig)

# ---------------------------------------------------------------- 8. job timeline
sa = pd.read_csv(H / "sacct_jobs.txt", sep="|")
sa = sa[sa.Start.astype(str).str.startswith("2026")].copy()
sa["Start"] = pd.to_datetime(sa.Start, errors="coerce")
sa["End"] = pd.to_datetime(sa.End.replace("Unknown", np.nan), errors="coerce")
sa["End"] = sa.End.fillna(pd.Timestamp("2026-11-21 15:40"))
sa["st"] = sa.State.str.split().str[0]
sa = sa[(sa.End - sa.Start) > pd.Timedelta(seconds=0)].sort_values("Start")
LAB = {"indicsync_sydiag": "Synchformer input check", "indicsync_pre": "06 face tracking",
       "indicsync_asd": "10 talking check", "indicsync_phon": "09 speech rate",
       "indicsync_int": "07 edited versions", "indicsync_judges2": "08 judge scoring",
       "judges_smoke": "08 smoke test", "judges_smoke2": "08 smoke test 2"}
days = [("2026-11-16 18:00", "2026-11-17 06:00"), ("2026-11-17 10:00", "2026-11-18 06:00"),
        ("2026-11-21 12:30", "2026-11-21 15:45")]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.4), sharey=True,
                         gridspec_kw={"width_ratios": [12, 20, 6]})
ylabels = [f"{r.JobID} {LAB.get(r.JobName, r.JobName)}" for r in sa.itertuples()]
for ax, (a, b) in zip(axes, days):
    for i, r in enumerate(sa.itertuples()):
        dur = (r.End - r.Start) / pd.Timedelta(days=1)
        ax.barh(i, max(dur, 0.004), left=mdates.date2num(r.Start), height=0.6,
                color=STATUS.get(r.st, "#8a8984"))
    ax.set_xlim(mdates.date2num(pd.Timestamp(a)), mdates.date2num(pd.Timestamp(b)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M" if ax is not axes[2] else "%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18] if ax is not axes[2] else [13, 15]))
    ax.tick_params(axis="x", labelsize=6.5)
axes[0].set_yticks(range(len(sa)), ylabels, fontsize=6.2)
axes[0].invert_yaxis()
for st, c in STATUS.items():
    axes[1].barh(np.nan, 0, color=c, label=st.lower())
axes[1].legend(loc="lower right", fontsize=6.5, ncol=4, bbox_to_anchor=(1.0, -0.42))
fig.suptitle("HPC jobs, 16 to 21 Nov (time axis cut; 18 to 21 Nov idle, host unreachable)", fontsize=8.5, y=0.97)
axes[0].set_title("16 to 17 Nov", fontsize=8)
axes[1].set_title("17 to 18 Nov", fontsize=8)
axes[2].set_title("21 Nov", fontsize=8)
fig.savefig(OUT / "fig_h_timeline.pdf")
plt.close(fig)

# ---------------------------------------------------------------- numbers
mm = sec("2. T1")[1]
r = mm[mm.judge == "syncnet_v2"].iloc[0]
nums["hone"] = f"{float(r.coef):.2f}"
nums["honelo"], nums["honehi"] = f"{float(r.lo):.2f}", f"{float(r.hi):.2f}"
with open(ROOT / "report/handoff_numbers.tex", "w") as f:
    for k, v in nums.items():
        key = re.sub(r"[^a-zA-Z]", "", k.replace("0", "zero").replace("1", "one").replace("2", "two"))
        f.write(f"\\newcommand{{\\h{key}}}{{{v}}}\n")
print(nums)
