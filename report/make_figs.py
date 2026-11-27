"""Figures and numbers for report/report.tex.

Inputs: hpc_next/results (Kaggle run, 48 clips) and hpc_next/results_hpc (Plaksha HPC
scale-up, 615 sampled clips). Writes report/fig/*.pdf and report/numbers.tex.
Run from the repo root: python3 report/make_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
K = ROOT / "hpc_next/results"
H = ROOT / "hpc_next/results_hpc"
OUT = ROOT / "report/fig"
OUT.mkdir(parents=True, exist_ok=True)

LANGS = ["en", "hi", "ja", "ko", "zh"]
NAME = {"en": "English", "hi": "Hindi", "ja": "Japanese", "ko": "Korean", "zh": "Chinese"}
# validated categorical palette (slots 1-5, fixed order); contrast WARN -> every series is
# also labelled in text (axis tick or direct label), never colour alone
COL = dict(zip(LANGS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
JUDGES = ["syncnet_v2", "stable_syncnet", "synchformer"]
JNAME = {"syncnet_v2": "SyncNet v2 (0.2 s)", "stable_syncnet": "StableSyncNet (0.64 s)",
         "synchformer": "Synchformer (4.8 s)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})
nums = {}


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ------------------------------------------------------------------ Kaggle run (48 clips)
j = pd.read_csv(K / "judges.csv", dtype={"uid": str})
asd = pd.read_csv(K / "asd.csv", dtype={"uid": str})
drop = set(asd.loc[asd.label_ai == "not_talking", "uid"])
j = j[~j.uid.isin(drop)].copy()
j["lang"] = j.uid.str[:2]
nums["kaggleclips"] = j.uid.nunique()

# Fig: rejection at r = 1.0 (r100, as in summary.md), shift 0, threshold = 10th pct of English
base = j[(j.version == "r100") & (j.audio_shift == 0)]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for ax, jd in zip(axes, JUDGES):
    b = base[base.judge == jd]
    tau = b.loc[b.lang == "en", "score"].quantile(0.10)
    for i, L in enumerate(LANGS):
        s = b.loc[b.lang == L, "score"].dropna()
        k, n = int((s < tau).sum()), len(s)
        lo, hi = wilson(k, n)
        ax.bar(i, k / n, width=0.62, color=COL[L], edgecolor="white", linewidth=1)
        ax.errorbar(i, k / n, yerr=[[k / n - lo], [hi - k / n]], color=INK2, capsize=2, lw=0.8)
        ax.text(i, hi + 0.03, f"{k}/{n}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.axhline(0.10, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(5), [NAME[L] for L in LANGS], rotation=35, ha="right")
    ax.set_title(JNAME[jd])
    ax.set_ylim(0, 1.1)
axes[0].set_ylabel("Share rejected")
fig.savefig(OUT / "fig_reject_kaggle.pdf")
plt.close(fig)

# Fig: dose response, SyncNet + StableSyncNet, mean z per language vs rate
rate = {"r076": 0.76, "r1null": 1.0, "r132": 1.32}
d = j[j.version.isin(rate) & (j.audio_shift == 0)].copy()
d["r"] = d.version.map(rate)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ax, jd in zip(axes, JUDGES):
    s = d[d.judge == jd].copy()
    s["z"] = (s.score - s.score.mean()) / s.score.std()
    for L in LANGS:
        g = s[s.lang == L].groupby("r").z
        m, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.errorbar(m.index, m.values, yerr=se.values, color=COL[L], lw=2, marker="o", ms=4,
                    capsize=2, label=NAME[L])
    ax.set_xscale("log")
    ax.set_xticks([0.76, 1.0, 1.32], ["0.76x", "1.0x", "1.32x"])
    ax.minorticks_off()
    ax.set_xlim(0.72, 1.40)
    ax.set_title(JNAME[jd])
    ax.set_xlabel("Playback rate (audio + video)")
axes[0].set_ylabel("Judge score (z, mean $\\pm$ SE)")
axes[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
fig.savefig(OUT / "fig_dose_kaggle.pdf")
plt.close(fig)

# Fig: SyncNet offset accuracy at true shifts by version
acc = j[(j.judge == "syncnet_v2") & j.version.isin(rate)].copy()
acc["ok"] = (acc.pred_offset + acc.audio_shift).abs() <= 1
fig, ax = plt.subplots(figsize=(4.6, 2.4))
w = 0.26
for vi, (v, lab) in enumerate([("r076", "0.76x"), ("r1null", "1.0x"), ("r132", "1.32x")]):
    for i, L in enumerate(LANGS):
        s = acc[(acc.version == v) & (acc.lang == L)].ok
        shade = {0: 0.45, 1: 0.75, 2: 1.0}[vi]
        ax.bar(i + (vi - 1) * w, s.mean(), width=w * 0.92, color=COL[L], alpha=shade,
               edgecolor="white", linewidth=0.8)
for vi, lab in enumerate(["0.76x", "1.0x", "1.32x"]):
    ax.text(0 + (vi - 1) * w, 0.03, lab, rotation=90, fontsize=6, color="white", ha="center",
            va="bottom")
ax.set_xticks(range(5), [NAME[L] for L in LANGS])
ax.set_ylabel("SyncNet offset accuracy\n(|error| $\\leq$ 1 frame)")
ax.set_ylim(0, 1)
fig.savefig(OUT / "fig_offset_kaggle.pdf")
plt.close(fig)

# Fig: tracker agreement (MediaPipe vs FAN lip speed) at r = 1.0
t = j[(j.version == "r1null") & (j.judge == "syncnet_v2") & (j.audio_shift == 0)]
fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.9), sharex=True, sharey=True)
for ax, L in zip(axes, LANGS):
    s = t[t.lang == L]
    r = np.corrcoef(s.lip_speed_mp, s.lip_speed_fan)[0, 1]
    ax.scatter(s.lip_speed_mp, s.lip_speed_fan, s=16, color=COL[L], edgecolor="white", lw=0.6)
    ax.set_title(f"{NAME[L]}\nr = {r:.2f}")
    ax.set_xlabel("MediaPipe")
axes[0].set_ylabel("FAN")
fig.savefig(OUT / "fig_trackers_kaggle.pdf")
plt.close(fig)

# ------------------------------------------------------------------ Synchformer diagnostic
sd = pd.read_csv(H / "synch_diag.csv", dtype={"uid": str})
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
rng = np.random.default_rng(0)
for ax, inp, title in zip(axes, ["full", "crop"], ["Full frame (as trained)", "224 px face crop (as run)"]):
    s = sd[sd.input == inp]
    xs = np.array([-10, 10])
    ax.plot(xs, -xs, color=INK2, lw=1, ls="--", label="correct (pred = -shift)")
    ax.plot(xs, -xs + 5, color=INK2, lw=1, ls=":", label="correct + 0.2 s")
    for L in ["en", "ja"]:
        q = s[s.lang == L]
        ax.scatter(q["shift"] + rng.uniform(-0.8, 0.8, len(q)) + (-0.6 if L == "en" else 0.6),
                   q.pred_frames, s=14, color=COL[L], edgecolor="white", lw=0.5, label=NAME[L])
    med = s.groupby("shift").pred_frames.median()
    ax.plot(med.index, med.values, color=INK, lw=1.6, marker="_", ms=10, label="median")
    ax.set_title(title)
    ax.set_xlabel("Applied audio delay (frames)")
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_ylim(-22, 30)
    n_out = int((s.pred_frames.abs() > 25).sum())
    ax.text(-11, -20, f"{n_out} predictions beyond $\\pm$25 not shown", fontsize=6.5, color=INK2)
axes[0].set_ylabel("Predicted offset (frames)")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7)
fig.savefig(OUT / "fig_synch_diag.pdf")
plt.close(fig)
for inp in ["full", "crop"]:
    s = sd[sd.input == inp]
    nums[f"synchacc{inp}"] = f"{(s.err_neg <= 2.5).mean() * 100:.0f}"
    nums[f"synchaccshift{inp}"] = f"{((s.pred_frames + s['shift'] - 5).abs() <= 2.5).mean() * 100:.0f}"
nums["synchn"] = sd.uid.nunique()

# ------------------------------------------------------------------ HPC sample flow
samp = pd.read_csv(H / "judge_sample.csv", dtype={"uid": str})
pre = pd.read_csv(H / "preprocess.csv", dtype={"uid": str})
ha = pd.read_csv(H / "asd.csv", dtype={"uid": str})
stages = {}
stages["Sampled"] = samp.groupby("group").size()
pre["lang"] = pre.uid.str[:2]
stages["Downloaded"] = pre.groupby("lang").size()
ok_face = pre[pre.face_rate >= 0.6]
stages["Face on $\\geq$60% frames"] = ok_face.groupby("lang").size()
nt = set(ha.loc[ha.label_ai == "not_talking", "uid"])
final = ok_face[~ok_face.uid.isin(nt)]
stages["Talking (human or ASD)"] = final.groupby("lang").size()
flow = pd.DataFrame(stages).loc[LANGS].fillna(0).astype(int)
flow.loc["Total"] = flow.sum()
flow.to_csv(OUT / "flow.csv")
nums["finalclips"] = int(flow.loc["Total"].iloc[-1])
nums["sampled"] = int(flow.loc["Total"].iloc[0])
nums["downloaded"] = int(flow.loc["Total"].iloc[1])
with open(OUT / "flow_rows.tex", "w") as f:
    for L in LANGS + ["Total"]:
        lab = NAME.get(L, "\\textbf{Total}")
        f.write(lab + " & " + " & ".join(str(v) for v in flow.loc[L]) + " \\\\\n")

# ------------------------------------------------------------------ phonetic bug
ph = pd.read_csv(H / "phonetic_v1_spikes.csv", dtype={"uid": str})     # before the fix
ph2 = pd.read_csv(H / "phonetic.csv", dtype={"uid": str})              # after the fix
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, data, title in zip(axes, [ph, ph2], ["Before fix (sum of letter spikes)",
                                             "After fix (word extents)"]):
    ax.axhspan(3, 8, color=GRID, alpha=0.8, lw=0)
    ax.text(4.6, 5.5, "typical speech\n3-8 syll/s", fontsize=6.5, color=INK2, ha="right",
            va="center")
    for i, L in enumerate(LANGS):
        v = data.loc[data.language == L, "syll_rate"].dropna()
        bp = ax.boxplot(v, positions=[i], widths=0.5, patch_artist=True, showfliers=False)
        for b in bp["boxes"]:
            b.set(facecolor=COL[L], edgecolor=INK2, lw=0.8)
        for k in ("whiskers", "caps", "medians"):
            for e in bp[k]:
                e.set(color=INK2, lw=0.8)
    ax.set_xticks(range(5), [NAME[L] for L in LANGS], rotation=25, ha="right")
    ax.set_title(title)
    ax.set_ylim(0, 45)
axes[0].set_ylabel("Vowel letters per second")
fig.savefig(OUT / "fig_phonetic_bug.pdf")
plt.close(fig)
nums["sylmed"] = f"{ph.syll_rate.median():.1f}"
nums["sylmedfix"] = f"{ph2.syll_rate.median():.1f}"
nums["speechsfix"] = f"{ph2.speech_s.median():.1f}"
med = ph2.groupby("language").syll_rate.median()
for L in LANGS:
    nums[f"syl{L}"] = f"{med[L]:.1f}"

with open(OUT.parent / "numbers.tex", "w") as f:
    for k, v in nums.items():
        f.write(f"\\newcommand{{\\n{k.replace('_', '')}}}{{{v}}}\n")
print(nums)
print(flow)
