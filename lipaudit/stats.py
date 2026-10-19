"""Per-language summaries with clip-level (cluster) bootstrap CIs.

Windows from one clip, and clips from one speaker, are correlated, so every bootstrap resamples whole
speakers (all their clips and windows together), never single windows.
"""

from collections import defaultdict

import numpy as np

B = 2000
KEEP_THRESHOLDS = (3, 4)  # LatentSync drops Sync-C < 3, PVSync drops < 4


def auc(pos, neg):
    """P(score of a true pair > score of a mismatched pair), ties count half (Mann-Whitney)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks)
    ranks = (sums / cnt)[inv]
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def ci(samples):
    s = np.asarray(samples, float)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return [np.nan, np.nan]
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def _cluster_draws(clusters, rng):
    """B bootstrap draws of cluster labels; each draw is a list of item indices."""
    labels = sorted(set(clusters))
    members = {c: [i for i, k in enumerate(clusters) if k == c] for c in labels}
    for _ in range(B):
        pick = rng.integers(0, len(labels), len(labels))
        yield [i for j in pick for i in members[labels[j]]]


def boot_mean(values, clusters, rng):
    """Mean over clips, CI from resampling whole clusters (speakers), so repeated speakers do not shrink it."""
    x = np.asarray(values, float)
    if len(x) == 0:
        return float("nan"), [np.nan, np.nan], np.array([np.nan])
    reps = np.array([x[idx].mean() for idx in _cluster_draws(list(clusters), rng)])
    return float(x.mean()), ci(reps), reps


def boot_auc(pairs_by_clip, cluster_of, rng):
    clips = list(pairs_by_clip)
    if not clips:
        return float("nan"), [np.nan, np.nan], np.array([np.nan])

    def one(sel):
        pos = [c for k in sel for lab, c in pairs_by_clip[k] if lab == 1]
        neg = [c for k in sel for lab, c in pairs_by_clip[k] if lab == 0]
        return auc(pos, neg)

    reps = np.array([one([clips[i] for i in idx])
                     for idx in _cluster_draws([cluster_of[c] for c in clips], rng)])
    return float(one(clips)), ci(reps), reps


def summarize(clip_rows, win_rows, disc_rows, widths, ref, min_clips, rng):
    langs = sorted({r["language"] for r in clip_rows})
    clip_by_lang = defaultdict(list)
    for r in clip_rows:
        clip_by_lang[r["language"]].append(r)

    acc = defaultdict(lambda: defaultdict(list))  # (lang, width) -> clip -> [correct...]
    for r in win_rows:
        acc[(r["language"], r["width"])][r["clip_id"]].append(r["correct"])
    pairs = defaultdict(lambda: defaultdict(list))
    for r in disc_rows:
        pairs[r["language"]][r["clip_id"]].append((r["label"], r["conf"]))

    speaker = {r["clip_id"]: r["speaker"] for r in clip_rows}
    out = {"ref": ref, "bootstrap": B, "resample_unit": "speaker", "languages": {}}
    reps_store = {}
    for lang in langs:
        rows = clip_by_lang[lang]
        if len(rows) < min_clips:
            continue
        res = {"n_clips": len(rows), "n_speakers": len({r["speaker"] for r in rows}),
               "face_px_median": float(np.median([r["face_px"] for r in rows])),
               "voiced_mean": float(np.mean([r["voiced"] for r in rows])),
               "share_native_lag_gt1": float(np.mean([abs(r["d_native"]) > 1 for r in rows]))}
        for key in ("sync_c", "lse_d"):
            m, c, reps = boot_mean([r[key] for r in rows], [r["speaker"] for r in rows], rng)
            res[key] = {"mean": m, "ci": c}
            reps_store[(lang, key)] = reps
        for t in KEEP_THRESHOLDS:  # share of real clips a confidence filter would keep
            key = f"keep_c{t:g}"
            m, c, reps = boot_mean([float(r["sync_c"] >= t) for r in rows], [r["speaker"] for r in rows], rng)
            res[key] = {"mean": m, "ci": c}
            reps_store[(lang, key)] = reps
        for w in widths:
            per_clip = [np.mean(v) for v in acc[(lang, w)].values()]
            m, c, reps = boot_mean(per_clip, [speaker[k] for k in acc[(lang, w)]], rng)
            res[f"offset_acc_w{w}"] = {"mean": m, "ci": c, "n_clips": len(per_clip),
                                       "n_windows": int(sum(len(v) for v in acc[(lang, w)].values()))}
            reps_store[(lang, f"offset_acc_w{w}")] = reps
        m, c, reps = boot_auc(pairs[lang], speaker, rng)
        res["disc_auc_w25"] = {"mean": m, "ci": c}
        reps_store[(lang, "disc_auc_w25")] = reps
        out["languages"][lang] = res

    if ref in out["languages"]:
        for lang, res in out["languages"].items():
            if lang == ref:
                continue
            diffs = {}
            for key in [k for k in res if isinstance(res[k], dict)]:
                d = reps_store[(lang, key)] - reps_store[(ref, key)]
                diffs[key] = {"diff": res[key]["mean"] - out["languages"][ref][key]["mean"], "ci": ci(d)}
            res["vs_ref"] = diffs
    return out


def _fmt(x, nd=2):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def to_markdown(summary, widths, ref):
    keys = (["sync_c", "lse_d"] + [f"keep_c{t:g}" for t in KEEP_THRESHOLDS]
            + [f"offset_acc_w{w}" for w in widths] + ["disc_auc_w25"])
    head = ["language", "clips", "face px"] + keys
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for lang, r in sorted(summary["languages"].items(), key=lambda kv: (kv[0] != ref, kv[0])):
        cells = [lang, str(r["n_clips"]), f"{r['face_px_median']:.0f}"]
        for k in keys:
            m, (lo, hi) = r[k]["mean"], r[k]["ci"]
            cell = f"{_fmt(m)} [{_fmt(lo)}, {_fmt(hi)}]"
            if "vs_ref" in r:
                d = r["vs_ref"][k]
                sig = "*" if d["ci"][0] > 0 or d["ci"][1] < 0 else ""
                cell += f" ({d['diff']:+.2f}{sig})"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Mean [95% speaker-bootstrap CI] (difference vs {ref}; * = CI of the difference excludes 0). "
                 "offset_acc_wN: share of N-embedding windows (about N/25 s) whose best lag is within +-1 frame "
                 "of the true lag after shifting the audio by -10..+10 frames. disc_auc_w25: AUC of SyncNet "
                 "confidence, true audio vs another clip's audio, 1 s windows. keep_cT: share of real clips with "
                 "Sync-C >= T (what a data filter at T would keep).")
    return "\n".join(lines)
