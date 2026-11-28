"""Swarm internals S8 (PREREG_SWEEP.md): does an internal edit cut the language-selective false
rejects that judges show on degraded video?

Inputs: RESULTS/probe_int_<judge>_*of*.csv (clean, r100) and probe_int_<judge>@<ver>_*of*.csv
(degraded video, clean audio), same conditions, same uids. Columns uid, cond, pos, neg0, neg1.

For each condition c the acceptance threshold is recalibrated on that edited judge: tau_c = the
FR_Q quantile (default 0.10) of clean English positives under c. So every edited judge rejects
FR_Q of clean English by construction, and only the shift under degradation is compared.
  FRR(l, v, c)      share of language-l positives below tau_c at version v
  dFRR(l, v, c)     FRR(l, v, c) - FRR(l, clean, c)               (degradation-induced false rejects)
  excess(l, v, c)   dFRR(l, v, c) - dFRR(en, v, c)                 (language-selective part)
  A second pass (thr=fa05) puts tau_c at 5% false accepts on clean English swaps of the edited judge.
  cut(l, v, c)      1 - excess(l, v, c) / excess(l, v, raw)        (share of the excess the edit removes)
  auc(l, v, c)      swap AUC, positives vs both same-language swaps, at version v
Speaker-clustered bootstrap (resample speakers within language, thresholds re-estimated per draw).
Margin = cut(edit) - max cut over that edit's rank-matched controls (same tower|layer, names
rand*/pc*), paired in the same draws.
Env: RESULTS, JUDGES (comma list of judge tags, e.g. synchpmax_23-12-23T18-33-57,syncnet_v2),
     SAMPLE, BOOT, FR_Q, OUT_TAG.
"""
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as P  # noqa: E402

RES = Path(os.environ.get("RESULTS", "."))
BOOT = int(os.environ.get("BOOT", "1000"))
Q = float(os.environ.get("FR_Q", "0.10"))
THR = "pos10"          # set per pass in main: pos10 (primary) | fa05 (red-team convention)


def load(judge):
    out = []
    for f in glob.glob(str(RES / f"probe_int_{glob.escape(judge)}*_*of*.csv")):
        m = re.match(re.escape(f"probe_int_{judge}") + r"(@([^_]+(?:_[^_]+)*?))?_\d+of\d+\.csv$", Path(f).name)
        if not m:
            continue
        d = pd.read_csv(f, dtype={"uid": str}); d["ver"] = m.group(2) or "clean"; out.append(d)
    return pd.concat(out, ignore_index=True) if out else None


def stats(d, langs, idx_by_lang):
    """d: DataFrame for one condition with columns uid, ver, pos, neg0, neg1, lang. idx_by_lang: uids to use."""
    dd = d.set_index("uid")
    out = {}
    clean = dd[dd.ver == "clean"]
    en_c = clean.reindex(idx_by_lang["en"]).pos.dropna().values
    if len(en_c) < 5:
        return out
    if THR == "fa05":                                   # 5% false accepts on clean English swaps
        negs = np.concatenate([clean.reindex(idx_by_lang["en"])[c].dropna().values for c in ("neg0", "neg1") if c in clean])
        tau = np.quantile(negs, 0.95)
    else:
        tau = np.quantile(en_c, Q)
    for v, g in dd.groupby("ver"):
        for l in langs:
            x = g.reindex(idx_by_lang[l])
            pos = x.pos.dropna().values
            if len(pos) < 3:
                continue
            out[("frr", l, v)] = float((pos < tau).mean())
            negs = np.concatenate([x[c].dropna().values for c in ("neg0", "neg1") if c in x])
            if len(negs):
                out[("auc", l, v)] = float((pos[:, None] > negs[None]).mean() + 0.5 * (pos[:, None] == negs[None]).mean())
    return out


def derive(st, langs, vers):
    r = {}
    for v in vers:
        if v == "clean":
            continue
        try:
            den = st[("frr", "en", v)] - st[("frr", "en", "clean")]
        except KeyError:
            continue
        r[("dfrr", "en", v)] = den
        for l in langs:
            if l == "en" or ("frr", l, v) not in st or ("frr", l, "clean") not in st:
                continue
            d = st[("frr", l, v)] - st[("frr", l, "clean")]
            r[("dfrr", l, v)] = d; r[("excess", l, v)] = d - den
    return r


def main():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    lang_of = s.set_index("uid").lang; spk_of = s.set_index("uid").speaker
    global THR
    rows_all = []
    for THR, judge in [(t, j) for t in ("pos10", "fa05") for j in os.environ["JUDGES"].split(",") if j]:
        d = load(judge)
        if d is None:
            print(f"{judge}: no csv", flush=True); continue
        d = d[d.uid.isin(lang_of.index)].copy(); d["lang"] = d.uid.map(lang_of)
        nv = d[d.cond == "raw"].groupby("ver").uid.nunique()
        print(f"{judge}: clips per version {nv.to_dict()}", flush=True)
        d = d[d.ver.isin(nv[nv >= int(os.environ.get("MIN_CLIPS", "20"))].index)]                 # a version that was not materialised drops out
        vers = sorted(d.ver.unique(), key=lambda v: (v != "clean", v))
        # keep uids present at every version under raw (paired design)
        raw = d[d.cond == "raw"]; cnt = raw.groupby("uid").ver.nunique()
        keep = set(cnt[cnt == len(vers)].index); d = d[d.uid.isin(keep)]
        langs = [l for l in ["en", "ja", "ko", "zh", "hi"] if (d.lang == l).any()]
        conds = sorted(d.cond.unique()); bycond = {c: g for c, g in d.groupby("cond")}
        spk = {l: sorted({spk_of[u] for u in keep if lang_of[u] == l}) for l in langs}
        uids_of = {}
        for u in keep:
            uids_of.setdefault(spk_of[u], []).append(u)
        base_idx = {l: [u for sp in spk[l] for u in uids_of[sp]] for l in langs}
        point = {c: derive(st := stats(bycond[c], langs, base_idx), langs, vers) | st for c in conds}
        rng = np.random.default_rng(0); boots = {c: [] for c in conds}
        for _ in range(BOOT):
            idx = {l: [u for sp in rng.choice(spk[l], len(spk[l])) for u in uids_of[sp]] for l in langs}
            for c in conds:
                st = stats(bycond[c], langs, idx); boots[c].append(derive(st, langs, vers) | st)

        def ci(vals):
            v = np.array([x for x in vals if np.isfinite(x)])
            return (np.nan, np.nan) if len(v) < 10 else tuple(np.percentile(v, [2.5, 97.5]))

        for c in conds:
            tl = c.split("|")[1] + "|" + c.split("|")[2] if c.count("|") >= 3 else ""
            ctrls = [k for k in conds if tl and k != c and k.startswith(c.split("|")[0] + "|" + tl + "|")
                     and re.match(r"(rand|pc)", k.split("|")[-1])]
            for v in vers:
                for l in langs:
                    row = dict(thr=THR, judge=judge, cond=c, ver=v, lang=l, n_clips=len(base_idx[l]), n_spk=len(spk[l]))
                    for m in ("frr", "auc", "dfrr", "excess"):
                        k = (m, l, v); row[m] = point[c].get(k, np.nan)
                        row[m + "_lo"], row[m + "_hi"] = ci([b.get(k, np.nan) for b in boots[c]])
                    k = ("excess", l, v)
                    if c != "raw" and k in point["raw"] and k in point[c]:
                        cut = lambda pc, pr: 1 - pc[k] / pr[k] if (k in pc and k in pr and pr[k] != 0) else np.nan
                        row["cut"] = cut(point[c], point["raw"])
                        bc = [cut(b, br) for b, br in zip(boots[c], boots["raw"])]
                        row["cut_lo"], row["cut_hi"] = ci(bc)
                        if ctrls:
                            bm = [x - max(cut(bk[i], boots["raw"][i]) for bk in (boots[q] for q in ctrls))
                                  for i, x in enumerate(bc)]
                            row["margin_vs_ctrl"] = row["cut"] - max(cut(point[q], point["raw"]) for q in ctrls)
                            row["margin_lo"], row["margin_hi"] = ci(bm)
                    rows_all.append(row)
        print(f"{judge} [{THR}]: {len(keep)} paired clips, versions {vers}, {len(conds)} conditions", flush=True)
    out = pd.DataFrame(rows_all)
    f = RES / f"dose_summary_{os.environ.get('OUT_TAG', 'all')}.csv"; out.to_csv(f, index=False)
    if len(out):
        show = out[(out.lang != "en") & (out.ver != "clean")]
        cols = [c for c in ["thr", "judge", "cond", "ver", "lang", "excess", "excess_lo", "excess_hi", "cut", "cut_lo", "cut_hi",
                            "margin_vs_ctrl", "margin_lo", "auc"] if c in show]
        with pd.option_context("display.width", 250, "display.max_rows", 400):
            print(show[show.cond.str.match(r"raw|erase\|v\|L0\|lang|erase\|.*\|lang$")][cols].round(3).to_string(index=False))
    print("wrote", f, flush=True)


if __name__ == "__main__":
    main()
