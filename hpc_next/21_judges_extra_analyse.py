"""Analysis of PREREG_JUDGES.md (validity gate, J1, J2, J3). CPU only, a few minutes.

python hpc_next/21_judges_extra_analyse.py --extra <judges_extra.csv> \
    [--results hpc_next/results_hpc] [--table team_per_clip_hpc.csv] [--out hpc_next/results_hpc]

Reads the existing judges.csv too, so the tables cover every judge with one method.
Exclusions are analysis_core.prep's (TalkNet not_talking, face_rate < 0.6). z is standardised
per judge over that judge's scored rate-arm rows (r076, r100, r132, r1null; all shifts). This
differs from analysis_core (all versions), so SyncNet's gap reads 1.48 here vs 1.44 there.
CIs: speaker-clustered bootstrap, 2,000 resamples, seed 0, every judge in the same resample.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = ["syncnet_v2", "stable_syncnet", "synchformer"]
FAM_A = ["wav2lip_expert", "synchformer_as", "avh_large_vsr"]
FAM_B = ["avh_base_en", "avh_base_vox", "avh_base_ja"]
ROI = ["avh_base_en_rz", "avh_base_ja_meta"]
SYNCH = {"synchformer", "synchformer_as"}
OTHERS = ["hi", "ko", "zh"]


def load(results, table, extra):
    cols = ["uid", "version", "audio_shift", "judge", "score", "pred_offset"]
    parts = [pd.read_csv(results / "judges.csv", dtype={"uid": str}, usecols=cols)]
    if extra:
        parts.append(pd.read_csv(extra, dtype={"uid": str}, usecols=cols))
    j = pd.concat(parts, ignore_index=True)
    for c in ("score", "pred_offset", "audio_shift"):
        j[c] = pd.to_numeric(j[c], errors="coerce")
    j = j[j.score.notna() & j.version.str.startswith("r")]
    drop = set()
    a = pd.read_csv(results / "asd.csv", dtype={"uid": str}, on_bad_lines="skip")
    drop |= set(a[a.label_ai == "not_talking"].uid)
    p = pd.read_csv(results / "preprocess.csv", dtype={"uid": str}, on_bad_lines="skip")
    drop |= set(p[p.face_rate < 0.6].uid)
    j = j[~j.uid.isin(drop)]
    meta = pd.read_csv(table, dtype={"uid": str})[["uid", "group", "speaker_id"]]
    j = j.merge(meta, on="uid", how="left")
    j["speaker_id"] = j.speaker_id.astype(str)
    j["z"] = j.groupby("judge").score.transform(lambda s: (s - s.mean()) / (s.std() or 1))
    print(f"{len(j)} rows, {j.uid.nunique()} clips, {j.speaker_id.nunique()} speakers, "
          f"judges {sorted(j.judge.unique())}", flush=True)
    return j


def gate(j):
    rows = []
    for judge, d in j[j.version == "r1null"].groupby("judge"):
        p = d.pivot_table(index="uid", columns="audio_shift", values="pred_offset")
        g = d.groupby("uid").group.first()
        if judge in SYNCH:
            en = p.loc[p.index.isin(g[g == "en"].index), 0].dropna()
            rate, rule = float((en.abs() <= 5).mean()), "en shift 0 within 1 class"
            ok = rate >= 0.5
        else:
            p = p.dropna(subset=[-2, 0, 2])
            hit = ((p[-2] - p[0] - 2).abs() <= 1) & ((p[2] - p[0] + 2).abs() <= 1)
            rate, rule = float(hit.mean()), "tracks +-2 frame shift (all langs)"
            ok = rate >= 0.6
        lean = float(d[d.audio_shift == 0].pred_offset.median())
        rows.append(dict(judge=judge, rule=rule, rate=round(rate, 3), passes=ok,
                         median_pred_at_shift0=lean, clips=int(p.shape[0])))
    return pd.DataFrame(rows)


def stats(j):
    """Every statistic for every judge on one (possibly resampled) frame."""
    out = {}
    for judge, d in j.groupby("judge"):
        base = d[(d.version == "r100") & (d.audio_shift == 0)]
        tau = base[base.group == "en"].score.quantile(0.10)
        rej = base.assign(r=base.score < tau).groupby("group").r.mean()
        out[(judge, "rej_ja")] = rej.get("ja", np.nan)
        out[(judge, "rej_others")] = float((base[base.group.isin(OTHERS)].score < tau).mean())
        out[(judge, "excess_ja")] = out[(judge, "rej_ja")] - out[(judge, "rej_others")]
        n0 = d[(d.version == "r1null") & (d.audio_shift == 0)]
        m = n0.groupby("group").z.mean()
        out[(judge, "gap_en_ja")] = m.get("en", np.nan) - m.get("ja", np.nan)
        out[(judge, "d_ja")] = m.get("ja", np.nan) - n0[n0.group.isin(OTHERS)].z.mean()
        sp = d[d.audio_shift == 0].pivot_table(index=["uid", "group"], columns="version", values="z")
        if {"r132", "r1null"} <= set(sp.columns):
            dd = (sp["r132"] - sp["r1null"]).groupby(level="group").mean()
            for lang, v in dd.items():
                out[(judge, f"speed_{lang}")] = v
    for a, b in (("avh_base_ja", "avh_base_en"), ("avh_base_vox", "avh_base_en"),
                 ("avh_base_ja", "avh_base_vox"), ("avh_base_ja", "avh_base_en_rz"),
                 ("avh_base_ja_meta", "avh_base_en")):
        if (a, "d_ja") in out and (b, "d_ja") in out:
            out[(f"{a}-{b}", "J2_effect")] = out[(a, "d_ja")] - out[(b, "d_ja")]
    return out


def boot(j, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    spk = j.speaker_id.unique()
    by = {s: g for s, g in j.groupby("speaker_id")}
    reps = []
    for b in range(B):
        pick = rng.choice(spk, len(spk), replace=True)
        reps.append(stats(pd.concat([by[s] for s in pick], ignore_index=True)))
        if b % 200 == 0:
            print(f"bootstrap {b}/{B}", flush=True)
    return pd.DataFrame(reps)


def holm(p):
    p = pd.Series(p).dropna()
    order = p.sort_values().index
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return pd.Series(adj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default=None)
    ap.add_argument("--results", default=str(HERE / "results_hpc"))
    ap.add_argument("--table", default=str(HERE.parent / "team_per_clip_hpc.csv"))
    ap.add_argument("--out", default=str(HERE / "results_hpc"))
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    j = load(Path(a.results), a.table, a.extra)
    g = gate(j)
    point = stats(j)
    bs = boot(j, a.B)
    rows = []
    for key, v in point.items():
        s = bs[key].dropna() if key in bs else pd.Series(dtype=float)
        lo, hi = (s.quantile(0.025), s.quantile(0.975)) if len(s) else (np.nan, np.nan)
        p = 2 * min((s <= 0).mean(), (s >= 0).mean()) if len(s) else np.nan
        rows.append(dict(judge=key[0], stat=key[1], value=v, lo=lo, hi=hi, p_boot=p))
    t = pd.DataFrame(rows)
    a1 = t[(t.stat == "excess_ja") & t.judge.isin(FAM_A)].set_index("judge").p_boot
    t["p_holm_J1"] = t.apply(lambda r: holm(a1).get(r.judge, np.nan)
                             if r.stat == "excess_ja" and r.judge in FAM_A else np.nan, axis=1)
    out = Path(a.out)
    t.to_csv(out / "judges_extra_stats.csv", index=False)
    g.to_csv(out / "judges_extra_gate.csv", index=False)
    show = lambda s: t[t.stat == s].drop(columns="stat").round(3).to_markdown(index=False)
    md = ["# PREREG_JUDGES results", "",
          f"{j.uid.nunique()} clips, {j.speaker_id.nunique()} speakers. 95% CIs from a "
          f"speaker-clustered bootstrap ({a.B} resamples).", "",
          "## Validity gate", g.to_markdown(index=False), "",
          "## J1: Japanese excess rejection at the English 10% cutoff (r100, shift 0)",
          show("excess_ja"), "", "Japanese rejection rate", show("rej_ja"), "",
          "## en minus ja gap, SD (r1null, shift 0)", show("gap_en_ja"), "",
          "## J2: d_ja = z(ja) - z(hi, ko, zh), per judge", show("d_ja"), "",
          "J2 effects (difference of d_ja between models)", show("J2_effect"), "",
          "## J3: z(r132) - z(r1null), shift 0, per language"]
    for lang in ("en", "ja", "hi", "ko", "zh"):
        md += [f"{lang}", show(f"speed_{lang}"), ""]
    (out / "JUDGES_EXTRA.md").write_text("\n".join(md))
    print("\n".join(md[:12]))


if __name__ == "__main__":
    sys.exit(main())
