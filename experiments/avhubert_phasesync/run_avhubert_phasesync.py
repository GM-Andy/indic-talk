#!/usr/bin/env python3
"""Test whether Delta-Cosine and PhaseSync-Lite rescue AV-HuBERT Base English (PR #13).

Uses cached PR #13 layer-wise AV-HuBERT embeddings (avh_base_en, avh_base_vox,
avh_large_vsr, avh_base_ja) on the exact 577 clean TalkVid clips.
Strictly English-only training via 5-fold speaker-disjoint CV (3 seeds/fold).
Reports 95% speaker-clustered bootstrap CIs (1,000 resamples) and Swap AUC.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "scale_hpc"))
import common as C  # noqa: E402

AVH_ROOT = Path("/scratch/tanmay.mohan.ug24/indicsync_v2/internals/avh")
OUT_DIR = REPO / "experiments" / "avhubert_phasesync" / "results"
LANG_MAP = {"English": "en", "Japanese": "ja", "Hindi": "hi", "Korean": "ko", "Chinese": "zh"}
LANGS = ["en", "ja", "hi", "ko", "zh"]


def load_clean_meta():
    df = pd.read_csv(REPO / "team_per_clip_hpc.csv", dtype={"uid": str, "speaker_id": str})
    asd = pd.read_csv(REPO / "hpc_next" / "results_hpc" / "asd.csv", dtype={"uid": str}, on_bad_lines="skip")
    prep = pd.read_csv(REPO / "hpc_next" / "results_hpc" / "preprocess.csv", dtype={"uid": str}, on_bad_lines="skip")
    drop = set(asd[asd["label_ai"] == "not_talking"]["uid"]) | set(prep[prep["face_rate"] < 0.6]["uid"])
    df = df[~df["uid"].isin(drop)].copy()
    df["lang"] = df["language"].map(LANG_MAP)
    df = df[df["lang"].isin(LANGS)].copy()
    df["dataset"] = "talkvid"
    df["ethnicity"] = "Unknown"
    return df[["uid", "lang", "speaker_id", "dataset", "ethnicity"]].drop_duplicates("uid").reset_index(drop=True)


def load_model_embs(model_name, uids, layer=-1):
    mdir = AVH_ROOT / model_name
    emb = {}
    for u in uids:
        p = mdir / f"{u}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        v = np.asarray(d["v"][layer], dtype=np.float32)
        a = np.asarray(d["a"][layer], dtype=np.float32)
        if min(len(v), len(a)) >= 2 * C.VSHIFT + 8:
            emb[u] = (v, a)
    return emb


def compute_layer_dsr(model_name, df, max_per_lang=40):
    mdir = AVH_ROOT / model_name
    rows = []
    sub = df.groupby("lang").head(max_per_lang)
    for _, r in sub.iterrows():
        p = mdir / f"{r['uid']}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        n_layers = d["v"].shape[0]
        for li in range(n_layers):
            rows.append({
                "model": model_name,
                "layer": li,
                "lang": r["lang"],
                "v_dsr": C.dsr(d["v"][li]),
                "a_dsr": C.dsr(d["a"][li]),
            })
    return pd.DataFrame(rows)


def run_cv_phasesync(df, emb, partners, device, seeds=(0, 1, 2), n_folds=5, epochs=40):
    """5-fold speaker-disjoint CV on English; zero non-English training clips."""
    en_df = df[df["lang"] == "en"].copy()
    non_en_df = df[df["lang"] != "en"].copy()
    en_spks = sorted(en_df["speaker_id"].unique().tolist())
    rng = np.random.default_rng(42)
    rng.shuffle(en_spks)
    folds = [set(en_spks[i::n_folds]) for i in range(n_folds)]

    en_oof_rows = []
    non_en_acc = {u: {"pos": [], "swap": [], "off": []} for u in non_en_df["uid"]}

    for fi in range(n_folds):
        te_spks = folds[fi]
        va_spks = folds[(fi + 1) % n_folds]
        tr_spks = set(en_spks) - te_spks - va_spks
        tr_uids = en_df[en_df["speaker_id"].isin(tr_spks)]["uid"].tolist()
        va_uids = en_df[en_df["speaker_id"].isin(va_spks)]["uid"].tolist()
        te_en_sub = en_df[en_df["speaker_id"].isin(te_spks)]
        assert set(tr_spks).isdisjoint(te_spks) and set(va_spks).isdisjoint(te_spks)

        fold_en_seed = {u: {"pos": [], "swap": [], "off": []} for u in te_en_sub["uid"]}
        for s in seeds:
            model = C.train_adapter("pslite", tr_uids, va_uids, emb, seed=s + 10 * fi,
                                    device=device, epochs=epochs, batch=16, seg_len=50,
                                    log=lambda msg: None)
            for _, r in te_en_sub.iterrows():
                u = r["uid"]
                if u not in emb or u not in partners:
                    continue
                c, o = C.adapter_score(model, *emb[u], device)
                cs, _ = C.adapter_score(model, emb[u][0], emb[partners[u]][1], device)
                fold_en_seed[u]["pos"].append(c)
                fold_en_seed[u]["swap"].append(cs)
                fold_en_seed[u]["off"].append(o)
            for _, r in non_en_df.iterrows():
                u = r["uid"]
                if u not in emb or u not in partners:
                    continue
                c, o = C.adapter_score(model, *emb[u], device)
                cs, _ = C.adapter_score(model, emb[u][0], emb[partners[u]][1], device)
                non_en_acc[u]["pos"].append(c)
                non_en_acc[u]["swap"].append(cs)
                non_en_acc[u]["off"].append(o)

        for u, d in fold_en_seed.items():
            if d["pos"]:
                en_oof_rows.append({
                    "uid": u,
                    "score_pos": float(np.mean(d["pos"])),
                    "score_swap": float(np.mean(d["swap"])),
                    "offset_pos": int(np.median(d["off"])),
                    "score_amp05": np.nan,
                })
        print(f"    fold {fi+1}/{n_folds} done (n_tr={len(tr_uids)}, n_te_en={len(te_en_sub)})", flush=True)

    non_en_rows = []
    for u, d in non_en_acc.items():
        if d["pos"]:
            non_en_rows.append({
                "uid": u,
                "score_pos": float(np.mean(d["pos"])),
                "score_swap": float(np.mean(d["swap"])),
                "offset_pos": int(np.median(d["off"])),
                "score_amp05": np.nan,
            })
    sc_df = pd.DataFrame(en_oof_rows + non_en_rows)
    return df.merge(sc_df, on="uid", how="inner")


def eval_and_record(name, eval_df, results):
    res = C.evaluate(eval_df, LANGS, ref_lang="en", n_boot=1000)
    res["method"] = name
    results.append(res)
    print(
        f"  {name:42s} | ja FRR={C.fmt_ci(res, 'frr_en10_ja')} | gap={C.fmt_ci(res, 'en_ja_gap_sd', 2)} "
        f"| AUC en/ja={res['swap_auc_en']:.3f}/{res['swap_auc_ja']:.3f} "
        f"| FAR1 ja={res['frr_far1_ja']:.1f}% | off en/ja={res['off_acc_en']:.1f}/{res['off_acc_ja']:.1f}%",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | threads: {torch.get_num_threads()}", flush=True)

    meta = load_clean_meta()
    print(f"Loaded {len(meta)} clean TalkVid clips: {meta['lang'].value_counts().to_dict()}", flush=True)

    if args.smoke:
        sub = meta.head(3)
        emb = load_model_embs("avh_base_en", sub["uid"].tolist(), layer=-1)
        assert len(emb) == 3, f"Expected 3 clips, got {len(emb)}"
        for u, (v, a) in emb.items():
            c0, o0 = C.curve_cos(v, a)
            c1, o1 = C.curve_delta_cos(v, a)
            assert np.isfinite(c0) and np.isfinite(c1)
            print(f"  smoke {u}: cos={c0:.4f} (off={o0}), delta_cos={c1:.4f} (off={o1}), v_dsr={C.dsr(v):.3f}")
        print("SMOKE TEST PASSED (3/3 AV-HuBERT clips).")
        return

    # 1. Layer-wise DSR diagnostic across all 4 AV-HuBERT models (reuse if already saved)
    dsr_csv = OUT_DIR / "avhubert_layer_dsr.csv"
    if dsr_csv.exists():
        print("=== 1. Loaded cached Layer-wise Visual & Audio DSR ===", flush=True)
        dsr_med = pd.read_csv(dsr_csv)
    else:
        print("=== 1. Layer-wise Visual & Audio DSR ===", flush=True)
        dsr_dfs = []
        for mname in ["avh_base_en", "avh_base_vox", "avh_large_vsr", "avh_base_ja"]:
            dsr_dfs.append(compute_layer_dsr(mname, meta, max_per_lang=40))
        dsr_all = pd.concat(dsr_dfs, ignore_index=True)
        dsr_med = dsr_all.groupby(["model", "layer", "lang"])[["v_dsr", "a_dsr"]].median().reset_index()
        dsr_med.to_csv(dsr_csv, index=False)
    for mname in ["avh_base_en", "avh_base_vox", "avh_large_vsr", "avh_base_ja"]:
        last_l = dsr_med[dsr_med["model"] == mname]["layer"].max()
        s = dsr_med[(dsr_med["model"] == mname) & (dsr_med["layer"] == last_l)].set_index("lang")
        print(f"  {mname} (L={last_l}) v_dsr: en={s.loc['en','v_dsr']:.3f} ja={s.loc['ja','v_dsr']:.3f} | "
              f"a_dsr: en={s.loc['en','a_dsr']:.3f} ja={s.loc['ja','a_dsr']:.3f}", flush=True)

    # 2. Stock vs Delta-Cosine vs PhaseSync-Lite (5-fold speaker-disjoint CV, 3 seeds)
    results = []
    for mname, run_ps in [
        ("avh_base_en", True),
        ("avh_base_vox", True),
        ("avh_large_vsr", True),
        ("avh_base_ja", False),
    ]:
        print(f"\n=== 2. Evaluating {mname} (last layer) ===", flush=True)
        emb = load_model_embs(mname, meta["uid"].tolist(), layer=-1)
        sub_meta = meta[meta["uid"].isin(emb)].reset_index(drop=True)
        partners = C.swap_partners(sub_meta)
        # Stock cosine LSE-C (matches PR #13)
        sc_stock = C.score_table(sub_meta, partners, C.curve_cos, emb)
        eval_and_record(f"{mname} Stock (Cosine)", sub_meta.merge(sc_stock, on="uid"), results)
        # Zero-training Delta-Cosine
        sc_dcos = C.score_table(sub_meta, partners, C.curve_delta_cos, emb)
        eval_and_record(f"{mname} + Delta-Cosine (0-train)", sub_meta.merge(sc_dcos, on="uid"), results)
        # PhaseSync-Lite (English-only 5-fold speaker-disjoint CV, 3 seeds)
        if run_ps:
            print(f"  Training PhaseSync-Lite on {mname} (5-fold CV x 3 seeds, English-only)...", flush=True)
            df_ps = run_cv_phasesync(sub_meta, emb, partners, device, seeds=(0, 1, 2), n_folds=5, epochs=40)
            eval_and_record(f"{mname} + PhaseSync-Lite (5f CV)", df_ps, results)

    # Also test mid-layer (layer 8 of 12) on avh_base_en to check if earlier Transformer layers are less English-biased
    print("\n=== 3. Mid-Layer Check on avh_base_en (Layer 8) ===", flush=True)
    emb_l8 = load_model_embs("avh_base_en", meta["uid"].tolist(), layer=8)
    sub_meta = meta[meta["uid"].isin(emb_l8)].reset_index(drop=True)
    partners_l8 = C.swap_partners(sub_meta)
    eval_and_record("avh_base_en (L8) Stock", sub_meta.merge(C.score_table(sub_meta, partners_l8, C.curve_cos, emb_l8), on="uid"), results)
    eval_and_record("avh_base_en (L8) + Delta-Cosine", sub_meta.merge(C.score_table(sub_meta, partners_l8, C.curve_delta_cos, emb_l8), on="uid"), results)
    df_ps_l8 = run_cv_phasesync(sub_meta, emb_l8, partners_l8, device, seeds=(0, 1, 2), n_folds=5, epochs=40)
    eval_and_record("avh_base_en (L8) + PhaseSync-Lite", df_ps_l8, results)

    # Save CSV, JSON, Figures, Markdown
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "avhubert_results_table.csv", index=False)
    payload = {
        "n_clips": int(len(meta)),
        "n_speakers": int(meta["speaker_id"].nunique()),
        "n_by_lang": meta["lang"].value_counts().to_dict(),
        "runtime_min": round((time.time() - t0) / 60.0, 2),
        "results": results,
    }
    with open(OUT_DIR / "avhubert_summary.json", "w") as f:
        json.dump(payload, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    names = [r["method"] for r in results]
    y = np.arange(len(names))
    frr = [r["frr_en10_ja"] for r in results]
    lo = [r["frr_en10_ja"] - r["frr_en10_ja_ci"][0] for r in results]
    hi = [r["frr_en10_ja_ci"][1] - r["frr_en10_ja"] for r in results]
    axes[0].barh(y, frr, xerr=[lo, hi], color="#c94c38", alpha=0.88, capsize=3)
    axes[0].axvline(10.0, color="#1f4e79", linestyle="--", label="10% English target")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Japanese FRR (%) at 10%-English bar")
    axes[0].set_title("A. AV-HuBERT Japanese FRR (Lower = Fairer)")
    axes[0].legend(fontsize=8)

    w = 0.35
    axes[1].barh(y - w / 2, [r["swap_auc_en"] for r in results], height=w, color="#1f4e79", label="English Swap AUC")
    axes[1].barh(y + w / 2, [r["swap_auc_ja"] for r in results], height=w, color="#2a8c6c", label="Japanese Swap AUC")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(names))
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.7, 1.01)
    axes[1].set_xlabel("Swap AUC (Higher = Better)")
    axes[1].set_title("B. Swapped-Audio Discrimination")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "avhubert_figures.png", dpi=160)
    plt.close(fig)

    lines = [
        "# AV-HuBERT Rescue Experiment: Delta-Cosine & PhaseSync-Lite",
        "",
        f"- Dataset: 577 clean TalkVid clips (PR #13 exact set, {payload['n_speakers']} speakers).",
        f"- Counts: {payload['n_by_lang']}. Runtime: {payload['runtime_min']} min.",
        "- Training: English-only, 5-fold speaker-disjoint CV (3 seeds/fold). Zero non-English training clips.",
        "- CIs: 95% speaker-clustered bootstrap (1,000 resamples).",
        "",
        "## Results",
        "| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | hi/ko/zh FRR | en/ja Swap AUC | ja FRR@1%FAR | en/ja Off ±1f |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        oth = "/".join(f"{r.get(f'frr_en10_{l}', np.nan):.1f}" for l in ["hi", "ko", "zh"])
        lines.append(
            f"| {r['method']} | {C.fmt_ci(r, 'frr_en10_ja')} | {C.fmt_ci(r, 'en_ja_gap_sd', 2)} | {oth} | "
            f"{r['swap_auc_en']:.3f}/{r['swap_auc_ja']:.3f} | {r['frr_far1_ja']:.1f}% | "
            f"{r['off_acc_en']:.1f}/{r['off_acc_ja']:.1f}% |"
        )
    with open(OUT_DIR / "AVHUBERT_REPORT.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"DONE in {payload['runtime_min']} min. Saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
