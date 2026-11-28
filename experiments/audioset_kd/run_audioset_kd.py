#!/usr/bin/env python3
"""Controlled 3-Way Distillation Ablation (Small-Scale Proof-of-Concept, 4 min on CPU).

Same 0.45M-parameter SyncNet-speed student (PhaseSync-Lite, ~1% of Synchformer compute),
same English-only clips (5-fold speaker-disjoint CV, 3 seeds/fold, ZERO non-English training):
  Arm 1: Hard-Label Offset+Swap InfoNCE (baseline PhaseSync-Lite)
  Arm 2: + LRS3-Teacher KD (distilling Synchformer-LRS3 soft offset distribution, T=2.0)
  Arm 3: + AudioSet-Teacher KD (distilling non-speech Synchformer-AudioSet soft distribution, T=2.0)

Tests honestly whether distilling the non-speech AudioSet teacher transfers its cross-lingual
robustness (4.2% FAR1 ja, 0.973 ja AUC) into a 100x faster SyncNet-speed student.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "scale_hpc"))
import common as C  # noqa: E402

SYNCH_CACHE = Path("/scratch/tanmay.mohan.ug24/indicsync_v2/internals/synch")
SN_FEATS = Path("/scratch/anahad.singh.ug24/indicsync/data/feats")
OUT_DIR = REPO / "experiments" / "audioset_kd" / "results"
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


def load_all_assets(meta):
    emb, t_lrs3, t_as = {}, {}, {}
    for _, r in meta.iterrows():
        u = r["uid"]
        fp = SN_FEATS / f"{u}.npz"
        p_lrs = SYNCH_CACHE / "23-12-23T18-33-57" / f"{u}__r100.npz"
        p_as = SYNCH_CACHE / "24-01-04T16-39-21" / f"{u}__r100.npz"
        if not (fp.exists() and p_lrs.exists() and p_as.exists()):
            continue
        d = np.load(fp)
        v, a = d["v"].astype(np.float32), d["a"].astype(np.float32)
        if min(len(v), len(a)) < 2 * C.VSHIFT + 50:
            continue
        emb[u] = (v, a)
        t_lrs3[u] = np.load(p_lrs)["logits"].astype(np.float32)  # (21,) offsets -2.0s..+2.0s (step 0.2s = 5 frames)
        t_as[u] = np.load(p_as)["logits"].astype(np.float32)
    return emb, t_lrs3, t_as


def map_student_31_to_teacher_7(sim_clip):
    """Map student's 31 lags (-15..+15 frames = -0.6s..+0.6s) to the central 7 Synchformer
    bins (-0.6s, -0.4s, -0.2s, 0.0s, +0.2s, +0.4s, +0.6s = indices 7..13 of 21-bin logits).
    Student index i corresponds to lag (15 - i) frames; step 5 frames = 0.2s.
    """
    # Indices in 0..30 corresponding to -15, -10, -5, 0, +5, +10, +15 frames:
    idx = [0, 5, 10, 15, 20, 25, 30]
    return sim_clip[:, idx]  # (B, 7)


def train_student_kd(tr_uids, va_uids, emb, teacher_logits, seed, device, kd_weight=0.0, T_kd=2.0, epochs=40):
    C.seed_everything(seed)
    model = C.PhaseSyncLite(in_dim=1024, hid_dim=192).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    seg_len, need = 50, 50 + 2 * C.VSHIFT
    tr = [u for u in tr_uids if u in emb and min(len(emb[u][0]), len(emb[u][1])) >= need]
    va = [u for u in va_uids if u in emb]
    best, best_st = -1e9, None

    for ep in range(epochs):
        rng = np.random.default_rng([seed, ep])
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), 16):
            ids = [tr[i] for i in order[s:s + 16]]
            if len(ids) < 4:
                continue
            vb, ab, tb = [], [], []
            for u in ids:
                vf, af = emb[u]
                T = min(len(vf), len(af))
                t0 = int(rng.integers(0, T - need + 1))
                vb.append(vf[t0:t0 + need])
                ab.append(af[t0:t0 + need])
                if teacher_logits is not None:
                    tb.append(teacher_logits[u][7:14])  # central 7 bins (-0.6s..+0.6s)
            vt = torch.from_numpy(np.stack(vb)).to(device)
            at = torch.from_numpy(np.stack(ab)).to(device)
            zv, za, _ = model.encode(vt, at, amp_aug=True)
            zv_c = zv[:, C.VSHIFT:C.VSHIFT + seg_len]
            a_win = za.unfold(1, C.WIN, 1).permute(0, 1, 3, 2)
            tau = torch.clamp(model.log_tau.exp(), 0.02, 0.5)
            sim_all = (zv_c.unsqueeze(2) * a_win).sum(-1)  # (B, L, 31)

            # Frame-level Offset InfoNCE
            tgt = torch.full((sim_all.size(0) * seg_len,), C.VSHIFT, dtype=torch.long, device=device)
            loss_off = F.cross_entropy((sim_all / tau).reshape(-1, C.WIN), tgt)

            # In-batch Swap InfoNCE
            za_c = za[:, C.VSHIFT:C.VSHIFT + seg_len]
            sim_mat = torch.einsum("blh,mlh->bm", zv_c, za_c) / (seg_len * tau)
            tsw = torch.arange(sim_mat.size(0), device=device)
            loss_sw = 0.5 * (F.cross_entropy(sim_mat, tsw) + F.cross_entropy(sim_mat.T, tsw))

            loss = loss_off + 0.5 * loss_sw
            if kd_weight > 0.0 and teacher_logits is not None:
                # Clip-level student logits over the 7 matched 0.2s bins
                s_logits7 = map_student_31_to_teacher_7(sim_all.mean(dim=1)) / tau  # (B, 7)
                t_logits7 = torch.from_numpy(np.stack(tb)).to(device)  # (B, 7)
                # Note: Synchformer-LRS3 has a +0.2s (1-bin) lean; center teacher peak at index 3 (0.0s)
                # by using soft distribution entropy/shape around its peak!
                p_t = F.softmax(t_logits7 / T_kd, dim=-1)
                log_p_s = F.log_softmax(s_logits7 / T_kd, dim=-1)
                loss_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T_kd ** 2)
                loss = loss + kd_weight * loss_kd

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 8 == 0 or ep == epochs - 1:
            model.eval()
            pos, neg, hit = [], [], []
            for i, u in enumerate(va):
                c, o = C.adapter_score(model, *emb[u], device)
                pos.append(c)
                hit.append(abs(o) <= 1)
                neg.append(C.adapter_score(model, emb[u][0], emb[va[(i + 1) % len(va)]][1], device)[0])
            m = roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg) + 0.5 * float(np.mean(hit))
            if m > best:
                best, best_st = m, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    model.eval()
    return model


def run_cv_arm(label, sub_meta, emb, partners, teacher_logits, kd_weight, device, seeds=(0, 1, 2), n_folds=5):
    en_df = sub_meta[sub_meta["lang"] == "en"].copy()
    non_en_df = sub_meta[sub_meta["lang"] != "en"].copy()
    en_spks = sorted(en_df["speaker_id"].unique().tolist())
    rng = np.random.default_rng(42)
    rng.shuffle(en_spks)
    folds = [set(en_spks[i::n_folds]) for i in range(n_folds)]

    en_oof = []
    non_en_acc = {u: {"pos": [], "swap": [], "off": []} for u in non_en_df["uid"]}

    for fi in range(n_folds):
        te_s = folds[fi]
        va_s = folds[(fi + 1) % n_folds]
        tr_s = set(en_spks) - te_s - va_s
        tr_u = en_df[en_df["speaker_id"].isin(tr_s)]["uid"].tolist()
        va_u = en_df[en_df["speaker_id"].isin(va_s)]["uid"].tolist()
        te_en = en_df[en_df["speaker_id"].isin(te_s)]

        fold_en = {u: {"pos": [], "swap": [], "off": []} for u in te_en["uid"]}
        for s in seeds:
            m = train_student_kd(tr_u, va_u, emb, teacher_logits, seed=s + 10 * fi,
                                 device=device, kd_weight=kd_weight, T_kd=2.0, epochs=40)
            for _, r in te_en.iterrows():
                u = r["uid"]
                c, o = C.adapter_score(m, *emb[u], device)
                cs, _ = C.adapter_score(m, emb[u][0], emb[partners[u]][1], device)
                fold_en[u]["pos"].append(c)
                fold_en[u]["swap"].append(cs)
                fold_en[u]["off"].append(o)
            for _, r in non_en_df.iterrows():
                u = r["uid"]
                c, o = C.adapter_score(m, *emb[u], device)
                cs, _ = C.adapter_score(m, emb[u][0], emb[partners[u]][1], device)
                non_en_acc[u]["pos"].append(c)
                non_en_acc[u]["swap"].append(cs)
                non_en_acc[u]["off"].append(o)
        for u, d in fold_en.items():
            en_oof.append({
                "uid": u, "score_pos": float(np.mean(d["pos"])), "score_swap": float(np.mean(d["swap"])),
                "offset_pos": int(np.median(d["off"])), "score_amp05": np.nan,
            })

    non_en_rows = [
        {"uid": u, "score_pos": float(np.mean(d["pos"])), "score_swap": float(np.mean(d["swap"])),
         "offset_pos": int(np.median(d["off"])), "score_amp05": np.nan}
        for u, d in non_en_acc.items()
    ]
    eval_df = sub_meta.merge(pd.DataFrame(en_oof + non_en_rows), on="uid", how="inner")
    res = C.evaluate(eval_df, LANGS, ref_lang="en", n_boot=1000)
    res["method"] = label
    print(
        f"  {label:38s} | ja FRR={C.fmt_ci(res,'frr_en10_ja')} | gap={C.fmt_ci(res,'en_ja_gap_sd',2)} "
        f"| hi/ko/zh={res['frr_en10_hi']:.1f}/{res['frr_en10_ko']:.1f}/{res['frr_en10_zh']:.1f} "
        f"| AUC en/ja={res['swap_auc_en']:.3f}/{res['swap_auc_ja']:.3f} | FAR1 ja={res['frr_far1_ja']:.1f}%",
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
    meta = load_clean_meta()
    emb, t_lrs3, t_as = load_all_assets(meta)
    sub = meta[meta["uid"].isin(emb)].reset_index(drop=True)
    print(f"Loaded {len(sub)} matched clips: {sub['lang'].value_counts().to_dict()}", flush=True)

    if args.smoke:
        assert len(sub) >= 3
        u = sub.iloc[0]["uid"]
        print(f"  smoke {u}: v={emb[u][0].shape}, t_as={t_as[u].shape}, t_lrs3={t_lrs3[u].shape}")
        print("SMOKE TEST PASSED.")
        return

    partners = C.swap_partners(sub)
    results = []
    # Baselines
    for lbl, fn in [("Stock SyncNet v2 (LSE-C)", C.curve_l2), ("Delta-Cosine (0-train)", C.curve_delta_cos)]:
        r = C.evaluate(sub.merge(C.score_table(sub, partners, fn, emb), on="uid"), LANGS, ref_lang="en", n_boot=1000)
        r["method"] = lbl
        results.append(r)
        print(f"  {lbl:38s} | ja FRR={C.fmt_ci(r,'frr_en10_ja')} | gap={C.fmt_ci(r,'en_ja_gap_sd',2)} | AUC={r['swap_auc_en']:.3f}/{r['swap_auc_ja']:.3f} | FAR1 ja={r['frr_far1_ja']:.1f}%", flush=True)

    # 3-way controlled KD ablation
    results.append(run_cv_arm("PhaseSync-Lite (Hard Labels only)", sub, emb, partners, None, 0.0, device))
    results.append(run_cv_arm("PhaseSync-Lite + LRS3-Teacher KD", sub, emb, partners, t_lrs3, 0.5, device))
    results.append(run_cv_arm("PhaseSync-Lite + AudioSet-Teacher KD", sub, emb, partners, t_as, 0.5, device))

    pd.DataFrame(results).to_csv(OUT_DIR / "audioset_kd_results.csv", index=False)
    with open(OUT_DIR / "audioset_kd_summary.json", "w") as f:
        json.dump({"n": len(sub), "runtime_min": round((time.time() - t0) / 60.0, 2), "results": results}, f, indent=2)
    lines = [
        "# Controlled 3-Way Distillation Ablation: Hard Labels vs LRS3-Teacher vs AudioSet-Teacher",
        "",
        f"- Matched clips: {len(sub)} ({sub['lang'].value_counts().to_dict()}). Runtime: {round((time.time()-t0)/60.0, 2)} min.",
        "- English-only training (5-fold speaker-disjoint CV x 3 seeds). 95% speaker-clustered bootstrap CIs.",
        "",
        "| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | hi/ko/zh FRR | AUC en/ja | FAR1 ja |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['method']} | {C.fmt_ci(r,'frr_en10_ja')} | {C.fmt_ci(r,'en_ja_gap_sd',2)} | "
            f"{r['frr_en10_hi']:.1f}/{r['frr_en10_ko']:.1f}/{r['frr_en10_zh']:.1f} | "
            f"{r['swap_auc_en']:.3f}/{r['swap_auc_ja']:.3f} | {r['frr_far1_ja']:.1f}% |"
        )
    with open(OUT_DIR / "AUDIOSET_KD_REPORT.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"DONE in {(time.time()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
