#!/usr/bin/env python3
"""Diagnostic A: Mechanistic Decomposition of Synchformer's Final Layer (Block 2 -> Block 3).

Compares Synchformer-LRS3 (23-12-23T18-33-57, speech-trained) vs Synchformer-AudioSet
(24-01-04T16-39-21, non-speech-trained) on the 577 clean TalkVid clips (cached V, A tokens).

Tests two competing hypotheses for why Synchformer's Block 2 has a ~1.08 SD Japanese gap
that shrinks to ~0.15 SD at the output while leaving a -1.64 SD entropy gap:
  H1 (Softmax Saturation Illusion): Final block inflates logit magnitudes so English hits
     the softmax ceiling while raw logit margins keep a large Japanese gap.
  H2 (Active Cross-Modal Recalibration): Specific attention heads or MLP channels in the
     final block actively cancel the language gap in representation space.

Includes:
  1. Sublayer-by-sublayer logit lens (B0_attn, B0_mlp, B1_attn, B1_mlp, B2_attn, B2_mlp)
     with p_peak, p0, logit margin, entropy, OFF-token norm, and same-language Swap AUC.
  2. Temperature sweep (T = 0.5, 1.0, 2.0, 4.0) to test softmax saturation masking.
  3. Causal ablations in final block (B2_attn, B2_mlp, and each of the 8 attention heads).
All CIs: 95% speaker-clustered bootstrap (1,000 resamples).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "scale_hpc"))
import common as C  # noqa: E402

SYNCH_ROOT = Path("/scratch/tanmay.mohan.ug24/indicsync_v2/software/Synchformer")
CACHE_ROOT = Path("/scratch/tanmay.mohan.ug24/indicsync_v2/internals/synch")
OUT_DIR = REPO / "experiments" / "synchformer_mech" / "results"
sys.path.insert(0, str(SYNCH_ROOT))

from omegaconf import OmegaConf  # noqa: E402
from utils.utils import instantiate_from_config  # noqa: E402

EXPS = {
    "synch_lrs3": "23-12-23T18-33-57",
    "synch_audioset": "24-01-04T16-39-21",
}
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
    return df[["uid", "lang", "speaker_id", "dataset"]].drop_duplicates("uid").reset_index(drop=True)


def load_global_transformer(exp_id):
    exp_dir = SYNCH_ROOT / "logs" / "sync_models" / exp_id
    cfg = OmegaConf.load(str(exp_dir / f"cfg-{exp_id}.yaml"))
    tr = instantiate_from_config(cfg.model.params.transformer)
    ck = torch.load(exp_dir / f"{exp_id}.pt", map_location="cpu", weights_only=False)["model"]
    sd = {k[len("transformer."):]: v for k, v in ck.items() if k.startswith("transformer.")}
    tr.load_state_dict(sd, strict=True)
    tr.eval()
    return tr


def embed_input(tr, v, a):
    B = v.size(0)
    off_tok = tr.OFF_tok.expand(B, -1, -1)
    mod_tok = tr.MOD_tok.expand(B, -1, -1)
    vn, an = tr.vis_in_lnorm(v), tr.aud_in_lnorm(a)
    x = torch.cat((off_tok, vn, mod_tok, an), dim=1)
    if hasattr(tr, "pos_emb_cfg"):
        x = tr.pos_emb_cfg(x)
    return x


def attn_with_head_ablation(attn_mod, x, ablate_head=None):
    """Exact SelfAttention forward, optionally zeroing one head before output projection."""
    B, T, D = x.size()
    nh = attn_mod.n_head
    hs = D // nh
    k = attn_mod.key(x).view(B, T, nh, hs).transpose(1, 2)
    q = attn_mod.query(x).view(B, T, nh, hs).transpose(1, 2)
    v = attn_mod.value(x).view(B, T, nh, hs).transpose(1, 2)
    att = F.softmax((q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs)), dim=-1)
    y = att @ v  # (B, nh, T, hs)
    if ablate_head is not None:
        y = y.clone()
        y[:, ablate_head, :, :] = 0.0
    y = y.transpose(1, 2).contiguous().view(B, T, D)
    return attn_mod.proj(y), att[:, :, 0, :]  # also return OFF-token attention weights (B, nh, T)


@torch.no_grad()
def forward_trace(tr, v, a):
    """Run all 3 blocks and return OFF-token logits & norms at every sublayer + final block ablations."""
    x = embed_input(tr, v, a)
    traces = {}

    def record(tag, h):
        h0 = h[:, 0, :]
        logits = tr.off_head(tr.ln_f(h0))
        traces[tag] = (logits.cpu().numpy(), torch.norm(h0, dim=-1).cpu().numpy())

    record("0_input", x)
    # Blocks 0 and 1 (exact)
    for bi in range(2):
        blk = tr.blocks[bi]
        x = x + blk.attn(blk.ln1(x))
        record(f"B{bi}_attn", x)
        x = x + blk.mlp(blk.ln2(x))
        record(f"B{bi}_mlp", x)

    # Final block (blocks[2]): full + ablations
    x_pre_final = x
    blk2 = tr.blocks[2]
    attn_out, off_att = attn_with_head_ablation(blk2.attn, blk2.ln1(x_pre_final), ablate_head=None)
    x_after_attn = x_pre_final + attn_out
    record("B2_attn", x_after_attn)
    mlp_out = blk2.mlp(blk2.ln2(x_after_attn))
    x_final = x_after_attn + mlp_out
    record("B2_mlp_final", x_final)

    # Ablation 1: zero B2_attn (keep B2_mlp)
    x_no_attn = x_pre_final + blk2.mlp(blk2.ln2(x_pre_final))
    record("abl_no_B2_attn", x_no_attn)
    # Ablation 2: zero B2_mlp (keep B2_attn) -> same as B2_attn
    # Ablation 3: zero each individual head h=0..7 in B2_attn (then run B2_mlp)
    for h in range(blk2.attn.n_head):
        ao_h, _ = attn_with_head_ablation(blk2.attn, blk2.ln1(x_pre_final), ablate_head=h)
        xh = x_pre_final + ao_h
        xh = xh + blk2.mlp(blk2.ln2(xh))
        record(f"abl_B2_head{h}", xh)

    return traces, off_att.cpu().numpy()


def logit_metrics(logits, T=1.0):
    """logits: (N, 21) -> dict of per-clip metrics."""
    z = logits / T
    z_shift = z - z.max(axis=1, keepdims=True)
    p = np.exp(z_shift)
    p = p / p.sum(axis=1, keepdims=True)
    p_peak = p.max(axis=1)
    p0 = p[:, 10]
    p_near = p[:, 9] + p[:, 10] + p[:, 11]  # +-0.2s mass (handles +0.2s lean)
    ent = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=1)
    margin_med = logits.max(axis=1) - np.median(logits, axis=1)
    part = np.sort(logits, axis=1)
    margin_top2 = part[:, -1] - part[:, -2]
    logit_std = logits.std(axis=1)
    return {
        "p_peak": p_peak,
        "p0": p0,
        "p_near": p_near,
        "entropy": ent,
        "margin_med": margin_med,
        "margin_top2": margin_top2,
        "logit_std": logit_std,
    }


def boot_gap(df, col, lang="ja", n_boot=1000):
    b = C.SpeakerBoot(df, n_boot=n_boot, seed=123)
    def fn(d):
        en = d.loc[d["lang"] == "en", col].values
        x = d.loc[d["lang"] == lang, col].values
        return (en.mean() - x.mean()) / (en.std(ddof=1) + 1e-8) if len(en) >= 5 and len(x) >= 5 else np.nan
    pt, lo, hi = b.ci(fn)
    return round(pt, 3), [round(lo, 3), round(hi, 3)]


def boot_frr(df, col, lang="ja", n_boot=1000):
    b = C.SpeakerBoot(df, n_boot=n_boot, seed=123)
    def fn(d):
        en = d.loc[d["lang"] == "en", col].values
        x = d.loc[d["lang"] == lang, col].values
        return 100.0 * float(np.mean(x < np.percentile(en, 10.0))) if len(en) >= 5 and len(x) >= 3 else np.nan
    pt, lo, hi = b.ci(fn)
    return round(pt, 1), [round(lo, 1), round(hi, 1)]


def run_model(model_name, exp_id, meta, smoke=False):
    print(f"\n================ {model_name} ({exp_id}) ================", flush=True)
    tr = load_global_transformer(exp_id)
    cdir = CACHE_ROOT / exp_id
    # Load cached V, A for r100
    rows, Vs, As, saved_logits = [], [], [], []
    for _, r in meta.iterrows():
        p = cdir / f"{r['uid']}__r100.npz"
        if not p.exists():
            continue
        d = np.load(p)
        Vs.append(d["V"].astype(np.float32))
        As.append(d["A"].astype(np.float32))
        saved_logits.append(d["logits"].astype(np.float32))
        rows.append(r.to_dict())
        if smoke and len(rows) >= 3:
            break
    df = pd.DataFrame(rows).reset_index(drop=True)
    V_all = torch.from_numpy(np.stack(Vs))
    A_all = torch.from_numpy(np.stack(As))
    L_saved = np.stack(saved_logits)

    # Batch forward on positives
    bs = 32
    pos_traces = {}
    off_atts = []
    for i in range(0, len(df), bs):
        tr_b, att_b = forward_trace(tr, V_all[i:i + bs], A_all[i:i + bs])
        off_atts.append(att_b)
        for k, (lg, nm) in tr_b.items():
            pos_traces.setdefault(k, [[], []])
            pos_traces[k][0].append(lg)
            pos_traces[k][1].append(nm)
    for k in pos_traces:
        pos_traces[k] = (np.concatenate(pos_traces[k][0], 0), np.concatenate(pos_traces[k][1], 0))
    off_atts = np.concatenate(off_atts, 0)  # (N, 8, 198)

    max_diff = float(np.max(np.abs(pos_traces["B2_mlp_final"][0] - L_saved)))
    print(f"  Parity check vs saved stock logits (n={len(df)}): max_abs_diff = {max_diff:.5f}", flush=True)
    assert max_diff < 0.05, f"Parity check failed: {max_diff}"
    if smoke:
        print(f"  SMOKE OK for {model_name}.")
        return None, None

    # Same-language different-speaker swapped A tokens -> run through exact same Transformer!
    partners = C.swap_partners(df)
    uid_to_idx = {u: i for i, u in enumerate(df["uid"])}
    sw_idx = [uid_to_idx[partners[u]] for u in df["uid"]]
    A_swap = A_all[sw_idx]
    sw_traces = {}
    for i in range(0, len(df), bs):
        tr_b, _ = forward_trace(tr, V_all[i:i + bs], A_swap[i:i + bs])
        for k, (lg, nm) in tr_b.items():
            sw_traces.setdefault(k, []).append(lg)
    for k in sw_traces:
        sw_traces[k] = np.concatenate(sw_traces[k], 0)

    # Summarize every sublayer & ablation
    summary_rows = []
    for tag, (lg_pos, norms) in pos_traces.items():
        lg_sw = sw_traces[tag]
        mp = logit_metrics(lg_pos, T=1.0)
        ms = logit_metrics(lg_sw, T=1.0)
        tmp = df.copy()
        for mkey, vals in mp.items():
            tmp[mkey] = vals
        tmp["norm"] = norms
        tmp["sw_margin"] = ms["margin_med"]
        tmp["sw_p_near"] = ms["p_near"]

        row = {"model": model_name, "stage": tag, "n": len(df)}
        for mkey in ("p_near", "p_peak", "p0", "margin_med", "margin_top2", "entropy", "logit_std", "norm"):
            g, ci = boot_gap(tmp, mkey, "ja")
            row[f"gap_{mkey}"] = g
            row[f"gap_{mkey}_ci"] = ci
        frr_pn, frr_pn_ci = boot_frr(tmp, "p_near", "ja")
        frr_mg, frr_mg_ci = boot_frr(tmp, "margin_med", "ja")
        row["ja_frr_p_near"], row["ja_frr_p_near_ci"] = frr_pn, frr_pn_ci
        row["ja_frr_margin"], row["ja_frr_margin_ci"] = frr_mg, frr_mg_ci
        for lg_code in ("en", "ja"):
            sub = tmp[tmp["lang"] == lg_code]
            y = [1] * len(sub) + [0] * len(sub)
            row[f"auc_margin_{lg_code}"] = round(float(roc_auc_score(y, list(sub["margin_med"]) + list(sub["sw_margin"]))), 3)
            row[f"auc_pnear_{lg_code}"] = round(float(roc_auc_score(y, list(sub["p_near"]) + list(sub["sw_p_near"]))), 3)
        row["en_margin_mean"] = round(float(tmp.loc[tmp["lang"] == "en", "margin_med"].mean()), 2)
        row["ja_margin_mean"] = round(float(tmp.loc[tmp["lang"] == "ja", "margin_med"].mean()), 2)
        row["en_pnear_mean"] = round(float(tmp.loc[tmp["lang"] == "en", "p_near"].mean()), 3)
        row["ja_pnear_mean"] = round(float(tmp.loc[tmp["lang"] == "ja", "p_near"].mean()), 3)
        summary_rows.append(row)
        print(
            f"  {tag:16s} | gap(p_near)={row['gap_p_near']:+.2f} gap(margin)={row['gap_margin_med']:+.2f} "
            f"gap(ent)={row['gap_entropy']:+.2f} | jaFRR(p_near)={frr_pn:4.1f}% jaFRR(margin)={frr_mg:4.1f}% "
            f"| AUC en/ja={row['auc_margin_en']:.3f}/{row['auc_margin_ja']:.3f} | mean_mg en/ja={row['en_margin_mean']:.2f}/{row['ja_margin_mean']:.2f}",
            flush=True,
        )

    # Temperature sweep on final logits (Softmax Saturation test!)
    temp_rows = []
    lg_final = pos_traces["B2_mlp_final"][0]
    for T in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        mt = logit_metrics(lg_final, T=T)
        tmp = df.copy()
        tmp["p_near"] = mt["p_near"]
        tmp["p_peak"] = mt["p_peak"]
        tmp["entropy"] = mt["entropy"]
        g_pn, ci_pn = boot_gap(tmp, "p_near", "ja")
        g_pk, ci_pk = boot_gap(tmp, "p_peak", "ja")
        g_en, ci_en = boot_gap(tmp, "entropy", "ja")
        frr_t, frr_t_ci = boot_frr(tmp, "p_near", "ja")
        temp_rows.append({
            "model": model_name, "T": T,
            "gap_p_near": g_pn, "gap_p_near_ci": ci_pn,
            "gap_p_peak": g_pk, "gap_p_peak_ci": ci_pk,
            "gap_entropy": g_en, "gap_entropy_ci": ci_en,
            "ja_frr_p_near": frr_t, "ja_frr_p_near_ci": frr_t_ci,
        })
        print(f"  [Temp T={T:4.2f}] gap(p_near)={g_pn:+.3f} {ci_pn} | gap(p_peak)={g_pk:+.3f} | jaFRR={frr_t:.1f}%", flush=True)

    return summary_rows, temp_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_clean_meta()
    print(f"Loaded {len(meta)} clean clips: {meta['lang'].value_counts().to_dict()}", flush=True)

    all_s, all_t = [], []
    for name, eid in EXPS.items():
        s, t = run_model(name, eid, meta, smoke=args.smoke)
        if not args.smoke:
            all_s.extend(s)
            all_t.extend(t)
    if args.smoke:
        print("SMOKE TEST PASSED (both Synchformer checkpoints verified).")
        return

    sdf = pd.DataFrame(all_s)
    tdf = pd.DataFrame(all_t)
    sdf.to_csv(OUT_DIR / "synch_mech_layers.csv", index=False)
    tdf.to_csv(OUT_DIR / "synch_mech_temps.csv", index=False)
    with open(OUT_DIR / "synch_mech_summary.json", "w") as f:
        json.dump({"runtime_min": round((time.time() - t0) / 60.0, 2), "layers": all_s, "temps": all_t}, f, indent=2)

    # Plot: Layer-by-layer Margin vs Probability gap (LRS3 vs AudioSet)
    stages = ["0_input", "B0_attn", "B0_mlp", "B1_attn", "B1_mlp", "B2_attn", "B2_mlp_final"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for mname, col, mk in [("synch_lrs3", "#c94c38", "o"), ("synch_audioset", "#1f4e79", "s")]:
        sub = sdf[(sdf["model"] == mname) & (sdf["stage"].isin(stages))].set_index("stage").loc[stages]
        x = np.arange(len(stages))
        axes[0].plot(x, sub["gap_margin_med"], marker=mk, linewidth=2.2, color=col, label=f"{mname} (raw logit margin)")
        axes[0].plot(x, sub["gap_p_near"], marker=mk, linewidth=1.8, linestyle="--", color=col, alpha=0.7, label=f"{mname} (softmax p_near)")
    axes[0].axhline(0, color="#333", linewidth=0.8)
    axes[0].set_xticks(range(len(stages)))
    axes[0].set_xticklabels(stages, rotation=25, fontsize=8.5)
    axes[0].set_ylabel("English minus Japanese Gap (English SD)")
    axes[0].set_title("A. Sublayer-by-Sublayer Gap: Margin vs Softmax")
    axes[0].legend(fontsize=7.5)

    for mname, col, mk in [("synch_lrs3", "#c94c38", "o"), ("synch_audioset", "#1f4e79", "s")]:
        sub = tdf[tdf["model"] == mname]
        axes[1].plot(sub["T"], sub["gap_p_near"], marker=mk, linewidth=2.2, color=col, label=f"{mname} gap(p_near)")
        axes[1].plot(sub["T"], sub["gap_p_peak"], marker=mk, linewidth=1.8, linestyle="--", color=col, alpha=0.7, label=f"{mname} gap(p_peak)")
    axes[1].set_xscale("log")
    axes[1].axhline(0, color="#333", linewidth=0.8)
    axes[1].set_xlabel("Softmax Temperature T (log scale)")
    axes[1].set_ylabel("English minus Japanese Gap (English SD)")
    axes[1].set_title("B. Softmax Saturation Proof (Final Logits)")
    axes[1].legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "synch_mech_figures.png", dpi=160)
    plt.close(fig)

    # Plain-English Report
    lines = [
        "# Diagnostic A: Synchformer Block 2 -> Block 3 Mechanistic Decomposition",
        "",
        f"- Runtime: {round((time.time() - t0) / 60.0, 2)} min (CPU, zero GPU quota).",
        "- Models: `synch_lrs3` (23-12-23T18-33-57, speech-trained) vs `synch_audioset` (24-01-04T16-39-21, non-speech-trained).",
        "- CIs: 95% speaker-clustered bootstrap (1,000 resamples).",
        "",
        "## 1. Sublayer-by-Sublayer Trajectory & Final-Block Ablations",
        "| Model | Stage | gap(p_near) | gap(margin) | gap(entropy) | ja FRR (p_near) | ja FRR (margin) | Swap AUC en/ja |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_s:
        lines.append(
            f"| {r['model']} | {r['stage']} | {r['gap_p_near']:+.2f} {r['gap_p_near_ci']} | "
            f"{r['gap_margin_med']:+.2f} {r['gap_margin_med_ci']} | {r['gap_entropy']:+.2f} | "
            f"{r['ja_frr_p_near']:.1f}% | {r['ja_frr_margin']:.1f}% | "
            f"{r['auc_margin_en']:.3f}/{r['auc_margin_ja']:.3f} |"
        )
    lines += [
        "",
        "## 2. Softmax Temperature Sweep (Final Logits)",
        "| Model | T | gap(p_near) | gap(p_peak) | ja FRR(p_near) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in all_t:
        lines.append(
            f"| {r['model']} | {r['T']} | {r['gap_p_near']:+.3f} {r['gap_p_near_ci']} | "
            f"{r['gap_p_peak']:+.3f} {r['gap_p_peak_ci']} | {r['ja_frr_p_near']:.1f}% |"
        )
    with open(OUT_DIR / "SYNCH_MECH_REPORT.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"DONE in {(time.time() - t0)/60.0:.2f} min. Saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
