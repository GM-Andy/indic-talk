"""Train the ArticSync-ACV model family, MultiVSR-LoRA fine-tuning, and component ablations strictly on Split-A."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import assert_split_a_only
from articsync.features import delta_rms_fp16
from articsync.losses import compute_losses
from articsync.model import ArticSyncACVModel

WIN_L = 56
KS_SHIFT = np.array([-12, -10, -8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8, 10, 12], dtype=np.int64)


def load_training_pools(
    feat_root: Path,
    man_path: Path,
    load_mvsr: bool = True,
    load_raw_vtp: bool = False,
    speech: str = "mms",
    feats: str = "native",
):
    """Load Split-A MultiTalk + VoxBlink2 Wave-1/Wave-2 features into fp16 RAM.

    speech: "mms" (cached with the lip features) or an English encoder from scripts/extract_speech.py,
    read from articsync_v3/feats_speech/<speech>/. Either way it is stored under the key "mms".
    """
    df = pd.read_csv(man_path, dtype=str)
    assert_split_a_only(df["speaker_id"].unique(), "train_split_a")

    pools = {
        "train": {"en": [], "ja": [], "hi": []},
        "val": {"en": [], "ja": [], "hi": []},
    }
    missing_speech = 0
    for r in df.itertuples():
        cdir = (feat_root.parent.parent / "factorsync/articsync_feats/mt") if r.cache_dir == "mt" else (feat_root / r.cache_dir)
        if feats != "native":  # Synchformer's own encoders (scripts/extract_synchformer_feats.py): keys vtp_*, mms
            cdir = feat_root.parent / "feats_sf" / feats / r.cache_dir
        fp = cdir / f"{r.uid}.npz"
        if not fp.exists():
            continue
        z = dict(np.load(fp))
        if feats != "native":
            z["mvsr_clean"], z["mvsr_aug"] = z["vtp_clean"], z["vtp_aug"]  # placeholders; these arms set use_mvsr=False
        if speech != "mms":
            sp_p = feat_root.parent / "feats_speech" / speech / r.cache_dir / f"{r.uid}.npz"
            if not sp_p.exists():
                missing_speech += 1
                continue
            z["mms"] = np.load(sp_p)["sp"]
        T = min(len(z["mvsr_clean"]), len(z["vtp_clean"]), len(z["mms"]))
        if T < WIN_L + 4:
            continue
        sp = "val" if r.split == "val" else "train"
        if r.lang not in pools[sp]:
            continue
        item = {
            "uid": r.uid,
            "T": T,
            "mms": delta_rms_fp16(z["mms"][:T]),
            "vtp_clean": delta_rms_fp16(z["vtp_clean"][:T]),
            "vtp_aug": delta_rms_fp16(z["vtp_aug"][:T]),
        }
        if load_mvsr:
            item["mvsr_clean"] = delta_rms_fp16(z["mvsr_clean"][:T])
            item["mvsr_aug"] = delta_rms_fp16(z["mvsr_aug"][:T])
        if load_raw_vtp:
            item["raw_vtp_clean"] = z["vtp_clean"][:T].astype(np.float16)
            item["raw_vtp_aug"] = z["vtp_aug"][:T].astype(np.float16)
        pools[sp][r.lang].append(item)
    if speech != "mms":
        print(f"[speech={speech}] clips without speech features: {missing_speech}", flush=True)
    return pools


def sample_batch(
    lang_pool: dict[str, list[dict]],
    langs: tuple[str, ...],
    rng: np.random.Generator,
    bs: int,
    dev: str,
    aug_pix: bool = True,
    need_mvsr: bool = True,
    need_raw_vtp: bool = False,
):
    """Sample balanced cross-lingual batch with same-language swaps and valid nonzero temporal shifts."""
    base_n = bs // len(langs)
    per = [base_n] * len(langs)
    for i in range(bs - sum(per)):
        per[i] += 1

    mv_l, vt_l, rvt_l, mm_l, mm_sh_l, ks_l = [], [], [], [], [], []
    for lg, n in zip(langs, per):
        items = lang_pool[lg]
        idxs = rng.integers(0, len(items), size=n)
        for idx in idxs:
            c = items[idx]
            T = c["T"]
            max_k = T - WIN_L
            cands = KS_SHIFT[np.abs(KS_SHIFT) <= max_k]
            k = int(rng.choice(cands))
            lo = max(0, k)
            hi = T - WIN_L + min(0, k)
            s = int(rng.integers(lo, hi + 1))
            use_aug = aug_pix and (rng.random() < 0.5)

            vt_src = c["vtp_aug"] if use_aug else c["vtp_clean"]
            vt_l.append(vt_src[s : s + WIN_L])
            mm_l.append(c["mms"][s : s + WIN_L])
            mm_sh_l.append(c["mms"][s - k : s - k + WIN_L])
            ks_l.append(k)
            if need_mvsr:
                mv_src = c["mvsr_aug"] if use_aug else c["mvsr_clean"]
                mv_l.append(mv_src[s : s + WIN_L])
            if need_raw_vtp:
                rvt_src = c["raw_vtp_aug"] if use_aug else c["raw_vtp_clean"]
                rvt_l.append(rvt_src[s : s + WIN_L])

    perm, off = [], 0
    for n in per:
        perm.extend(list(np.roll(np.arange(off, off + n), 1)))
        off += n

    mv_t = torch.from_numpy(np.stack(mv_l)).to(dev).float() if need_mvsr else None
    vt_t = torch.from_numpy(np.stack(vt_l)).to(dev).float()
    rvt_t = torch.from_numpy(np.stack(rvt_l)).to(dev).float() if need_raw_vtp else None
    mm_t = torch.from_numpy(np.stack(mm_l)).to(dev).float()
    mm_sh_t = torch.from_numpy(np.stack(mm_sh_l)).to(dev).float()
    ks_t = torch.tensor(ks_l, device=dev, dtype=torch.long)
    perm_t = torch.tensor(perm, device=dev, dtype=torch.long)
    return mv_t, vt_t, rvt_t, mm_t, mm_sh_t, ks_t, perm_t


ARMS = {
    "BiEncoder-1D": dict(
        arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    # Which lip encoder carries the result: same dot-product model with only the multilingual (MultiVSR)
    # or only the English-trained (VTP) lip encoder.
    "BiEncoder-1D-NoVTP": dict(
        arch="biencoder", langs=("en", "ja", "hi"), use_vtp=False, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "BiEncoder-1D-VTPOnly": dict(
        arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_mvsr=False, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    # Encoder-controlled comparison (PREREG_ENCODER_DESIGN.md): the same model with the multilingual MMS speech
    # encoder replaced by English-only encoders of the same architecture, with both lip encoders or with the
    # English-trained VTP front end only.
    "BiEncoder-1D-SpEN": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, speech="w2v2en"),
    "BiEncoder-1D-AllEN": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_mvsr=False,
        use_deconv=False, use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, speech="w2v2en"),
    "BiEncoder-1D-AllEN-HuBERT": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_mvsr=False,
        use_deconv=False, use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, speech="hubert_en"),
    # Second wave: Synchformer's own frozen encoders (MotionFormer video, AST audio, 768-d) from its LRS3 or
    # AudioSet checkpoint, features in articsync_v3/feats_sf/<feats>/.
    "BiEncoder-1D-SFEnc-LRS3": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_mvsr=False,
        use_deconv=False, use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, feats="sf_lrs3", dim_vtp=768, dim_a=768),
    "BiEncoder-1D-SFEnc-AS": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_mvsr=False,
        use_deconv=False, use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, feats="sf_as", dim_vtp=768, dim_a=768),
    # Which parts of ArticSync's training matter: one loss term off, or a weaker per-clip normalisation
    # (run with ARTICSYNC_NORM set to the arm's "norm" value, for training and evaluation).
    "BiEncoder-1D-NoFrameLoss": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, w_frame=0.0),
    "BiEncoder-1D-NoPostLoss": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, w_post=0.0),
    "BiEncoder-1D-NoScoreLoss": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, w_score=0.0),
    "BiEncoder-1D-NoDegLoss": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, w_deg=0.0),
    "BiEncoder-1D-NoNorm": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, norm="none"),
    "BiEncoder-1D-L2Norm": dict(arch="biencoder", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=False, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3, norm="l2"),
    "ArticSync-ACV": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-Wide": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=2, delta_out=4,
    ),
    "ArticSync-ACV-NoDeconv": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-NoPeakPool": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=True,
        use_peak_pool=False, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-NoNullHead": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=True,
        use_peak_pool=True, use_null_head=False, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-NoAug": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=False, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-EN": dict(
        arch="acv", langs=("en",), use_vtp=True, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-ENJA": dict(
        arch="acv", langs=("en", "ja"), use_vtp=True, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-Lite": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=False, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=False, lora_r=0,
        use_aug=True, delta_in=1, delta_out=3,
    ),
    "ArticSync-ACV-FT-NoAug": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=False, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=True, lora_r=16,
        use_aug=False, delta_in=2, delta_out=4,
    ),
    "ArticSync-ACV-FT": dict(
        arch="acv", langs=("en", "ja", "hi"), use_vtp=False, use_deconv=True,
        use_peak_pool=True, use_null_head=True, finetune_mvsr=True, lora_r=16,
        use_aug=True, delta_in=2, delta_out=4,
    ),
}


# PhaseSync (research/PREREG_PHASESYNC.md): K channel time series per stream, beta-PHAT cross-correlation,
# optional studentised per-clip readout, language adversary. Each ablation switches one part off.
_PH_BASE = dict(arch="phase", langs=("en", "ja", "hi"), use_vtp=True, use_deconv=False, use_peak_pool=False,
                use_null_head=False, finetune_mvsr=False, lora_r=0, use_aug=True, delta_in=1, delta_out=3)
_PH_FULL = dict(k=32, beta=1.0, studentise=False, adv=0.3)
_PH_VARIANTS = {
    "": {}, "-Stud": dict(studentise=True), "-NoPHAT": dict(beta=0.0), "-NoAdv": dict(adv=0.0),
    "-LearnBeta": dict(beta=None), "-Plain": dict(beta=0.0, studentise=False, adv=0.0),
}
for _enc, _ekw in {"": {}, "-AllEN": dict(use_mvsr=False, speech="w2v2en"),
                   "-AllEN-HuBERT": dict(use_mvsr=False, speech="hubert_en")}.items():
    for _v, _pkw in _PH_VARIANTS.items():
        if _enc == "-AllEN-HuBERT" and _v not in ("", "-Plain"):
            continue
        ARMS[f"PhaseSync{_enc}{_v}"] = dict(_PH_BASE, **_ekw, phase=dict(_PH_FULL, **_pkw))
# Synchformer's own frozen encoders (pretraining matched to Synchformer exactly; primary: LRS3 checkpoint).
for _tag, _feats in {"-SFEnc-LRS3": "sf_lrs3", "-SFEnc-AS": "sf_as"}.items():
    for _v, _pkw in {"": {}, "-Stud": dict(studentise=True), "-Plain": dict(beta=0.0, studentise=False, adv=0.0)}.items():
        if _tag == "-SFEnc-AS" and _v == "-Stud":
            continue
        ARMS[f"PhaseSync{_tag}{_v}"] = dict(_PH_BASE, use_mvsr=False, feats=_feats, dim_vtp=768, dim_a=768,
                                           phase=dict(_PH_FULL, **_pkw))
# Dev diagnosis 3 Dec (PREREG_PHASESYNC, dev outcome): full PHAT fails at low lip-audio coherence. Hannan-Thomson
# (maximum-likelihood GCC) weighting, no adversary (the adversary did not help on dev), on the three main encoder sets.
for _enc, _ekw in {"": {}, "-AllEN": dict(use_mvsr=False, speech="w2v2en"),
                   "-SFEnc-LRS3": dict(use_mvsr=False, feats="sf_lrs3", dim_vtp=768, dim_a=768)}.items():
    ARMS[f"PhaseSync{_enc}-HT"] = dict(_PH_BASE, **_ekw, phase=dict(_PH_FULL, weighting="ht", adv=0.0))
# English-only training on English-only encoders: no non-English data anywhere in the pipeline.
for _v, _pkw in {"": dict(adv=0.0, n_lang=1), "-Plain": dict(beta=0.0, adv=0.0, n_lang=1)}.items():
    ARMS[f"PhaseSync-AllEN-TrainEN{_v}"] = dict(_PH_BASE, langs=("en",), use_mvsr=False, speech="w2v2en",
                                               phase=dict(_PH_FULL, **_pkw))
ARMS["BiEncoder-1D-AllEN-TrainEN"] = dict(ARMS["BiEncoder-1D-AllEN"], langs=("en",))


def build_model_from_cfg(cfg: dict, sw_root: str) -> ArticSyncACVModel:
    return ArticSyncACVModel(
        arch=cfg["arch"],
        use_vtp=cfg["use_vtp"],
        use_mvsr=cfg.get("use_mvsr", True),
        dim_vtp=cfg.get("dim_vtp", 512),
        dim_a=cfg.get("dim_a", 1024),
        use_deconv=cfg["use_deconv"],
        use_peak_pool=cfg["use_peak_pool"],
        use_null_head=cfg["use_null_head"],
        finetune_mvsr=cfg["finetune_mvsr"],
        lora_r=cfg.get("lora_r", 16),
        sw_root=sw_root,
        delta_in=cfg["delta_in"],
        delta_out=cfg["delta_out"],
        phase=cfg.get("phase"),
    )


def lang_labels(n_langs: int, bs: int, dev: str) -> torch.Tensor:
    """Language index of each row of a sample_batch batch (rows come in language blocks)."""
    per = [bs // n_langs] * n_langs
    for i in range(bs - sum(per)):
        per[i] += 1
    return torch.cat([torch.full((n, ), j, dtype=torch.long) for j, n in enumerate(per)]).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--out", default="")
    ap.add_argument("--arms", default="frozen")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--lr_lora", type=float, default=1.5e-4)
    args = ap.parse_args()

    wdir = Path(args.work)
    sw_root = str(wdir / "software")
    out_dir = Path(args.out) if args.out else (wdir / "articsync_v3/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if args.arms == "all":
        sel_arms = list(ARMS.keys())
    elif args.arms == "frozen":
        sel_arms = [k for k, v in ARMS.items() if not v["finetune_mvsr"]]
    elif args.arms == "ft":
        sel_arms = [k for k, v in ARMS.items() if v["finetune_mvsr"]]
    else:
        sel_arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    need_mvsr = any(not ARMS[a]["finetune_mvsr"] for a in sel_arms)
    need_raw_vtp = any(ARMS[a]["finetune_mvsr"] for a in sel_arms)
    seeds = [int(s) for s in args.seeds.split(",")]
    speeches = {ARMS[a].get("speech", "mms") for a in sel_arms}
    featss = {ARMS[a].get("feats", "native") for a in sel_arms}
    if len(speeches) > 1 or len(featss) > 1:
        raise SystemExit(f"train arms with one feature source per call, got {sorted(speeches)} {sorted(featss)}")

    t0 = time.time()
    pools = load_training_pools(
        wdir / "articsync_v3/feats",
        wdir / "articsync_v3/manifests/train_split_a.csv",
        load_mvsr=need_mvsr,
        load_raw_vtp=need_raw_vtp,
        speech=speeches.pop(),
        feats=featss.pop(),
    )
    tr_cnt = {k: len(v) for k, v in pools["train"].items()}
    va_cnt = {k: len(v) for k, v in pools["val"].items()}
    print(f"Loaded pools in {time.time()-t0:.1f}s (mvsr={need_mvsr}, raw_vtp={need_raw_vtp}): train={tr_cnt}, val={va_cnt}", flush=True)

    for arm_name in sel_arms:
        cfg = ARMS[arm_name]
        is_ft = cfg["finetune_mvsr"]
        use_aug = cfg["use_aug"]
        loss_w = {k: cfg[k] for k in ("w_frame", "w_post", "w_score", "w_deg") if k in cfg}
        if cfg.get("norm", "delta_rms") != os.environ.get("ARTICSYNC_NORM", "delta_rms"):
            raise SystemExit(f"{arm_name} needs ARTICSYNC_NORM={cfg.get('norm')}")
        t_arm = time.time()
        for seed in seeds:
            ckpt_p = out_dir / f"{arm_name}_s{seed}.pt"
            if ckpt_p.exists():
                print(f"[SKIP] {ckpt_p.name} exists", flush=True)
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            rng_tr = np.random.default_rng(1000 + seed)
            rng_va = np.random.default_rng(9999)

            model = build_model_from_cfg(cfg, sw_root).to(dev)
            if is_ft:
                lora_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("mvsr_ft.")]
                head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("mvsr_ft.")]
                opt = torch.optim.AdamW(
                    [
                        {"params": lora_params, "lr": args.lr_lora, "weight_decay": 1e-4},
                        {"params": head_params, "lr": args.lr, "weight_decay": 1e-3},
                    ]
                )
            else:
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)

            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
            scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and is_ft))
            val_batches = [
                sample_batch(
                    pools["val"], cfg["langs"], rng_va, min(24, args.bs), dev,
                    aug_pix=use_aug, need_mvsr=(not is_ft), need_raw_vtp=is_ft,
                )
                for _ in range(12)
            ]

            best_val, best_sd = 1e9, None
            for step in range(1, args.steps + 1):
                model.train()
                mv, vt, rvt, mm, mm_sh, ks, perm = sample_batch(
                    pools["train"], cfg["langs"], rng_tr, args.bs, dev,
                    aug_pix=use_aug, need_mvsr=(not is_ft), need_raw_vtp=is_ft,
                )
                adv_kw = {}
                if (cfg.get("phase") or {}).get("adv", 0) > 0:
                    p_prog = step / args.steps
                    adv_kw = dict(lang_t=lang_labels(len(cfg["langs"]), args.bs, dev),
                                  adv_lam=float(2.0 / (1.0 + np.exp(-10.0 * p_prog)) - 1.0))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda" and is_ft)):
                    loss, _ = compute_losses(
                        model,
                        mv if not is_ft else None,
                        vt if cfg["use_vtp"] else None,
                        rvt if is_ft else None,
                        mm, mm_sh, ks, perm, rng_tr,
                        use_aug=use_aug, is_val=False, **loss_w, **adv_kw,
                    )
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                sched.step()

                if step % 200 == 0 or step == args.steps:
                    model.eval()
                    with torch.no_grad():
                        vls = []
                        for vmv, vvt, vrvt, vmm, vsh, vks, vperm in val_batches:
                            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev == "cuda" and is_ft)):
                                vl, _ = compute_losses(
                                    model,
                                    vmv if not is_ft else None,
                                    vvt if cfg["use_vtp"] else None,
                                    vrvt if is_ft else None,
                                    vmm, vsh, vks, vperm, rng_va,
                                    use_aug=use_aug, is_val=True, **loss_w,
                                )
                            vls.append(vl.item())
                        vl_m = float(np.mean(vls))
                    if vl_m < best_val:
                        best_val = vl_m
                        best_sd = model.trainable_state_dict()

            torch.save({"state": best_sd, "cfg": cfg, "best_val": best_val, "arm": arm_name, "seed": seed}, ckpt_p)
            print(f"  [{arm_name:24s} s{seed}] best_val={best_val:.4f}", flush=True)
            del model, opt, sched
            if dev == "cuda":
                torch.cuda.empty_cache()
        print(f"=> Finished {arm_name} in {time.time()-t_arm:.1f}s", flush=True)


if __name__ == "__main__":
    main()
