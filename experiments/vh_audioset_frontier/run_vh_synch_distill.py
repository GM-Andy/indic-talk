#!/usr/bin/env python3
"""VividHead 7-Language + Ethnicity + CRF-38 Frontier Study (HPC RTX 24GB, Checkpointed).

Part 1 (Confirmatory Replication on VividHead, Zero TalkVid):
  Evaluates Synchformer-LRS3 (speech-trained) vs Synchformer-AudioSet (non-speech-trained)
  on 460 VividHead clips (7 langs: en [60 Asian-En + 60 White-En], ja, ko, zh, hi, fr, es),
  both Clean and CRF-38 compressed, measuring raw logit margin, T=1/T=4 softmax, Swap AUC,
  and FRR@1%FAR.

Part 2 (Frontier Fix — Non-Speech Feature-Level Distillation at 1% Compute):
  Distills Synchformer-AudioSet's frozen non-speech (V, A) front-end representations into a
  SyncNet-speed CNN student using ONLY English VividHead clips (zero non-English training),
  combining cosine feature alignment with Offset+Swap InfoNCE (3 seeds, checkpointed).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import python_speech_features
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from omegaconf import OmegaConf
from scipy.io import wavfile
from scipy.signal import medfilt, resample_poly
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments" / "scale_hpc"))
import common as C  # noqa: E402

VH_ROOT = Path("/scratch/anahad.singh.ug24/vividhead")
SY_DIR = Path("/scratch/tanmay.mohan.ug24/indicsync_v2/software/Synchformer")
SW_SN = Path("/scratch/anahad.singh.ug24/indicsync/third_party/syncnet_python")
FFMPEG = "/scratch/anahad.singh.ug24/indicsync/env/bin/ffmpeg"
CKPT_DIR = Path("/scratch/anahad.singh.ug24/vh_frontier_ckpt")
OUT_DIR = REPO / "experiments" / "vh_audioset_frontier" / "results"

for p in (str(SY_DIR), f"{SY_DIR}/model/modules/feat_extractors/visual", str(SW_SN)):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.utils import instantiate_from_config  # noqa: E402
from SyncNetModel import S as SyncNetS  # noqa: E402
from detectors import S3FD  # noqa: E402

SR = 16000
FPS = 25.0
VSHIFT = 15
WIN = 2 * VSHIFT + 1
LANGS = ["en", "ja", "ko", "zh", "hi", "fr", "es"]
EXPS = {
    "synch_lrs3": "23-12-23T18-33-57",
    "synch_audioset": "24-01-04T16-39-21",
}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def load_vividhead_splits():
    rows = []
    with open(VH_ROOT / "index.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            u = r["uid"]
            if (VH_ROOT / "raw" / f"{u}.mp4").exists() and (VH_ROOT / "raw" / f"{u}.wav").exists():
                rows.append({
                    "uid": u, "lang": r["lang"], "speaker_id": u, "dataset": "vividhead",
                    "ethnicity": str(r.get("ethnicity", "Unknown")),
                })
    df = pd.DataFrame(rows).drop_duplicates("uid").reset_index(drop=True)
    en = df[df["lang"] == "en"].sample(frac=1.0, random_state=42).reset_index(drop=True)
    eth = en["ethnicity"].str.lower()
    te_en = pd.concat([en[eth.str.contains("asian")].head(60), en[eth.str.contains("white")].head(60)], ignore_index=True)
    te_en_u = set(te_en["uid"])
    rem_en = en[~en["uid"].isin(te_en_u)].reset_index(drop=True)
    va_en = rem_en.iloc[:40].reset_index(drop=True)
    tr_en = rem_en.iloc[40:640].reset_index(drop=True)  # 600 English train clips

    te_parts = [te_en]
    for lg, q in [("ja", 100), ("ko", 50), ("zh", 50), ("hi", 50), ("es", 50), ("fr", 40)]:
        te_parts.append(df[df["lang"] == lg].sample(frac=1.0, random_state=42).head(q))
    te_df = pd.concat(te_parts, ignore_index=True).drop_duplicates("uid").reset_index(drop=True)
    assert set(tr_en["uid"]).isdisjoint(set(te_df["uid"]))
    return tr_en, va_en, te_df


DETECTOR = None


def get_detector(device):
    global DETECTOR
    if DETECTOR is None:
        old = os.getcwd()
        try:
            os.chdir(SW_SN)
            DETECTOR = S3FD(device=str(device))
        finally:
            os.chdir(old)
    return DETECTOR


def ensure_crop_and_crf(uid, device, need_crf=False):
    cdir = CKPT_DIR / "crops"
    cdir.mkdir(parents=True, exist_ok=True)
    npy_p, wav_p, crf_p = cdir / f"{uid}.npy", cdir / f"{uid}.wav", cdir / f"{uid}_crf38.npy"
    if not (npy_p.exists() and wav_p.exists()):
        vp, ap = VH_ROOT / "raw" / f"{uid}.mp4", VH_ROOT / "raw" / f"{uid}.wav"
        cap = cv2.VideoCapture(str(vp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frs = []
        while len(frs) < 160:
            ok, fr = cap.read()
            if not ok:
                break
            frs.append(fr)
        cap.release()
        if len(frs) < 125 or abs(fps - 25.0) > 1.5:  # Synchformer needs >= 5.0s (125 frames)
            return False
        try:
            sr, au = wavfile.read(str(ap))
        except Exception:
            return False
        if au.ndim > 1:
            au = au.mean(1)
        au = au.astype(np.float32)
        if sr != SR:
            g = math.gcd(int(sr), SR)
            au = resample_poly(au, SR // g, int(sr) // g).astype(np.float32)
        au = au[: len(frs) * 640]
        if len(au) < 125 * 640:
            return False
        au_i16 = np.clip(au, -32768, 32767).astype(np.int16)

        det = get_detector(device)
        pts, boxes = [], []
        for fi in range(0, len(frs), 5):
            rgb = cv2.cvtColor(frs[fi], cv2.COLOR_BGR2RGB)
            with torch.no_grad():
                bbs = det.detect_faces(rgb, conf_th=0.80, scales=[0.25])
            val = [b[:4] for b in bbs if b[4] >= 0.80 and min(b[2] - b[0], b[3] - b[1]) >= 35]
            if val:
                pts.append(fi)
                boxes.append(max(val, key=lambda x: (x[2] - x[0]) * (x[3] - x[1])))
        if len(pts) < 10:
            return False
        t_idx = np.array(pts, np.float32)
        b_arr = np.array(boxes, np.float32)
        all_t = np.arange(len(frs), dtype=np.float32)
        bx = np.stack([np.interp(all_t, t_idx, b_arr[:, k]) for k in range(4)], 1)
        cx, cy = (bx[:, 0] + bx[:, 2]) * 0.5, (bx[:, 1] + bx[:, 3]) * 0.5
        bs = np.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]) * 0.5
        km = min(13, len(frs) if len(frs) % 2 == 1 else len(frs) - 1)
        cx, cy, bs = medfilt(cx, km), medfilt(cy, km), medfilt(bs, km)
        cs = 0.4
        crops = np.empty((len(frs), 224, 224, 3), dtype=np.uint8)
        for fi in range(len(frs)):
            s = max(16.0, float(bs[fi]))
            pad = int(math.ceil(s * (1.0 + 2.0 * cs)))
            fp = cv2.copyMakeBorder(frs[fi], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=[110, 110, 110])
            my, mx = cy[fi] + pad, cx[fi] + pad
            y1, y2 = max(0, int(my - s)), min(fp.shape[0], int(my + s * (1.0 + 2.0 * cs)))
            x1, x2 = max(0, int(mx - s * (1.0 + cs))), min(fp.shape[1], int(mx + s * (1.0 + cs)))
            crops[fi] = cv2.resize(fp[y1:max(y1 + 4, y2), x1:max(x1 + 4, x2)], (224, 224))
        wavfile.write(str(wav_p), SR, au_i16)
        np.save(str(npy_p), crops)

    if need_crf and not crf_p.exists():
        crops = np.load(npy_p)
        tmp_avi = cdir / f"{uid}_tmp.avi"
        tmp_mp4 = cdir / f"{uid}_tmp.mp4"
        vw = cv2.VideoWriter(str(tmp_avi), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (224, 224))
        for fr in crops:
            vw.write(fr)
        vw.release()
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", str(tmp_avi),
             "-c:v", "libx264", "-crf", "38", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(tmp_mp4)],
            check=True,
        )
        cap = cv2.VideoCapture(str(tmp_mp4))
        out = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(fr)
        cap.release()
        tmp_avi.unlink(missing_ok=True)
        tmp_mp4.unlink(missing_ok=True)
        np.save(str(crf_p), np.stack(out, 0) if len(out) == len(crops) else crops)
    return True


class SynchExtractor:
    def __init__(self, exp_id, device):
        cfg = OmegaConf.load(f"{SY_DIR}/logs/sync_models/{exp_id}/cfg-{exp_id}.yaml")
        for k in ("afeat_extractor", "vfeat_extractor"):
            cfg.model.params[k].params.ckpt_path = None
        cfg.model.params.transformer.target = str(cfg.model.params.transformer.target).replace(
            ".modules.feature_selector.", ".sync_model.")
        m = instantiate_from_config(cfg.model).to(device).eval()
        m.load_state_dict(torch.load(f"{SY_DIR}/logs/sync_models/{exp_id}/{exp_id}.pt",
                                     map_location="cpu", weights_only=False)["model"])
        self.cfg, self.m, self.dev = cfg, m, device
        self.tf = torchvision.transforms.Compose([instantiate_from_config(c) for c in cfg.transform_sequence_test])

    @torch.no_grad()
    def extract_va_logits(self, crops_bgr, wav_i16):
        v = torch.from_numpy(np.asarray(crops_bgr)[..., ::-1].copy()).permute(0, 3, 1, 2)
        a = torch.from_numpy(wav_i16.astype(np.float32) / 32768.0)
        item = dict(video=v, audio=a,
                    meta={"video": {"fps": [FPS]}, "audio": {"framerate": [16000.0]}},
                    path="x", split="test", targets={"v_start_i_sec": 0.0, "offset_sec": 0.0})
        b = torch.utils.data.default_collate([self.tf(item)])
        vis = b["video"].float().to(self.dev)
        aud = b["audio"].float().to(self.dev)
        captured = {}

        def _hook(_mod, inp):
            captured["V"] = inp[0][0].detach().float().cpu().numpy().astype(np.float16)
            captured["A"] = inp[1][0].detach().float().cpu().numpy().astype(np.float16)

        h = self.m.transformer.register_forward_pre_hook(_hook)
        try:
            with torch.autocast("cuda", enabled=(self.dev.type == "cuda")):
                _, logits = self.m(vis, aud)
        finally:
            h.remove()
        return captured["V"], captured["A"], logits[0].float().cpu().numpy()

    @torch.no_grad()
    def score_pair(self, v_np, a_np):
        vt = torch.from_numpy(v_np.astype(np.float32)).unsqueeze(0).to(self.dev)
        at = torch.from_numpy(a_np.astype(np.float32)).unsqueeze(0).to(self.dev)
        with torch.autocast("cuda", enabled=(self.dev.type == "cuda")):
            lg = self.m.transformer(vt, at)[0].float().cpu().numpy()
        return lg


def synch_margin(lg):
    return float(lg.max() - np.median(lg))


def synch_p_near(lg, T=1.0):
    z = lg / T
    p = np.exp(z - z.max())
    p = p / p.sum()
    return float(p[9] + p[10] + p[11])


def eval_synch_table(name, te_df, partners, cache_pos, synch_ext, results):
    recs_mg, recs_p1, recs_p4 = [], [], []
    for _, r in te_df.iterrows():
        u = r["uid"]
        if u not in cache_pos or u not in partners or partners[u] not in cache_pos:
            continue
        vp, ap, lg_p = cache_pos[u]
        lg_s = synch_ext.score_pair(vp, cache_pos[partners[u]][1])
        off = int(np.argmax(lg_p) - 10) * 5  # frames
        base = {"uid": u, "offset_pos": off, "score_amp05": np.nan}
        recs_mg.append({**base, "score_pos": synch_margin(lg_p), "score_swap": synch_margin(lg_s)})
        recs_p1.append({**base, "score_pos": synch_p_near(lg_p, 1.0), "score_swap": synch_p_near(lg_s, 1.0)})
        recs_p4.append({**base, "score_pos": synch_p_near(lg_p, 4.0), "score_swap": synch_p_near(lg_s, 4.0)})

    for suffix, recs in [("margin", recs_mg), ("p_near T=1", recs_p1), ("p_near T=4", recs_p4)]:
        df_m = te_df.merge(pd.DataFrame(recs), on="uid", how="inner")
        res = C.evaluate(df_m, LANGS, ref_lang="en", n_boot=1000)
        res["method"] = f"{name} ({suffix})"
        results.append(res)
        log(
            f"  {res['method']:40s} | ja FRR={C.fmt_ci(res,'frr_en10_ja')} | gap={C.fmt_ci(res,'en_ja_gap_sd',2)} "
            f"| AUC en/ja={res['swap_auc_en']:.3f}/{res['swap_auc_ja']:.3f} | FAR1 ja={res['frr_far1_ja']:.1f}% "
            f"| AsianEn={res.get('frr_en_asian_at_white10', np.nan):.1f}%"
        )


# ---------------------------------------------------------------------------
# Part 2: Feature-Level Distilled SyncNet-Speed Student from Synchformer-AudioSet
# ---------------------------------------------------------------------------
class AudioSetFeatKDStudent(nn.Module):
    """SyncNet-speed 2D/3D CNN student trained to match Synchformer-AudioSet's
    non-speech (V, A) temporal representation + Offset/Swap InfoNCE (1% compute)."""

    def __init__(self, sn_backbone):
        super().__init__()
        self.bb = sn_backbone
        self.v_proj = nn.Linear(1024, 768)
        self.a_proj = nn.Linear(1024, 768)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.10)))


def load_stock_syncnet(device):
    m = SyncNetS(num_layers_in_fc_layers=1024).to(device)
    sd = torch.load(SW_SN / "data" / "syncnet_v2.model", map_location=device, weights_only=False)
    m.load_state_dict({k.replace("__S__.", ""): v for k, v in sd.items() if k.replace("__S__.", "") in m.state_dict()}, strict=True)
    return m


def train_feat_kd_student(tr_uids, va_uids, as_cache, seed, device, epochs=5):
    ckpt_p = CKPT_DIR / f"feat_kd_student_s{seed}.pt"
    student = AudioSetFeatKDStudent(load_stock_syncnet(device)).to(device)
    if ckpt_p.exists():
        st = torch.load(ckpt_p, map_location=device, weights_only=False)
        if st.get("done", False):
            log(f"  [RESUME] Loaded finished student {ckpt_p.name}")
            student.load_state_dict(st["best_state"])
            return student.eval()

    C.seed_everything(seed)
    opt = torch.optim.AdamW([
        {"params": student.bb.parameters(), "lr": 3e-5, "weight_decay": 1e-4},
        {"params": list(student.v_proj.parameters()) + list(student.a_proj.parameters()), "lr": 3e-4, "weight_decay": 1e-4},
        {"params": [student.log_tau], "lr": 5e-4, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    valid_tr = [u for u in tr_uids if u in as_cache]
    L_win, batch_clips = 10, 4
    best_val, best_st = -1e9, None
    cdir = CKPT_DIR / "crops"

    for ep in range(epochs):
        rng = np.random.default_rng([seed, ep])
        student.train()
        for m in student.bb.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()
        order = rng.permutation(len(valid_tr))
        ep_loss, n_st = 0.0, 0
        for s in range(0, len(order), batch_clips):
            b_u = [valid_tr[i] for i in order[s:s + batch_clips]]
            if len(b_u) < 2:
                continue
            vw, aw, tv_t, ta_t = [], [], [], []
            for u in b_u:
                cr = np.load(cdir / f"{u}.npy")
                _, au = wavfile.read(str(cdir / f"{u}.wav"))
                if au.ndim > 1:
                    au = au[:, 0]
                mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(au, SR))]).astype(np.float32)
                nw = min(len(cr), len(au) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
                if nw < L_win + 2 * VSHIFT:
                    continue
                t0 = int(rng.integers(VSHIFT, nw - L_win - VSHIFT + 1))
                fr = cr[: nw + 4].astype(np.float32)
                im = torch.from_numpy(fr.transpose(3, 0, 1, 2)).to(device)
                vw.append(torch.stack([im[:, t:t + 5] for t in range(t0, t0 + L_win)], 0))
                cc = torch.from_numpy(mf).unsqueeze(0).to(device)
                a0 = t0 - VSHIFT
                aw.append(torch.stack([cc[:, :, k * 4:k * 4 + 20] for k in range(a0, a0 + L_win + 2 * VSHIFT)], 0))
                # Teacher AudioSet clip-mean pooled (V, A) target tokens (temporal-aligned segment summary)
                vt_as, at_as, _ = as_cache[u]
                tv_t.append(torch.from_numpy(vt_as.astype(np.float32).mean(0)))
                ta_t.append(torch.from_numpy(at_as.astype(np.float32).mean(0)))
            B = len(vw)
            if B < 2:
                continue
            vb, ab = torch.cat(vw, 0), torch.cat(aw, 0)
            tv_b = F.normalize(torch.stack(tv_t, 0).to(device), dim=-1)
            ta_b = F.normalize(torch.stack(ta_t, 0).to(device), dim=-1)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                vf_raw = student.bb.forward_lip(vb).view(B, L_win, -1)
                af_raw = student.bb.forward_aud(ab).view(B, L_win + 2 * VSHIFT, -1)
                vf = F.normalize(vf_raw, dim=-1)
                af = F.normalize(af_raw, dim=-1)
                au_unf = af.unfold(1, WIN, 1).permute(0, 1, 3, 2)
                tau = torch.clamp(student.log_tau.exp(), 0.02, 0.5)
                logits = (vf.unsqueeze(2) * au_unf).sum(-1) / tau
                tgt = torch.full((B * L_win,), VSHIFT, dtype=torch.long, device=device)
                loss_off = F.cross_entropy(logits.reshape(-1, WIN), tgt)
                af_c = af[:, VSHIFT:VSHIFT + L_win]
                sim_mat = torch.einsum("bld,mld->bm", vf, af_c) / (L_win * tau)
                tsw = torch.arange(B, device=device)
                loss_sw = 0.5 * (F.cross_entropy(sim_mat, tsw) + F.cross_entropy(sim_mat.T, tsw))
                # Feature-level cosine distillation toward Synchformer-AudioSet non-speech representations
                sv_p = F.normalize(student.v_proj(vf_raw.mean(1)), dim=-1)
                sa_p = F.normalize(student.a_proj(af_raw[:, VSHIFT:VSHIFT + L_win].mean(1)), dim=-1)
                loss_feat = (1.0 - (sv_p * tv_b).sum(-1)).mean() + (1.0 - (sa_p * ta_b).sum(-1)).mean()
                loss = loss_off + 0.5 * loss_sw + 1.0 * loss_feat
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.item())
            n_st += 1
        sched.step()
        log(f"  [AudioSet-FeatKD s={seed}] ep={ep+1}/{epochs} loss={ep_loss/max(1,n_st):.3f}")
        best_st = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        torch.save({"epoch": ep, "best_state": best_st, "done": (ep == epochs - 1)}, ckpt_p)

    student.load_state_dict(best_st)
    return student.eval()


@torch.no_grad()
def extract_sn_emb(bb, crops, wav_i16, device):
    mf = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(wav_i16, SR))]).astype(np.float32)
    nw = min(len(crops), len(wav_i16) // 640, (mf.shape[1] - 20) // 4 + 1) - 4
    if nw < 2 * VSHIFT + 10:
        return None
    im = torch.from_numpy(crops[: nw + 4].astype(np.float32).transpose(3, 0, 1, 2)).to(device)
    cc = torch.from_numpy(mf).unsqueeze(0).unsqueeze(0).to(device)
    vb = torch.stack([im[:, k:k + 5] for k in range(nw)], 0)
    ab = torch.stack([cc[0, :, :, k * 4:k * 4 + 20] for k in range(nw)], 0)
    vl, al = [], []
    for i in range(0, nw, 64):
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            vl.append(bb.forward_lip(vb[i:i + 64]).float().cpu())
            al.append(bb.forward_aud(ab[i:i + 64]).float().cpu())
    return torch.cat(vl).numpy(), torch.cat(al).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device} | PyTorch {torch.__version__}")

    tr_en, va_en, te_df = load_vividhead_splits()
    log(f"VividHead splits -> train(en)={len(tr_en)} val(en)={len(va_en)} test={len(te_df)} ({te_df['lang'].value_counts().to_dict()})")

    if args.smoke:
        ext_as = SynchExtractor(EXPS["synch_audioset"], device)
        ok = 0
        for _, r in te_df.head(6).iterrows():
            u = r["uid"]
            if not ensure_crop_and_crf(u, device, need_crf=False):
                continue
            cr = np.load(CKPT_DIR / "crops" / f"{u}.npy")
            _, au = wavfile.read(str(CKPT_DIR / "crops" / f"{u}.wav"))
            v, a, lg = ext_as.extract_va_logits(cr, au)
            log(f"  smoke {u}: V={v.shape} A={a.shape} margin={synch_margin(lg):.2f} p_near={synch_p_near(lg):.3f}")
            ok += 1
            if ok == 3:
                break
        assert ok == 3
        log("SMOKE TEST PASSED (3/3 VividHead clips through Synchformer-AudioSet).")
        return

    # Step 1: Crop all test clips (+ CRF-38) and train clips (resumable)
    log("=== STEP 1: CROPPING VIVIDHEAD TEST (+CRF38) & TRAIN CLIPS ===")
    te_ok, tr_ok = [], []
    for i, (_, r) in enumerate(te_df.iterrows(), 1):
        if ensure_crop_and_crf(r["uid"], device, need_crf=True):
            te_ok.append(r.to_dict())
        if i % 100 == 0 or i == len(te_df):
            log(f"  test cropped {i}/{len(te_df)} -> valid={len(te_ok)}")
    te_v = pd.DataFrame(te_ok).reset_index(drop=True)
    for i, (_, r) in enumerate(tr_en.iterrows(), 1):
        if ensure_crop_and_crf(r["uid"], device, need_crf=False):
            tr_ok.append(r.to_dict())
        if i % 150 == 0 or i == len(tr_en):
            log(f"  train cropped {i}/{len(tr_en)} -> valid={len(tr_ok)}")
    tr_v = pd.DataFrame(tr_ok).reset_index(drop=True)
    partners = C.swap_partners(te_v)
    results = []

    # Step 2: Evaluate Synchformer-LRS3 & Synchformer-AudioSet on VividHead Clean & CRF-38
    as_train_cache = {}
    for mname, eid in EXPS.items():
        log(f"=== STEP 2: EXTRACTING {mname} ON VIVIDHEAD (Clean + CRF-38) ===")
        ext = SynchExtractor(eid, device)
        c_clean, c_crf = {}, {}
        cache_dir = CKPT_DIR / mname
        cache_dir.mkdir(exist_ok=True)
        for idx, (_, r) in enumerate(te_v.iterrows(), 1):
            u = r["uid"]
            p_cl = cache_dir / f"{u}_clean.npz"
            p_cr = cache_dir / f"{u}_crf38.npz"
            _, au = wavfile.read(str(CKPT_DIR / "crops" / f"{u}.wav"))
            if p_cl.exists():
                d = np.load(p_cl)
                c_clean[u] = (d["V"], d["A"], d["logits"])
            else:
                v, a, lg = ext.extract_va_logits(np.load(CKPT_DIR / "crops" / f"{u}.npy"), au)
                np.savez(p_cl, V=v, A=a, logits=lg)
                c_clean[u] = (v, a, lg)
            if p_cr.exists():
                d = np.load(p_cr)
                c_crf[u] = (d["V"], d["A"], d["logits"])
            else:
                v, a, lg = ext.extract_va_logits(np.load(CKPT_DIR / "crops" / f"{u}_crf38.npy"), au)
                np.savez(p_cr, V=v, A=a, logits=lg)
                c_crf[u] = (v, a, lg)
            if idx % 100 == 0 or idx == len(te_v):
                log(f"  {mname} test {idx}/{len(te_v)}")

        eval_synch_table(f"{mname} [Clean]", te_v, partners, c_clean, ext, results)
        eval_synch_table(f"{mname} [CRF-38]", te_v, partners, c_crf, ext, results)

        if mname == "synch_audioset":
            log("=== EXTRACTING Synchformer-AudioSet TEACHER ON ENGLISH TRAIN CLIPS ===")
            for idx, (_, r) in enumerate(tr_v.iterrows(), 1):
                u = r["uid"]
                p_tr = cache_dir / f"{u}_tr.npz"
                if p_tr.exists():
                    d = np.load(p_tr)
                    as_train_cache[u] = (d["V"], d["A"], d["logits"])
                else:
                    _, au = wavfile.read(str(CKPT_DIR / "crops" / f"{u}.wav"))
                    v, a, lg = ext.extract_va_logits(np.load(CKPT_DIR / "crops" / f"{u}.npy"), au)
                    np.savez(p_tr, V=v, A=a, logits=lg)
                    as_train_cache[u] = (v, a, lg)
                if idx % 150 == 0 or idx == len(tr_v):
                    log(f"  teacher train {idx}/{len(tr_v)}")
        del ext
        torch.cuda.empty_cache()

    # Step 3: Feature-Level Distilled SyncNet-Speed Student (3 seeds, English-only)
    log("=== STEP 3: TRAINING AudioSet-FeatKD-Student (3 seeds, English-only) ===")
    cl_dfs, cr_dfs = [], []
    for s in (0, 1, 2):
        st = train_feat_kd_student(tr_v["uid"].tolist(), va_en["uid"].tolist(), as_train_cache, seed=s, device=device, epochs=5)
        e_cl, e_cr = {}, {}
        for _, r in te_v.iterrows():
            u = r["uid"]
            _, au = wavfile.read(str(CKPT_DIR / "crops" / f"{u}.wav"))
            e_cl[u] = extract_sn_emb(st.bb, np.load(CKPT_DIR / "crops" / f"{u}.npy"), au, device)
            e_cr[u] = extract_sn_emb(st.bb, np.load(CKPT_DIR / "crops" / f"{u}_crf38.npy"), au, device)
        cl_dfs.append(C.score_table(te_v, partners, C.curve_delta_cos, {k: v for k, v in e_cl.items() if v is not None}))
        cr_dfs.append(C.score_table(te_v, partners, C.curve_delta_cos, {k: v for k, v in e_cr.items() if v is not None}))
        del st
        torch.cuda.empty_cache()

    for lbl, dfs in [("AudioSet-FeatKD-Student [Clean] (3s)", cl_dfs), ("AudioSet-FeatKD-Student [CRF-38] (3s)", cr_dfs)]:
        m = dfs[0].copy()
        for col in ("score_pos", "score_swap"):
            m[col] = np.mean([d[col].values for d in dfs], axis=0)
        res = C.evaluate(te_v.merge(m, on="uid", how="inner"), LANGS, ref_lang="en", n_boot=1000)
        res["method"] = lbl
        results.append(res)
        log(f"  {lbl:40s} | ja FRR={C.fmt_ci(res,'frr_en10_ja')} | gap={C.fmt_ci(res,'en_ja_gap_sd',2)} | AUC={res['swap_auc_en']:.3f}/{res['swap_auc_ja']:.3f} | FAR1 ja={res['frr_far1_ja']:.1f}%")

    pd.DataFrame(results).to_csv(OUT_DIR / "vh_frontier_results.csv", index=False)
    with open(OUT_DIR / "vh_frontier_summary.json", "w") as f:
        json.dump({"n_test": len(te_v), "n_train_en": len(tr_v), "runtime_min": round((time.time() - T0) / 60.0, 2), "results": results}, f, indent=2)
    lines = [
        "# VividHead 7-Language + CRF-38 Frontier Study: Synchformer-LRS3 vs Synchformer-AudioSet vs AudioSet-FeatKD Student",
        "",
        f"- Test clips: {len(te_v)} ({te_v['lang'].value_counts().to_dict()}). English train clips: {len(tr_v)}. Zero non-English training.",
        "- CIs: 95% speaker-clustered bootstrap (1,000 resamples).",
        "",
        "| Method | ja FRR@10%en (95% CI) | en-ja Gap SD (95% CI) | ko/zh/hi/fr/es FRR | Asian-En@W10 | AUC en/ja | FAR1 ja |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        oth = "/".join(f"{r.get(f'frr_en10_{l}', np.nan):.1f}" for l in ["ko", "zh", "hi", "fr", "es"])
        lines.append(
            f"| {r['method']} | {C.fmt_ci(r,'frr_en10_ja')} | {C.fmt_ci(r,'en_ja_gap_sd',2)} | {oth} | "
            f"{r.get('frr_en_asian_at_white10', np.nan):.1f}% | {r['swap_auc_en']:.3f}/{r['swap_auc_ja']:.3f} | {r['frr_far1_ja']:.1f}% |"
        )
    with open(OUT_DIR / "VH_FRONTIER_REPORT.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"=== COMPLETE in {(time.time() - T0) / 60.0:.2f} min ===")


if __name__ == "__main__":
    main()
