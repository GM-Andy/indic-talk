"""Audit speaker-ID disjointness, YouTube video-ID overlap, and embedding near-duplicates."""

import os
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from articsync.data import is_vb2_id, raw_speaker_id, split_bucket


def load_mean_embs(df: pd.DataFrame, feat_dir: Path, is_mt: bool = False) -> tuple[list[str], np.ndarray]:
    uids, vecs = [], []
    for r in df.itertuples():
        p = (feat_dir / f"{r.uid}.npz") if is_mt else (feat_dir / f"{r.uid}__v_null.npz")
        ap = p if is_mt else (feat_dir / f"{r.uid}__aud.npz")
        if not (p.exists() and ap.exists()):
            continue
        zv = np.load(p)
        mv_key = "mvsr_clean" if is_mt else "mvsr"
        mm_key = "mms" if is_mt else "mms_0"
        mv = np.asarray(zv[mv_key], dtype=np.float32).mean(axis=0)
        mv /= np.linalg.norm(mv) + 1e-6
        za = zv if is_mt else np.load(ap)
        mm = np.asarray(za[mm_key], dtype=np.float32).mean(axis=0)
        mm /= np.linalg.norm(mm) + 1e-6
        joint = np.concatenate([mv, mm])
        joint /= np.linalg.norm(joint) + 1e-6
        uids.append(r.uid)
        vecs.append(joint)
    return uids, np.stack(vecs) if vecs else np.zeros((0, 1792), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"), help="Root holding clips/, feats/ and software/ (see data/README.md)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    wdir = Path(args.work)
    mdir = wdir / "articsync_v3/manifests"
    out_p = Path(args.out) if args.out else (wdir / "articsync_v3/overlap_audit.csv")

    tr = pd.read_csv(mdir / "train_split_a.csv", dtype=str)
    tv = pd.read_csv(wdir / "factorsync/manifests/eval_talkvid.csv", dtype=str)
    vb_dev = pd.read_csv(wdir / "factorsync/manifests/eval_vb2_dev.csv", dtype=str)
    b1 = pd.read_csv(mdir / "test_vb2_split_b1.csv", dtype=str)
    bil = pd.read_csv(mdir / "test_bilingual_b1.csv", dtype=str)
    zs = pd.read_csv(mdir / "test_zeroshot_6lang.csv", dtype=str)

    # 1. Exact VoxBlink2 speaker ID disjointness & Split-B2 lockbox check
    sets = {}
    for nm, df in [("train_split_a", tr), ("eval_vb2_dev", vb_dev), ("test_vb2_split_b1", b1), ("test_bilingual_b1", bil)]:
        spks = {raw_speaker_id(s) for s in df["speaker_id"] if is_vb2_id(str(s))}
        b2 = [s for s in spks if split_bucket(s) == 3]
        assert not b2, f"Split-B2 leak in {nm}: {b2[:5]}"
        sets[nm] = spks
        print(f"[ID CHECK] {nm:20s}: vb2_spks={len(spks)}, split_b2=0")

    for a, b in [("train_split_a", "eval_vb2_dev"), ("train_split_a", "test_vb2_split_b1"), ("train_split_a", "test_bilingual_b1"), ("eval_vb2_dev", "test_vb2_split_b1")]:
        ov = sets[a] & sets[b]
        print(f"[DISJOINT] {a} & {b} = {len(ov)} speakers")
        assert len(ov) == 0, f"Overlap found: {list(ov)[:5]}"

    # 2. YouTube video ID overlap: MultiTalk speaker_id (11-char YT ID) vs zeroshot_6lang speaker_id (11-char YT ID)
    mt_yt = set(tr[tr["source"] == "multitalk"]["speaker_id"])
    zs_yt = set(zs["speaker_id"])
    print(f"[YT ID CHECK] multitalk ({len(mt_yt)}) & zeroshot_6lang ({len(zs_yt)}) = {len(mt_yt & zs_yt)}")

    # 3. Cross-source embedding cosine similarity (detects any shared YouTube source video/identity across ID spaces)
    mt_df = tr[tr["source"] == "multitalk"]
    u_mt, e_mt = load_mean_embs(mt_df, wdir / "factorsync/articsync_feats/mt", is_mt=True)
    rows = []
    for nm, df, fd in [
        ("eval_talkvid", tv, wdir / "factorsync/articsync_feats/talkvid"),
        ("eval_vb2_dev", vb_dev, wdir / "factorsync/articsync_feats/vb2_dev"),
    ]:
        u_ev, e_ev = load_mean_embs(df, fd, is_mt=False)
        if len(e_mt) == 0 or len(e_ev) == 0:
            continue
        sims = e_ev @ e_mt.T  # [N_ev, N_mt]
        top_sim = sims.max(axis=1)
        top_idx = sims.argmax(axis=1)
        n_gt90 = int((top_sim > 0.90).sum())
        n_gt92 = int((top_sim > 0.92).sum())
        print(f"[EMB AUDIT] multitalk ({len(u_mt)}) vs {nm:14s} ({len(u_ev)}): max_cos={top_sim.max():.4f}, p99={np.quantile(top_sim, 0.99):.4f}, >0.90={n_gt90}, >0.92={n_gt92}")
        for i in np.argsort(-top_sim)[:15]:
            rows.append(dict(eval_set=nm, eval_uid=u_ev[i], nearest_mt_uid=u_mt[top_idx[i]], joint_cos=float(top_sim[i])))
    pd.DataFrame(rows).to_csv(out_p, index=False)
    print(f"Saved overlap audit -> {out_p}")


if __name__ == "__main__":
    main()
