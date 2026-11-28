"""Judge filtering benchmark: data loading and metrics (research/benchmark/PLAN.md).

All inputs are per-clip score files already produced by earlier queue tasks (hpc-queue results/).
One long table per source with columns:
  dataset, uid, lang, spk, judge, cond, kind ('pos' | 'swap' | 'shift'), shift (frames, audio delay),
  score (higher = more in sync), pred (predicted offset in frames, NaN if the judge has none)
Speaker key `spk` = dataset:lang:speaker_id, the unit of analysis everywhere.
"""
import glob, os
import numpy as np, pandas as pd

R = os.environ.get("HPCQ_RESULTS", os.path.join(os.path.dirname(__file__), "../../../hpc-queue/results"))
CODE = os.path.join(os.path.dirname(__file__), "../..")

CORE = ["syncnet_v2", "stable_syncnet", "synchformer"]
EXTRA = ["synchformer_as", "wav2lip_expert", "avh_base_en", "avh_base_en_rz", "avh_base_ja",
         "avh_base_ja_meta", "avh_base_vox", "avh_large_vsr"]
JUDGES = CORE + EXTRA
NICE = {"syncnet_v2": "SyncNet", "stable_syncnet": "StableSyncNet", "synchformer": "Synchformer (VGGSound)",
        "synchformer_as": "Synchformer (AudioSet)", "wav2lip_expert": "Wav2Lip expert",
        "avh_base_en": "AV-HuBERT base en", "avh_base_en_rz": "AV-HuBERT base en (resize)",
        "avh_base_ja": "AV-HuBERT base ja", "avh_base_ja_meta": "AV-HuBERT base ja (meta)",
        "avh_base_vox": "AV-HuBERT base VoxCeleb", "avh_large_vsr": "AV-HuBERT large VSR",
        "pj": "PJ (ours, 3 seeds)", "pj_enja": "PJ en+ja", "syncnet_cohort": "SyncNet cohort z"}


def _glob(pat):
    fs = sorted(glob.glob(os.path.join(R, "*", "out", pat)))
    if not fs:
        raise FileNotFoundError(pat)
    return pd.concat([pd.read_csv(f, on_bad_lines="skip", low_memory=False) for f in fs], ignore_index=True)


def _clean(d):
    d = d.copy()
    d["score"] = pd.to_numeric(d.score, errors="coerce")
    if "error" in d:
        d = d[d.error.isna() | (d.error.astype(str).isin(["", "nan"]))]
    return d[d.score.notna()]


def _synch_core(d):
    """Synchformer (VGGSound) in the core scripts: score = max(p at class 0, p at the +5 frame zero point),
    as dose_analyse.py (D2 thread: p(+5) alone is wrong for many clips). p_true = p at class 0 / truth."""
    m = d.judge == "synchformer"
    pt = pd.to_numeric(d.loc[m, "p_true"], errors="coerce")
    pc = pd.to_numeric(d.loc[m, "p_corr"] if "p_corr" in d else d.loc[m, "score"], errors="coerce")
    d.loc[m, "score"] = np.fmax(pt, pc)
    return d


# ------------------------------------------------------------------ TalkVid study set (604 clips)
def tv604_meta():
    s = pd.read_csv(os.path.join(CODE, "hpc_next/results_hpc/judge_sample.csv"))
    s["lang"] = s.group
    s["spk"] = "talkvid:" + s.lang + ":" + s.speaker_id.astype(str)
    return s.set_index("uid")[["lang", "spk"]]


def load_tv604(conds=None):
    """Core judges from 24_streams (bk-streams-s*), extra judges from bk-extra-* (materialised versions).
    Positive = true audio, negative = swapped audio, same condition. cond 'v_null' is the clean clip."""
    meta = tv604_meta()
    c = _glob("bk-streams-s*/streams_*.csv")
    c = _clean(_synch_core(c.assign(score=pd.to_numeric(c.score, errors="coerce"))))
    c = c.rename(columns={"pred_offset": "pred"})
    c["kind"] = c.pair
    e = _clean(pd.concat([_glob("bk-extra-[av]*/judges_extra_*.csv"), _glob("bk-extra-swap/judges_extra_*.csv")]))
    e = e[pd.to_numeric(e.audio_shift, errors="coerce") == 0]
    e["kind"] = np.where(e.version.str.endswith("_swap"), "swap", "pos")
    e["cond"] = e.version.str.replace("_swap$", "", regex=True)
    e = e[e.cond.str.match(r"^[av]_")].rename(columns={"pred_offset": "pred"})
    d = pd.concat([c[["uid", "judge", "cond", "kind", "score", "pred"]], e[["uid", "judge", "cond", "kind", "score", "pred"]]])
    d = d.drop_duplicates(["uid", "judge", "cond", "kind"])
    d = d.join(meta, on="uid").dropna(subset=["spk"])
    d["dataset"], d["shift"] = "talkvid", 0
    if conds is not None:
        d = d[d.cond.isin(conds)]
    return d


# ------------------------------------------------------------------ design dev set (offset ladder)
def design_meta():
    m = pd.read_csv(os.path.join(CODE, "hpc_next/results_hpc/design_manifest_dev.csv"))
    m["spk"] = m.dataset + ":" + m.lang + ":" + m.speaker_id.astype(str)
    return m.set_index("uid")[["dataset", "lang", "spk"]]


def load_design():
    """Design dev clips with shifts 0, +-2, +-5, +-10 frames and a swap.
    TalkVid and MultiTalk from the aligned v2 build only (the v1 build was 2 to 10 frames misaligned,
    language-dependently); VoxBlink2 from v1 (not affected), Synchformer VB2 from the v2 primary-score rerun."""
    meta = design_meta()
    v2 = pd.concat([_glob("bk-design2-core-*/design2_core_*.csv"), _glob("bk-design2-score-r100-*/design2_r100_*.csv"),
                    _glob("bk-design2-score-swap-*/design2_swap_*.csv")])
    v1 = pd.concat([_glob("bk-design-core-[012]/design_core_*.csv"), _glob("bk-design-score-r100-*/design_r100_*.csv"),
                    _glob("bk-design-score-swap-*/design_swap_*.csv")])
    v1 = v1[v1.uid.str.startswith("vb2_")]
    v1 = v1[v1.judge != "synchformer"]
    s2 = _glob("bk-design2-synch-vb2/design2_synch_vb2.csv")
    d = pd.concat([v2, v1, s2], ignore_index=True)
    d["score"] = pd.to_numeric(d.score, errors="coerce")
    m = d.judge == "synchformer"       # 54_design_core: score = p at zero-point class, p_true = p at class 0
    d.loc[m, "score"] = np.fmax(d.loc[m, "score"], pd.to_numeric(d.loc[m, "p_true"], errors="coerce"))
    d = _clean(d).rename(columns={"pred_offset": "pred", "audio_shift": "shift"})
    d["shift"] = pd.to_numeric(d["shift"], errors="coerce").astype(int)
    d["kind"] = np.where(d.version == "swap", "swap", np.where(d["shift"] == 0, "pos", "shift"))
    d["cond"] = "v_null"
    d = d.drop_duplicates(["uid", "judge", "version", "shift"])
    d = d.join(meta, on="uid").dropna(subset=["spk"])
    return d[["dataset", "uid", "lang", "spk", "judge", "cond", "kind", "shift", "score", "pred", "dist0"]]


# ------------------------------------------------------------------ PJ and cohort SyncNet (TalkVid 604)
def load_pj():
    """PJ thread export: version r100 = true clip, cohort_swap = a cohort clip's audio (not the same swap
    partner as the official judges). Score = cohort z. PJ seeds s0..s2 kept separate (judge pj_s<k>)."""
    fs = sorted(glob.glob(os.path.join(R, "export-pj-1/out/export/pj_scores_speed.csv.part*.csv")))
    d = pd.concat([pd.read_csv(f) for f in fs])
    d = d[d.version.isin(["r100", "cohort_swap_r100", "cohort_swap"])]
    d = d[~((d.version == "cohort_swap") & d.uid.isin(d[d.version == "cohort_swap_r100"].uid))]
    ren = {"syncnet_emb": "syncnet_cohort", "pjG_P_s0": "pj_s0", "pjG_P_s1": "pj_s1", "pjG_P_s2": "pj_s2",
           "pjG_enja": "pj_enja"}
    d = d[d.judge.isin(ren)].assign(judge=lambda x: x.judge.map(ren))
    d["kind"] = np.where(d.version == "r100", "pos", "swap")
    d["score"], d["pred"] = d.z, d.pred
    meta = tv604_meta()
    d = d.drop(columns=["lang"]).join(meta, on="uid").dropna(subset=["spk"])
    d["dataset"], d["cond"], d["shift"] = "talkvid", "v_null", 0
    return d[["dataset", "uid", "lang", "spk", "judge", "cond", "kind", "shift", "score", "pred"]]


# ------------------------------------------------------------------ metrics
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def _wquantile_hi(x_sorted, w_sorted, far):
    """threshold t such that the weighted share of negatives with score > t is <= far (per row of w)"""
    cw = np.cumsum(w_sorted, axis=-1)
    tot = cw[..., -1:]
    idx = (cw < (1 - far) * tot).sum(-1)
    idx = np.minimum(idx, x_sorted.shape[-1] - 1)
    return x_sorted[idx]


def frr_at_far(pos, pos_spk, neg, neg_spk, far=0.01, B=1000, seed=0, thr=None):
    """False reject rate of true clips (speaker-weighted) at the threshold that accepts `far` of negatives
    (clip-weighted). Speaker-clustered bootstrap, threshold re-estimated in each resample (unless thr given).
    Returns est, lo, hi, threshold."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    spks = np.unique(np.r_[pos_spk, neg_spk])
    ix = {s: i for i, s in enumerate(spks)}
    ps = np.array([ix[s] for s in pos_spk]); ns = np.array([ix[s] for s in neg_spk])
    order = np.argsort(neg); neg_s, ns_s = neg[order], ns[order]
    S = len(spks)
    npos_spk = np.bincount(ps, minlength=S)

    def est(cnt):                                  # cnt: (b, S) speaker multiplicities
        t = _wquantile_hi(neg_s, cnt[:, ns_s], far) if thr is None else np.full(len(cnt), thr)
        rej = (pos[None, :] < t[:, None]).astype(float)                       # (b, npos)
        # speaker-weighted: each sampled speaker contributes its own FRR once per draw
        frr_s = np.stack([np.bincount(ps, weights=r, minlength=S) for r in rej]) / np.maximum(npos_spk, 1)
        w = cnt * (npos_spk > 0)
        return (frr_s * w).sum(1) / np.maximum(w.sum(1), 1), t

    e, t0 = est(np.ones((1, S)))
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(B)])
    bs, _ = est(cnt)
    return e[0], np.percentile(bs, 2.5), np.percentile(bs, 97.5), t0[0]


def spk_boot(values, spk, B=1000, seed=0, stat=np.mean):
    """speaker means, then mean over speakers with a speaker bootstrap"""
    s = pd.Series(values).groupby(np.asarray(spk)).mean().to_numpy()
    rng = np.random.default_rng(seed)
    bs = s[rng.integers(0, len(s), (B, len(s)))].mean(1)
    return s.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def platt(x, y, iters=60):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m, sd = x.mean(), x.std() + 1e-12
    z = (x - m) / sd
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(w[0] + w[1] * z)))
        Z = np.c_[np.ones_like(z), z]
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w -= np.linalg.solve(H, Z.T @ (p - y))
    return lambda s: 1 / (1 + np.exp(-(w[0] + w[1] * (np.asarray(s, float) - m) / sd)))


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    e = np.minimum((p * bins).astype(int), bins - 1)
    out = 0.0
    for b in range(bins):
        m = e == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return out


def half(spk, seed):
    """deterministic speaker split for calibration (seeded)"""
    rng = np.random.default_rng(seed)
    u = np.unique(spk)
    cal = set(rng.permutation(u)[: len(u) // 2])
    return np.array([s in cal for s in spk])
