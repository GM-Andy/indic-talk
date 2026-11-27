"""D0 analysis: Synchformer offset accuracy and zero point per language, speaker-clustered bootstrap.

usage: python 35b_synch_offset_analyse.py SYNCHOFF_DIR_OR_CSV... OUT [B=2000]
Per language and shift h (frames): accuracy = share of clips whose argmax class is the class of
(c - h), c = the English modal argmax at shift 0 (the zero point on our inputs); also the language's own
zero point c_L, the probability mass on the correct class, and for ja minus en (and each language minus en)
the difference with a 95% CI that resamples speakers. "within1" counts the neighbouring class as correct.
Writes OUT/synchoff_summary.csv and prints it.
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

args = sys.argv[1:]
B = int(args[-1]) if args[-1].isdigit() else 2000
if args[-1].isdigit():
    args = args[:-1]
OUT = Path(args[-1]); OUT.mkdir(parents=True, exist_ok=True)
files = [f for a in args[:-1] for f in (sorted(glob.glob(f"{a}/*synchoff*.csv")) if Path(a).is_dir() else [a])]
d = pd.concat([pd.read_csv(f, dtype={"uid": str, "speaker_id": str}) for f in files], ignore_index=True)
d = d[d.error.isna()].drop_duplicates(["uid", "shift"]).copy()
P = d[[c for c in d.columns if c.startswith("p") and c[1:].isdigit()]].values
K = P.shape[1]
step = 5.0                                           # frames per class (0.2 s)
cls_frames = (np.arange(K) - (K - 1) / 2) * step
d["pred"] = d.argmax_frames.astype(float)
en0 = d[(d.lang == "en") & (d["shift"] == 0)].pred
c = float(en0.median())
d["c_own"] = d.groupby("lang")["pred"].transform(lambda s: np.nan)
own = {L: float(g[g["shift"] == 0].pred.median()) for L, g in d.groupby("lang")}
d["tgt_en"] = c - d["shift"]            # delaying the audio by h frames moves the predicted offset by -h (checked on data)
d["tgt_own"] = d.lang.map(own) - d["shift"]
d["acc_en0"] = (d.pred - d.tgt_en).abs() < step / 2
d["acc_own"] = (d.pred - d.tgt_own).abs() < step / 2
d["within1"] = (d.pred - d.tgt_en).abs() < 1.5 * step
j = np.abs(cls_frames[None, :] - d.tgt_en.values[:, None]).argmin(1)
d["p_correct"] = P[np.arange(len(d)), j]
print(f"English zero point c = {c:+.1f} frames; own zero points: {own}; rows {len(d)}; langs {d.lang.value_counts().to_dict()}")
rng = np.random.default_rng(0)


def boot(x, g, B):
    """speaker-clustered resample of per-clip metric x (array) for the groups in g (speaker ids)."""
    sp = pd.Series(x).groupby(np.asarray(g)).agg(["sum", "count"])
    ids = np.arange(len(sp)); out = np.empty(B)
    for b in range(B):
        k = rng.choice(ids, len(ids)); out[b] = sp["sum"].values[k].sum() / sp["count"].values[k].sum()
    return out


rows = []
for h in sorted(d["shift"].unique()):
    sub = d[d["shift"] == h]
    for m in ("acc_en0", "acc_own", "within1", "p_correct"):
        res = {}
        for L, g in sub.groupby("lang"):
            res[L] = (g[m].astype(float).values, g.speaker_id.values)
        for L, (x, sp) in res.items():
            bl = boot(x, sp, B)
            row = dict(shift=int(h), metric=m, lang=L, n_clips=len(x), n_spk=len(set(sp)), est=x.mean(),
                       lo=np.percentile(bl, 2.5), hi=np.percentile(bl, 97.5))
            if L != "en" and "en" in res:
                be = boot(*res["en"], B); dd = bl - be
                row.update(diff_vs_en=x.mean() - res["en"][0].mean(), diff_lo=np.percentile(dd, 2.5), diff_hi=np.percentile(dd, 97.5))
            rows.append(row)
S = pd.DataFrame(rows)
S.to_csv(OUT / "synchoff_summary.csv", index=False, float_format="%.4f")
print(S[S.metric == "acc_en0"].to_string(index=False, float_format="%.3f"))
print(S[(S.metric == "acc_own")].to_string(index=False, float_format="%.3f"))
