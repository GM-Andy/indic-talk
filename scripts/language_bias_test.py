"""Is each judge's per-language false-rejection rate different from what random grouping of speakers gives?

For every judge on the held-out sets: threshold at 1% of held-out English wrong-speaker pairs accepted
(the `mfrr_swap_1pct` rule in articsync/scoring.py), reject indicator per real clip, then three statistics
over languages:
  spread  max minus min per-language rejection rate (points)
  chi2    Pearson chi-square of rejections by language (scale-free: divides by p(1-p))
  ratio   rejection rate of non-English clips over English clips
Null: language labels permuted across speakers (each speaker keeps all its clips), 10,000 times.
p = (1 + #null >= observed) / (1 + N). Multi-seed models: per-clip rejection averaged over seeds.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from articsync.data import assert_no_split_b2
from evaluate import eval_cca_feature_dir, eval_checkpoints_dict, load_baseline_arrays, preload_feature_dir

ARMS = ("BiEncoder-1D", "ArticSync-ACV-Lite")
BASELINES = [
    ("stock_syncnet", "stock_syncnet_{ds}_s*.csv", "shift_aware", 1.0),
    ("avh_base_en", "avh_base_en_{ds}_s*.csv", "shift_aware", 1.0),
    ("synchformer_as_p0", "synchformer_as_{ds}_s*.csv", "p_zero", -1.0),
    ("synchformer_lrs3_p0", "synchformer_lrs3_{ds}_s*.csv", "p_zero", -1.0),
]


def reject_matrix(runs: list[dict], cond: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Per-clip rejection, averaged over seeds, with the clean-condition English-held threshold rule."""
    rej = []
    for d in runs:
        sub = d[cond]["sub_df"]
        langs = sub["lang"].to_numpy()
        held = sub["calib"].astype(str).to_numpy() != "1"
        en_h = held & (langs == "en")
        tau = float(np.nanquantile(d[cond]["swp"][en_h].ravel(), 0.99))
        pos = d[cond]["pos"]
        r = np.where(np.isfinite(pos), (pos < tau).astype(float), np.nan)
        rej.append(r)
    return np.nanmean(np.stack(rej), axis=0), runs[0][cond]["sub_df"]


def stats(rej: np.ndarray, langs: np.ndarray, order: list[str]) -> tuple[float, float, float, dict]:
    rates = {lg: float(np.nanmean(rej[langs == lg])) for lg in order}
    vals = np.array([rates[lg] for lg in order])
    p = float(np.nanmean(rej))
    n = np.array([np.sum(langs == lg) for lg in order])
    chi2 = float(np.sum(n * (vals - p) ** 2) / max(p * (1 - p), 1e-9))
    non_en = langs != "en"
    ratio = float(np.nanmean(rej[non_en]) / max(np.nanmean(rej[langs == "en"]), 1e-9))
    return float(vals.max() - vals.min()) * 100.0, chi2, ratio, rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/scratch/tanmay.mohan.ug24/indicsync_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    wdir = Path(args.work)
    sw_root = str(wdir / "software")
    ckpt_dir = wdir / "articsync_v3/checkpoints"
    man_dir = wdir / "articsync_v3/manifests"
    feat_root = wdir / "articsync_v3/feats"
    bdir = wdir / "articsync_v3/baseline_csv"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cpu"

    sets = [
        ("vb2_b1", man_dir / "test_vb2_split_b1.csv", ("v_null", "v_occ75")),
        ("zeroshot_6lang", man_dir / "test_zeroshot_6lang.csv", ("v_null", "v_occ75")),
    ]
    rows, rate_rows = [], []
    for ds, man_p, conds in sets:
        df = pd.read_csv(man_p, dtype=str)
        if ds == "vb2_b1":
            assert_no_split_b2(df["speaker_id"].unique(), "holdout_vb2_b1")
        fdir = feat_root / ds
        cache = preload_feature_dir(df, fdir, conds)
        runs = eval_checkpoints_dict(list(ARMS), ckpt_dir, df, fdir, conds, dev, sw_root, cache, workers=args.workers)
        cca_p = ckpt_dir / "ArticSync-CCA.npz"
        if cca_p.exists():
            runs["ArticSync-CCA"] = [eval_cca_feature_dir(dict(np.load(cca_p)), df, fdir, conds, cache=cache)]
        for jname, pat, scol, osign in BASELINES:
            csvs = sorted(bdir.glob(pat.format(ds=ds)))
            if csvs:
                runs[jname] = [load_baseline_arrays(csvs, cache["sub_df"], conds, scol, off_sign=osign)]

        for cond in conds:
            for jname, rl in runs.items():
                rl = [d for d in rl if cond in d]
                if not rl:
                    continue
                rej, sub = reject_matrix(rl, cond)
                langs = sub["lang"].to_numpy()
                held = (sub["calib"].astype(str).to_numpy() != "1") & np.isfinite(rej)
                rej, langs, spk = rej[held], langs[held], sub["speaker_id"].to_numpy()[held]
                order = sorted(set(langs.tolist()))
                spread, chi2, ratio, rates = stats(rej, langs, order)
                # Speaker-level permutation: shuffle the speaker -> language map.
                spk_u, inv = np.unique(spk, return_inverse=True)
                spk_lang = pd.Series(langs).groupby(inv).first().to_numpy()
                rng = np.random.default_rng(20261201)
                null = np.empty((args.n_perm, 3))
                for i in range(args.n_perm):
                    pl = rng.permutation(spk_lang)[inv]
                    s_, c_, r_, _ = stats(rej, pl, order)
                    null[i] = (s_, c_, r_)
                pv = [(1 + np.sum(null[:, k] >= v)) / (1 + args.n_perm) for k, v in enumerate((spread, chi2, ratio))]
                rows.append(dict(
                    dataset=ds, cond=cond, judge=jname, n_clips=int(len(rej)), n_speakers=int(len(spk_u)),
                    frr_all=float(np.mean(rej) * 100), frr_en=rates.get("en", np.nan) * 100,
                    frr_non_en=float(np.mean(rej[langs != "en"]) * 100),
                    spread=spread, spread_null_median=float(np.median(null[:, 0])), spread_null_95=float(np.quantile(null[:, 0], 0.95)), p_spread=pv[0],
                    chi2=chi2, chi2_null_median=float(np.median(null[:, 1])), p_chi2=pv[1],
                    ratio_non_en_to_en=ratio, ratio_null_median=float(np.median(null[:, 2])), ratio_null_95=float(np.quantile(null[:, 2], 0.95)), p_ratio=pv[2],
                ))
                for lg in order:
                    rate_rows.append(dict(dataset=ds, cond=cond, judge=jname, lang=lg,
                                          n_clips=int(np.sum(langs == lg)), frr=rates[lg] * 100))
                print(f"[{ds} {cond}] {jname}: spread {spread:.1f} (null med {np.median(null[:, 0]):.1f}, p={pv[0]:.4f}) "
                      f"ratio {ratio:.2f} (p={pv[2]:.4f}) chi2 p={pv[1]:.4f}", flush=True)
            pd.DataFrame(rows).to_csv(out / "language_bias_test.csv", index=False)
            pd.DataFrame(rate_rows).to_csv(out / "language_bias_rates.csv", index=False)
    print("LANGUAGE_BIAS_DONE", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
