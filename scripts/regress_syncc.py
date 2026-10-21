"""Phase A2: does language still predict Sync-C once face size, voicing and video quality are held fixed?

OLS on clips.csv from analyze_offsets.py with speaker-clustered standard errors:
    sync_c ~ C(language, Treatment(ref)) + log(face_px) + voiced [+ dover] [+ log(face_res)]
Optional covariates come from the manifest (TalkVid metadata) when present.
"""

import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--ref", default="English")
    p.add_argument("--target", default="sync_c")
    args = p.parse_args()

    clips = pd.read_csv(os.path.join(args.run, "clips.csv"))
    meta = pd.DataFrame(list(csv.DictReader(open(args.manifest))))
    extra = [c for c in ("dover", "face_res") if c in meta and meta[c].replace("", np.nan).notna().any()]
    if extra:
        clips = clips.merge(meta[["clip_id", *extra]], on="clip_id", how="left")
        for c in extra:
            clips[c] = pd.to_numeric(clips[c], errors="coerce")
    clips["log_face_px"] = np.log(clips["face_px"])
    terms = [f"C(language, Treatment('{args.ref}'))", "log_face_px", "voiced"]
    if "dover" in extra:
        terms.append("dover")
    if "face_res" in extra:
        clips["log_face_res"] = np.log(clips["face_res"])
        terms.append("log_face_res")
    if "mouth_motion" in clips and clips["mouth_motion"].notna().any():
        terms.append("mouth_motion")  # less visible articulation lowers confidence without judge bias
    clips = clips.dropna(subset=[args.target, "log_face_px", "voiced"]
                         + [t for t in ("dover", "log_face_res", "mouth_motion") if t in terms])

    out = {}
    for name, rhs in (("raw", terms[:1]), ("controlled", terms)):
        formula = f"{args.target} ~ " + " + ".join(rhs)
        fit = smf.ols(formula, data=clips).fit(cov_type="cluster", cov_kwds={"groups": clips["speaker"].astype("category").cat.codes})
        ci = fit.conf_int()
        out[name] = {"formula": formula, "n": int(fit.nobs),
                     "terms": {k: {"coef": float(fit.params[k]), "ci": [float(ci.loc[k, 0]), float(ci.loc[k, 1])],
                                   "p": float(fit.pvalues[k])} for k in fit.params.index}}
        print(f"\n== {name}: {formula} (n={int(fit.nobs)}, speaker-clustered SE)")
        for k, v in out[name]["terms"].items():
            print(f"  {k:55s} {v['coef']:+.3f}  [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  p={v['p']:.3g}")
    json.dump(out, open(os.path.join(args.run, f"regression_{args.target}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
