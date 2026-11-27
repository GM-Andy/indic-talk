"""Exploratory checks added after the first pass (not preregistered; labelled as such in RESULTS.md).
1. Lip-motion slope with MediaPipe aperture speed (the 577-clip study's measure), speaker-bootstrap CI.
2. Per-language false-reject rate at a matched false-accept rate on swapped audio (FAR = 1%, 0.5%).
"""
import json
import sys

import numpy as np
import pandas as pd

from analyse import boot_ci, slope

R = sys.argv[1] if len(sys.argv) > 1 else "results"
s = pd.read_csv(f"{R}/clip_scores.csv", dtype={"speaker": str})
n = pd.read_csv(f"{R}/swap_scores.csv")
L = ["en", "ja", "zh", "es", "ko", "hi"]
C = ["conf", "curve_z", "cohort_z", "cohort_curve_z", "resid"]
sub = s[s.lang.isin(L)].dropna(subset=["aper_speed"]).copy()
sub = sub[sub.aper_speed > 0]
sub["logm"] = np.log(sub.aper_speed)
out = {"aper_slope_sd": {}, "frr_at_far": {}}
for c in C:
    b = slope(sub, c + "_sd")
    ci = boot_ci(sub, lambda x: slope(x, c + "_sd"), n=1000)
    out["aper_slope_sd"][c] = [round(b, 3), round(float(ci[0]), 3), round(float(ci[1]), 3)]
negL = n[n.lang.isin(L)]
for far in (0.01, 0.005):
    for c in C:
        t = np.quantile(negL[c], 1 - far)
        row = {}
        for l in L:
            d = s[s.lang == l]
            ci = boot_ci(d, lambda x: (x[c] < t).mean())
            row[l] = [round(float((d[c] < t).mean()), 3), round(float(ci[0]), 3), round(float(ci[1]), 3)]
        out["frr_at_far"][f"{far}_{c}"] = row
json.dump(out, open(f"{R}/summary_extra.json", "w"), indent=1)
for k, v in out["aper_slope_sd"].items():
    print("aper slope", k, v)
for k, v in out["frr_at_far"].items():
    print("FRR@FAR", k, {l: x[0] for l, x in v.items()}, "ja CI", v["ja"][1:])
