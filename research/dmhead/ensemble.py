"""Average several heads' scores per candidate after standardising each run: python3 ensemble.py OUT.csv a.csv b.csv ..."""
import sys
import pandas as pd

runs = [pd.read_csv(f) for f in sys.argv[2:]]
out = runs[0][["uid", "spk", "lang", "cand", "shift", "offset"]].copy()
out["score"] = sum(((d.score - d.score.mean()) / d.score.std()).to_numpy() for d in runs) / len(runs)
out.to_csv(sys.argv[1], index=False)
