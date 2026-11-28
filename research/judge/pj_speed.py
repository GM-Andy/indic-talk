"""Speed-edit slope per judge (PREREG_PJ outcome 5) from pj_scores_speed.csv.

python pj_speed.py pj_scores_speed.csv OUT.csv [B=1000]
Within clip: (score at r132 - score at r076) / log(1.32/0.76), in English SD of the r100 score.
Both versions are edited (RIFE + atempo), so the double-processing confound of r1null does not apply.
Reported for score columns raw, contrast, z, per language and pooled, speaker bootstrap 95% CI.
"""
import sys

import numpy as np
import pandas as pd

LOGR = np.log(1.32 / 0.76)


def main():
    d = pd.read_csv(sys.argv[1]); out = sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    d = d[d.version.isin(["r076", "r100", "r132"]) & (d.audio_shift == 0)]
    rows = []
    rng = np.random.default_rng(0)
    for (j, ), g in d.groupby(["judge"]):
        for col in ("raw", "contrast", "z"):
            w = g.pivot_table(index=["uid", "lang", "speaker_id"], columns="version", values=col).reset_index()
            if not {"r076", "r132", "r100"} <= set(w.columns):
                continue
            sd = w[w.lang == "en"]["r100"].std()
            w["slope"] = (w.r132 - w.r076) / LOGR / sd
            w = w.dropna(subset=["slope"])
            for lang, h in [("all", w)] + list(w.groupby("lang")):
                spk = h.groupby("speaker_id").slope.mean()
                est = spk.mean()
                bs = [rng.choice(spk.values, len(spk)).mean() for _ in range(B)]
                rows.append(dict(judge=j, score=col, lang=lang, slope_sd_per_log_speed=est,
                                 lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n_clips=len(h), n_spk=len(spk)))
    r = pd.DataFrame(rows); r.to_csv(out, index=False)
    print(r[r.lang == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
