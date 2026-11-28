"""Which null is right for the speed edits? r100 = original frames, atempo=1 (clean).
r1null = every frame RIFE-interpolated twice, audio atempo 2.0 then 0.5 (double processing).
r132/r076 = single RIFE pass + single atempo. Reports (per judge, English-SD units, speaker bootstrap):
r1null - r100 (cost of the null's processing), r132 - r1null (the old H1 contrast), r132 - r100,
and the processing-matched symmetric slope (r132 - r076) / log(1.32/0.76)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(2); B = 2000
spk = pd.read_csv("hpc_next/results_hpc/judge_sample.csv").set_index("uid").speaker_id
j = pd.read_csv("hpc_next/results_hpc/judges.csv"); e = pd.read_csv("hpc_next/results_hpc/judges_extra.csv")
d = pd.concat([j, e])[["uid", "version", "audio_shift", "judge", "score", "error"]]
d = d[d.error.isna() & d.score.notna() & (d.audio_shift == 0)].groupby(["uid", "version", "judge"]).score.mean().unstack("version")
d = d.reset_index(); d["lang"] = d.uid.str[:2]; d["spk"] = d.lang + d.uid.map(spk).astype(str)
rows = []
for jn, g in d.groupby("judge"):
    sd = g[g.lang == "en"].r100.std()
    c = {"r1null-r100": (g.r1null - g.r100) / sd, "r132-r1null": (g.r132 - g.r1null) / sd,
         "r132-r100": (g.r132 - g.r100) / sd, "slope_r132_vs_r076": (g.r132 - g.r076) / sd / np.log(1.32 / 0.76)}
    for k, v in c.items():
        for L in ["all", "en", "ja"]:
            m = g.assign(v=v)
            m = m if L == "all" else m[m.lang == L]
            s = m.groupby("spk").v.mean().dropna().to_numpy()
            bs = s[rng.integers(0, len(s), (B, len(s)))].mean(1)
            rows.append(dict(judge=jn, contrast=k, lang=L, est=s.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
R = pd.DataFrame(rows).round(3); R.to_csv("research/swarm/null_check.csv", index=False)
print(R[R.lang == "all"].pivot(index="judge", columns="contrast", values="est").to_string())
print(R[R.lang != "all"].pivot_table(index=["judge"], columns=["contrast", "lang"], values="est").round(2).to_string())
