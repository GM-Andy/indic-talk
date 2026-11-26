"""Cross-dub arm analysis (prereg research/backlog/PREREG_CROSSDUB.md). CPU only.

usage: python 28b_crossdub_analyse.py judges_crossdub.csv design.csv out_dir [B=2000]
Every face clip is generated twice, once with an English and once with a Japanese donor audio.
Per judge, in units of the SD of the F_en A_en cell (true pairs only):
  audio_effect  mean over faces of [score(A_en) - score(A_ja)]   (paired within face)
  face_effect   mean over audio cells of [mean(F_en) - mean(F_ja)]
  interaction   (F_en A_en - F_en A_ja) - (F_ja A_en - F_ja A_ja)
  audio_share   audio_effect / (audio_effect + face_effect)   (if both are positive)
  auc_<cell>    true vs swapped audio within cell (does the generated video carry sync info)
95% CIs: bootstrap over face speakers within face language, both cells of a face move together.
Judges: syncnet_v2, stable_syncnet (caution: LatentSync is trained with StableSyncNet as its sync
loss), synchformer and synchformer_full (p0_or_next, the zero-point-robust score).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

src, des, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
OUT.mkdir(parents=True, exist_ok=True)
j = pd.read_csv(src)
d = pd.read_csv(des, dtype={"face_speaker": str})
sy = j.judge.str.startswith("synchformer")
j.loc[sy, "score"] = j.loc[sy, "p0_or_next"]
j = j[j.pair.isin(["true", "swap"]) & pd.to_numeric(j.score, errors="coerce").notna()].copy()
j["score"] = j.score.astype(float)
j = j.merge(d[["uid", "face", "face_lang", "face_speaker", "audio_lang", "cell"]], on="uid")


def auc(p, n):
    if len(p) == 0 or len(n) == 0:
        return np.nan
    r = pd.Series(np.concatenate([p, n])).rank().values
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def stats(t, w):
    m = t.pivot_table(index=["face", "face_lang"], columns="audio_lang", values="score").dropna().reset_index()
    ref = t[t.cell == "Fen_Aen"].score.std(ddof=1)
    cm = {c: t[t.cell == c].score.mean() for c in ("Fen_Aen", "Fen_Aja", "Fja_Aen", "Fja_Aja")}
    out = dict(audio_effect=(m.en - m.ja).mean() / ref,
               audio_effect_fen=(m[m.face_lang == "en"].en - m[m.face_lang == "en"].ja).mean() / ref,
               audio_effect_fja=(m[m.face_lang == "ja"].en - m[m.face_lang == "ja"].ja).mean() / ref,
               face_effect=((cm["Fen_Aen"] + cm["Fen_Aja"]) - (cm["Fja_Aen"] + cm["Fja_Aja"])) / 2 / ref,
               interaction=((cm["Fen_Aen"] - cm["Fen_Aja"]) - (cm["Fja_Aen"] - cm["Fja_Aja"])) / ref)
    a, f = out["audio_effect"], out["face_effect"]
    out["audio_share"] = a / (a + f) if a > 0 and f > 0 else np.nan
    for c in cm:
        out[f"mean_{c}"] = cm[c]
        out[f"auc_{c}"] = auc(t[t.cell == c].score.values, w[w.cell == c].score.values)
    return out


rng = np.random.default_rng(0)
rows = []
for judge, g in j.groupby("judge"):
    t, w = g[g.pair == "true"], g[g.pair == "swap"]
    if t.cell.nunique() < 4:
        continue
    pt = stats(t, w)
    spk = {L: t[t.face_lang == L].face_speaker.unique() for L in ("en", "ja")}
    tb, wb = dict(tuple(t.groupby("face_speaker"))), dict(tuple(w.groupby("face_speaker")))
    dr = []
    for _ in range(B):
        ks = [k for L in spk for k in rng.choice(spk[L], len(spk[L]))]
        tt = pd.concat([tb[k].assign(face=tb[k].face + f"#{i}") for i, k in enumerate(ks)])
        ww = pd.concat([wb[k] for k in ks if k in wb]) if wb else w
        dr.append(stats(tt, ww))
    dr = pd.DataFrame(dr)
    for k, v in pt.items():
        rows.append(dict(judge=judge, stat=k, value=v, lo=dr[k].quantile(0.025), hi=dr[k].quantile(0.975),
                         n_faces=t.face.nunique()))
r = pd.DataFrame(rows)
r.to_csv(OUT / "crossdub_summary.csv", index=False, float_format="%.4f")
print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
