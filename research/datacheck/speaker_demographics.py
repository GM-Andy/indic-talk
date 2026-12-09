"""Inferred speaker gender and age per clip, from audio only (CPU).

Model: audeering/wav2vec2-large-robust-24-ft-age-gender (Burkhardt et al. 2023, CC BY-NC-SA 4.0),
trained on aGender, Mozilla Common Voice, TIMIT and VoxCeleb2. Outputs P(female), P(male), P(child)
and age in years. A model-free cross-check: median F0 of voiced frames (librosa.pyin, 60-400 Hz).

Inputs, either:
  --table T.csv        an audit table (uid, lang, dataset, cluster, path) or an ArticSync manifest
                       (uid, lang, speaker_id, mp4_path; --dataset names it)
  --lp UTTS.csv RAW    a langpilot selection; clips RAW/<uid>.mp4; --role train|eval|all
  --per_spk K          at most K clips per speaker (seeded, distinct videos first)
Writes --out OUT.csv (uid, lang, dataset, cluster, p_female, p_male, p_child, age, f0_med, dur, error).
Resumable per clip; --shard i/k. Audio: first --max_s seconds (default 10), 16 kHz mono via ffmpeg.
Estimates are descriptive only (dataset composition), never used to select or exclude clips.
"""
import argparse, os, subprocess, sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--table")
ap.add_argument("--lp", nargs=2, metavar=("UTTS", "RAW"))
ap.add_argument("--role", default="all")
ap.add_argument("--per_spk", type=int, default=0)
ap.add_argument("--dataset", default="langpilot")
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--max_s", type=float, default=10.0)
ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", 4)))
A = ap.parse_args()
torch.set_num_threads(A.threads)

if A.table:  # audit table, or an ArticSync manifest (uid, lang, speaker_id, mp4_path)
    u = pd.read_csv(A.table, dtype=str)
    u["path"] = u["mp4_path"] if "mp4_path" in u else u["path"]
    u["cluster"] = u["cluster"] if "cluster" in u else u["speaker_id"]
    u["dataset"] = u["dataset"] if "dataset" in u else A.dataset
    u["spk"], u["youtube_id"] = u.cluster, u.uid
else:
    u = pd.read_csv(A.lp[0], dtype=str)
    if A.role != "all":
        u = u[u.role == A.role]
    u["path"] = [os.path.join(A.lp[1], f"{x}.mp4") for x in u.uid]
    u = u[[os.path.exists(x) for x in u.path]]
    u["cluster"], u["dataset"] = u.spk, A.dataset + "_" + u.role
if A.per_spk:  # at most K clips per speaker, distinct videos first
    u = u.sample(frac=1, random_state=0)
    u["vrank"] = u.groupby(["spk", "youtube_id"]).cumcount()
    u = u.sort_values(["spk", "vrank"]).groupby("spk").head(A.per_spk)
T = u[["uid", "lang", "dataset", "cluster", "path"]]
i, k = (int(x) for x in A.shard.split("/"))
T = T.sort_values("uid").iloc[i::k]
done = set(pd.read_csv(A.out).uid) if os.path.exists(A.out) and os.path.getsize(A.out) > 0 else set()
T = T[~T.uid.isin(done)]
print(f"{len(T)} clips to do ({len(done)} done)", flush=True)

from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel  # noqa: E402


class Head(nn.Module):
    def __init__(self, cfg, n):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.final_dropout)
        self.out_proj = nn.Linear(cfg.hidden_size, n)

    def forward(self, x):
        return self.out_proj(torch.tanh(self.dense(self.dropout(x))))


class AgeGender(Wav2Vec2PreTrainedModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.wav2vec2 = Wav2Vec2Model(cfg)
        self.age = Head(cfg, 1)
        self.gender = Head(cfg, 3)
        self.post_init()

    def forward(self, x):
        h = self.wav2vec2(x)[0].mean(1)
        return self.age(h), torch.softmax(self.gender(h), 1)


model = AgeGender.from_pretrained(A.model).eval()


def load(p):
    r = subprocess.run(["ffmpeg", "-v", "error", "-t", str(A.max_s), "-i", p, "-ac", "1", "-ar", "16000",
                        "-f", "f32le", "-"], capture_output=True, timeout=120)
    x = np.frombuffer(r.stdout, np.float32)
    if len(x) < 16000:
        raise ValueError("audio under 1 s")
    return x


def f0_median(x):
    import librosa
    f0, voiced, _ = librosa.pyin(x, fmin=60, fmax=400, sr=16000, frame_length=1024, hop_length=320)
    v = f0[voiced]
    return float(np.median(v)) if len(v) else np.nan


cols = ["uid", "lang", "dataset", "cluster", "p_female", "p_male", "p_child", "age", "f0_med", "dur", "error"]
new = not os.path.exists(A.out) or os.path.getsize(A.out) == 0
with open(A.out, "a") as f:
    if new:
        f.write(",".join(cols) + "\n")
    for n, r in enumerate(T.itertuples()):
        row = dict(uid=r.uid, lang=r.lang, dataset=r.dataset, cluster=r.cluster, error="")
        try:
            x = load(r.path)
            z = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
            with torch.inference_mode():
                age, g = model(torch.from_numpy(z)[None])
            row.update(p_female=float(g[0, 0]), p_male=float(g[0, 1]), p_child=float(g[0, 2]),
                       age=100 * float(age[0, 0]), f0_med=f0_median(x), dur=len(x) / 16000)
        except Exception as e:  # noqa: BLE001
            row["error"] = type(e).__name__ + ":" + str(e).replace(",", ";").replace("\n", " ")[:80]
        f.write(",".join("" if row.get(c) is None else (f"{row[c]:.4f}" if isinstance(row[c], float) else str(row[c]))
                         for c in cols) + "\n")
        if n % 100 == 0:
            f.flush(); print(n, r.uid, row.get("p_female"), row.get("age"), row["error"], flush=True)
print("done", flush=True)
