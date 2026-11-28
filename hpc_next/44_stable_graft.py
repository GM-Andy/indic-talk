"""Weight grafting between the StableSyncNet fine-tunes en-FT and ja-FT (PREREG_SWEEP.md, addendum S6).

Unlike the AV-HuBERT pair, these two share an initialisation (the public stable_syncnet.pt) and
differ only in the language of the fine-tuning data (same steps, same size), so swapping weight
groups between them is a clean language-only causal handle: which part of the network does the
Japanese fine-tune change to move the Japanese gap?
Recipient en-FT (and the reverse, ja-FT). Configs: raw; all (= donor, sanity); the whole visual
tower; the whole audio tower; each down block of each tower alone; each tower's prefix
(blocks 0..k) and suffix (k..end, plus the tower's output layers). Every config is scored on
r100 with the judge rule (40_probe_conv.StableA: lower-half crops, cosine lag curve) on en, ja,
ko clips, with 2 same-language other-speaker swap negatives per clip.
Weight cosines per tensor between the two checkpoints are written first (sanity: shared init).
Output RESULTS/stable_graft_weights.csv, RESULTS/probe_int_stable_graft_<recipient>_0of1.csv.
Env: JUDGE_LIB, EN_CKPT, JA_CKPT, SAMPLE, VERSIONS_DIR, RESULTS, LIMIT, INT_LANGS, RECIPIENTS.
"""
import importlib.util
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_lib as P  # noqa: E402

_s = importlib.util.spec_from_file_location("pc", HERE / "40_probe_conv.py"); C = importlib.util.module_from_spec(_s); _s.loader.exec_module(C)
RES = Path(os.environ.get("RESULTS", ".")); RES.mkdir(parents=True, exist_ok=True)


def load_sd(p):
    sd = torch.load(p, map_location="cpu", weights_only=False)
    for k in ("state_dict", "model", "ema"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]; break
    return {re.sub(r"^(module\.|model\.)", "", k): v for k, v in sd.items() if torch.is_tensor(v)}


def group_of(k):
    m = re.match(r"(visual_encoder|audio_encoder)\.down_blocks\.(\d+)\.", k)
    if m:
        return f"{m.group(1)[0]}B{int(m.group(2)):02d}"
    m = re.match(r"(visual_encoder|audio_encoder)\.", k)
    return f"{m.group(1)[0]}_other" if m else "other"


def main():
    s = P.headline_keep(pd.read_csv(os.environ["SAMPLE"], dtype={"uid": str}))
    s["lang"] = s.group; s["speaker"] = s.group + "_" + s.speaker_id.astype(str)
    s = s[s.lang.isin(os.environ.get("INT_LANGS", "en,ja,ko").split(","))]
    LIMIT = int(os.environ.get("LIMIT", "0"))
    if LIMIT:
        s = s.groupby("group").head(LIMIT)
    s = s.reset_index(drop=True)
    A = C.StableA(); ssn = A.g["ssn"]
    own = ssn.state_dict()
    SD = {"en": load_sd(os.environ["EN_CKPT"]), "ja": load_sd(os.environ["JA_CKPT"])}
    for k in SD:
        miss = [n for n in own if n not in SD[k]]
        print(f"{k}: {len(SD[k])} tensors, {len(miss)} of the model's keys missing", miss[:5], flush=True)
    rows = []
    for n in own:
        if n in SD["en"] and n in SD["ja"] and SD["en"][n].numel() > 1:
            a, b = SD["en"][n].float().flatten(), SD["ja"][n].float().flatten()
            rows.append(dict(param=n, group=group_of(n), cos=float(F.cosine_similarity(a, b, 0)),
                             rel_diff=float((a - b).norm() / (a.norm() + 1e-12))))
    W = pd.DataFrame(rows); W.to_csv(RES / "stable_graft_weights.csv", index=False)
    print(W.groupby("group")[["cos", "rel_diff"]].median().round(4).to_string(), flush=True)
    groups = sorted(W.group.unique())
    vb = [g for g in groups if g.startswith("vB")]; ab = [g for g in groups if g.startswith("aB")]
    cfg = {"raw": [], "all": groups, "visual": vb + ["v_other"], "audio": ab + ["a_other"]}
    cfg.update({f"one_{g}": [g] for g in vb + ab})
    for t, bl in (("v", vb), ("a", ab)):
        cfg.update({f"prefix_{b}": bl[:i + 1] for i, b in enumerate(bl)})
        cfg.update({f"suffix_{b}": bl[i:] + [f"{t}_other"] for i, b in enumerate(bl)})
    tower = {c: ("none" if not g else "both" if any(x[0] == "v" for x in g) and any(x[0] == "a" for x in g)
                 else "v" if g[0][0] == "v" else "a") for c, g in cfg.items()}
    rng = np.random.default_rng(0); partners = {}
    for _, r in s.iterrows():
        cand = s[(s.lang == r.lang) & (s.speaker != r.speaker)].uid.values
        partners[r.uid] = list(rng.choice(cand, size=min(2, len(cand)), replace=False))
    dt = next(iter(own.values())).dtype
    for rec in os.environ.get("RECIPIENTS", "en,ja").split(","):
        donor = "ja" if rec == "en" else "en"

        def load(gs):
            ssn.load_state_dict({n: (SD[donor][n] if group_of(n) in gs else SD[rec][n]).to(dt) for n in own}, strict=False)
        # recipient raw embeddings, cached once
        load([]); VE, AE, NF = {}, {}, {}
        for u in s.uid:
            fr, w = C.load_clip(u, "r100")
            if fr is None:
                continue
            VE[u], AE[u], NF[u] = A.video(fr).half(), A.audio(w, len(fr)).half(), len(fr)
        uids = [u for u in s.uid if u in VE]
        out = []
        for cname, gs in cfg.items():
            load(gs); t = tower[cname]
            ve, ae = dict(VE), dict(AE)
            if t in ("a", "both"):
                ae = {u: A.audio(C.wavfile.read(str(C.VDIR / u / "r100.wav"))[1], NF[u]).half() for u in uids}
            if t in ("v", "both"):
                ve = {u: A.video(C.load_clip(u, "r100")[0]).half() for u in uids}
            for u in uids:
                out.append(dict(uid=u, cond="raw" if cname == "raw" else f"graft|{cname}",
                                pos=A.score(ve[u].float(), ae[u].float()),
                                **{f"neg{i}": A.score(ve[u].float(), ae[j].float()) for i, j in enumerate(partners[u]) if j in ae}))
            print(rec, cname, t, "done", flush=True)
        pd.DataFrame(out).to_csv(RES / f"probe_int_stable_graft_{rec}_0of1.csv", index=False)


if __name__ == "__main__":
    main()
