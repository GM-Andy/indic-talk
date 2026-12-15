"""Per-window best lags of a frozen pilot judge on pilot dev clips (ArticSync relfix/DESIGN.md, rank-based accept rule).

For every eval clip and candidate (aligned, shifted by -5/-3/+3/+5, up to 4 same-speaker other clips, own rotation),
cuts the clip into windows of WIN frames every WIN/2 frames and writes the lag in -M..M with the highest mean cosine
in each window, and that window's peak minus median cosine, plus the whole-clip mean cosine at each lag (curve).
Offline scripts turn these into accept rules (window agreement, peak-to-sidelobe ratio).
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dmhead"))
from dmhead import M, embed_clip  # noqa: E402
from tfjudge import build  # noqa: E402


@torch.no_grad()
def window_lags(ev, ea_src, shift, roll, win):
    if roll:
        ea_src = torch.roll(ea_src, roll, 0)
    n = min(len(ev), len(ea_src))
    lo, hi = M + max(0, -shift), n - M - max(0, shift)
    if hi - lo < win:
        return None
    evn = F.normalize(ev[lo:hi].float(), dim=-1)
    ean = F.normalize(ea_src.float(), dim=-1)
    t = torch.arange(lo, hi, device=ev.device)
    c = torch.stack([(evn * ean[t + shift + k]).sum(1) for k in range(-M, M + 1)], 1)
    out = []
    for s in range(0, hi - lo - win + 1, win // 2):
        curve = c[s:s + win].mean(0)
        out.append((int(curve.argmax()) - M, float(curve.max() - curve.median())))
    return out, c.mean(0).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--utts", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--eval_utts", required=True, help="pilot dev, or wave 2 only for a committed preregistration (relfix/PREREG_DOSE.md)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wins", default="16")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    ck = torch.load(os.path.join(a.judge, "model.pt"), map_location=dev, weights_only=False)
    judge = build(ck["args"].get("arch", "syncnet"), ck["args"].get("head", "w2l")).to(dev)
    sd = ck["model"]
    sd.setdefault("log_s", judge.log_s.data)
    sd.setdefault("b", judge.b.data)
    judge.load_state_dict(sd)
    judge.eval()
    meta = {r["uid"]: r for f in a.utts.split(",") for r in csv.DictReader(open(f))}
    E = {}
    for r in csv.DictReader(open(a.eval_utts)):
        p = os.path.join(a.crops, f"{r['uid']}.npz")
        if r.get("role") == "eval" and os.path.exists(p):
            z = np.load(p)
            e = embed_clip(judge, z["frames"], z["mel"], dev)
            if e is not None:
                E[r["uid"]] = e
    by_spk = {}
    for u in E:
        by_spk.setdefault(meta[u]["spk"], []).append(u)
    with open(os.path.join(a.out, "winlags.csv"), "w", newline="", buffering=1 << 16) as f:
        w = csv.writer(f)
        w.writerow(["uid", "spk", "lang", "cand", "shift", "win", "lags", "peaks", "curve"])
        for u, (ev, ea) in E.items():
            r = meta[u]
            cands = [("sync", ea, s, 0) for s in (0, -5, -3, 3, 5)]
            cands += [("ss", E[o][1], 0, 0) for o in sorted(o for o in by_spk[r["spk"]] if o != u)[:4]]
            cands += [("self", ea, 0, len(ev) // 2)]
            for win in map(int, a.wins.split(",")):
                for c, src, s, rl in cands:
                    res = window_lags(ev, src, s, rl, win)
                    if res and res[0]:
                        wins, curve = res
                        w.writerow([u, r["spk"], r["lang"], c, s, win, " ".join(str(x[0]) for x in wins),
                                    " ".join(f"{x[1]:.3f}" for x in wins), " ".join(f"{x:.4f}" for x in curve)])
    print("WINLAGS_DONE", len(E), flush=True)


if __name__ == "__main__":
    main()
