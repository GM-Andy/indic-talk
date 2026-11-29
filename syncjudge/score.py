"""Score LagJudge runs and zero-shot AV-HuBERT baselines on the FactorSync dev pairs from cached features.

Pairs per clip and dose (identical to factorsync/eval_harness.py): pos, own audio shifted -5, -3, +3, +5
frames, 20 same-language cross-speaker swap donors (manifest column donors). Output: one CSV per judge
in factorsync/eval_harness.COLS format, so factorsync.analyse and syncjudge.analyse read them unchanged.
Zero-shot judges use the eval_harness AV-HuBERT rule exactly (1 - cos lag sweep over a fixed t range,
curve_to_metrics): avhz_<enc>_L<k>, k indexes the stored layers (3, 6, 9, last); avhz_en_L3 is stock
AV-HuBERT English and must reproduce eval_harness avh_base_en up to the 300-frame cap.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorsync.common import assert_no_split_b, curve_to_metrics  # noqa: E402
from factorsync.eval_harness import COLS, HARD_SHIFTS, _curve_loc2, _fmt  # noqa: E402
from syncjudge.model import M, LagJudge, scores  # noqa: E402

LAY_NAMES = ("L0", "L1", "L2", "L3")


def load_clip(d, encs, conds):
    meta = json.loads((d / "meta.json").read_text())
    v = {c: np.stack([np.load(d / f"v_{e}_{c}.npy") for e in encs]) for c in conds if (d / f"v_{encs[0]}_{c}.npy").exists()}
    a = {sh: np.stack([np.load(d / f"a_{e}_{sh}.npy") for e in encs]) for sh in (0,) + tuple(HARD_SHIFTS)}
    return meta, v, a


_IDX = {}


def zs_metrics(v, a):
    """1 - cos lag sweep over a fixed t range (eval_harness rule), one gather instead of 31 loops."""
    n = min(len(v), len(a))
    if n - 2 * M < 8:
        return None
    if n not in _IDX:
        t = torch.arange(M, n - M)
        _IDX[n] = (t, t[:, None] + torch.arange(-M, M + 1)[None])
    t, idx = _IDX[n]
    dm = 1 - torch.einsum("td,tld->tl", v[t], a[idx])
    m = curve_to_metrics(dm.float(), vshift=M)
    m["conf_loc2"] = _curve_loc2(dm.float(), vshift=M)
    return m


def dcos(x):
    x = x - x.mean(0, keepdim=True)
    return F.normalize(x, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--feat_dir", required=True); ap.add_argument("--runs", default="", help="comma list of run dirs with model.pt")
    ap.add_argument("--conds", default="v_null,v_fps8,v_crf34,v_crf40,v_occ75,v_occfh50")
    ap.add_argument("--zeroshot", type=int, default=1); ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(a.manifest, dtype=str)
    assert_no_split_b(df.speaker_id.tolist(), a.dataset)
    conds = [c for c in a.conds.split(",") if c]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    models = []
    for rd in [Path(x) for x in a.runs.split(",") if x]:
        ck = torch.load(rd / "model.pt", map_location="cpu", weights_only=False)
        m = LagJudge(**ck["cfg"]).to(dev).eval(); m.load_state_dict(ck["state"])
        models.append((f"lagj_{rd.name}", m, ck["encs"]))

    clips = {}
    for r in df.itertuples():
        d = Path(a.feat_dir) / r.uid
        if (d / "meta.json").exists():
            clips[r.uid] = load_clip(d, ("en", "ja"), conds)
    print(f"{a.dataset}: features for {len(clips)}/{len(df)} clips", flush=True)
    meta_rows = [dict(uid=u, lip_speed=c[0]["lip_speed"], T=c[0]["T"].get("v_null", np.nan)) for u, c in clips.items()]
    pd.DataFrame(meta_rows).to_csv(out / f"clipmeta_{a.dataset}.csv", index=False)

    writers, files = {}, []

    def writer(name):
        if name not in writers:
            f = open(out / f"{name}_{a.dataset}.csv", "w", newline="", buffering=1 << 16); files.append(f)
            writers[name] = csv.writer(f); writers[name].writerow(COLS)
        return writers[name]

    def pairs_of(r, v_cond_len):
        p = [("pos", r.uid, 0, 0)] + [(f"shift_{sh}", r.uid, sh, sh) for sh in HARD_SHIFTS]
        p += [("swap", dn, 0, 0) for dn in str(r.donors).split(";") if dn in clips]
        return p

    with torch.no_grad():
        for i, r in enumerate(df.itertuples()):
            if r.uid not in clips:
                continue
            meta, V, A = clips[r.uid]
            for cond, vv in V.items():
                base = [r.uid, r.lang, r.speaker_id, r.calib, a.dataset, cond]
                prs = pairs_of(r, vv.shape[2])
                # zero-shot AV-HuBERT, per encoder and stored layer, plus delta-cos on the last layer
                if a.zeroshot:
                    for ei, enc in enumerate(("en", "ja")):
                        for li, ln in enumerate(LAY_NAMES):
                            vt = F.normalize(torch.from_numpy(vv[ei, li]).float(), dim=-1)
                            for lbl, au, sh, key in prs:
                                at = F.normalize(torch.from_numpy(clips[au][2][key][ei, li]).float(), dim=-1)
                                mm = zs_metrics(vt, at)
                                if mm is None:
                                    continue
                                writer(f"avhz_{enc}_{ln}").writerow(base + [lbl, au, sh, f"avhz_{enc}_{ln}", _fmt(mm["conf"]), _fmt(mm["conf_local"]),
                                                                   _fmt(mm["conf_loc2"]), mm["pred_offset"], _fmt(mm["coherence"]), "", "", _fmt(mm["dist0"])])
                        vt = dcos(torch.from_numpy(vv[ei, 3]).float())
                        for lbl, au, sh, key in prs:
                            mm = zs_metrics(vt, dcos(torch.from_numpy(clips[au][2][key][ei, 3]).float()))
                            if mm is None:
                                continue
                            writer(f"avhz_{enc}_dcos").writerow(base + [lbl, au, sh, f"avhz_{enc}_dcos", _fmt(mm["conf"]), _fmt(mm["conf_local"]),
                                                               _fmt(mm["conf_loc2"]), mm["pred_offset"], _fmt(mm["coherence"]), "", "", _fmt(mm["dist0"])])
                # trained heads: embed video once per dose and each audio once, then score pairs grouped by length
                for name, model, encs in models:
                    ei = [("en", "ja").index(e) for e in encs]
                    ve = model.sv(torch.from_numpy(vv[ei]).float()[None].to(dev))[0]
                    groups = {}
                    for lbl, au, sh, key in prs:
                        aa = clips[au][2][key][ei]
                        n = min(ve.shape[0], aa.shape[2])
                        if n - 2 * M < 8:
                            continue
                        groups.setdefault(n, []).append((lbl, au, sh, aa[:, :, :n]))
                    for n, g in groups.items():
                        ae = model.sa(torch.from_numpy(np.stack([x[3] for x in g])).float().to(dev))[:, :n]
                        lg, _ = model.logits_from(ve[None, :n].expand(len(g), -1, -1), ae)
                        sc = {k: v.cpu().numpy() for k, v in scores(lg).items()}
                        w = writer(name)
                        for j, (lbl, au, sh, _) in enumerate(g):
                            w.writerow(base + [lbl, au, sh, name, _fmt(sc["conf"][j]), _fmt(sc["conf_local"][j]), _fmt(sc["conf_loc2"][j]),
                                               int(sc["pred_offset"][j]), "", _fmt(sc["p_sync"][j]), "", _fmt(sc["l0"][j])])
            if i % 50 == 0:
                print(f"[{a.dataset}] scored {i}/{len(df)}", flush=True)
    for f in files:
        f.close()
    print("DONE_SCORE", flush=True)


if __name__ == "__main__":
    main()
