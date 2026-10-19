"""Phase B1: the Hinglish natural experiment.

Inside one code-switched clip, the same face, camera, microphone and lighting produce both English
(Latin-script) and Hindi (Devanagari) words. If SyncNet is less confident on Hindi speech itself,
windows dominated by Hindi words should score lower than windows dominated by English words in the
same clip. Everything except the language cancels out in the within-clip difference.

Per clip: mean SyncNet confidence and offset accuracy for English-word windows and Hindi-word windows
(fixed width, so window length cannot explain a difference). Then a speaker-bootstrap CI on the
paired difference (Hindi minus English).
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lipaudit import offsets, stats  # noqa: E402

FPS = 25


def frame_labels(words, n_frames):
    """Per video frame: 1 = Devanagari word, 2 = Latin word, 0 = silence or other."""
    lab = np.zeros(n_frames, np.int8)
    for w in words:
        code = {"deva": 1, "latin": 2}.get(w["script"], 0)
        if code:
            lab[int(w["start"] * FPS):int(np.ceil(w["end"] * FPS))] = code
    return lab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--words", required=True, help="JSONL from transcribe_words.py")
    p.add_argument("--emb", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=13, help="window in embeddings (13 = about 0.5 s)")
    p.add_argument("--purity", type=float, default=0.8, help="share of speech frames that must be one script")
    p.add_argument("--min-each", type=int, default=2, help="clip needs this many windows of each script")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows, per_clip = [], {}
    for line in open(args.words):
        t = json.loads(line)
        f = os.path.join(args.emb, t["clip_id"] + ".npz")
        if not os.path.exists(f) or t["n_deva"] == 0 or t["n_latin"] == 0:
            continue
        z = np.load(f)
        v, a = z["v"].astype(np.float32), z["a"].astype(np.float32)
        d_native = -int(z["offset"])
        lab = frame_labels(t["words"], int(z["n_frames"]))
        w = args.width
        got = defaultdict(list)
        for s in range(0, min(len(v), len(a)) - w + 1, max(1, w // 2)):
            seg = lab[s:s + w + 4]
            speech = seg[seg > 0]
            if len(speech) < 0.6 * len(seg):
                continue
            share_deva = float((speech == 1).mean())
            script = "hindi" if share_deva >= args.purity else "english" if share_deva <= 1 - args.purity else None
            if script is None:
                continue
            curve = offsets.lag_curve(v, a, s, w, s + d_native, 15)
            if curve is None:
                continue
            pred, conf, margin = offsets.curve_stats(curve, 15)
            got[script].append((conf, int(abs(pred) <= 1)))
            rows.append({"clip_id": t["clip_id"], "speaker": t["speaker"], "script": script, "start": s,
                         "conf": conf, "correct": int(abs(pred) <= 1), "margin": margin})
        if len(got["hindi"]) >= args.min_each and len(got["english"]) >= args.min_each:
            per_clip[t["clip_id"]] = {
                "speaker": t["speaker"], "cmi": t["cmi"],
                "n_hi": len(got["hindi"]), "n_en": len(got["english"]),
                "conf_hi": float(np.mean([c for c, _ in got["hindi"]])),
                "conf_en": float(np.mean([c for c, _ in got["english"]])),
                "acc_hi": float(np.mean([k for _, k in got["hindi"]])),
                "acc_en": float(np.mean([k for _, k in got["english"]])),
            }

    json.dump(rows, open(os.path.join(args.out, "codeswitch_windows.json"), "w"))
    summary = {"n_clips": len(per_clip), "n_speakers": len({c["speaker"] for c in per_clip.values()}),
               "width": args.width, "purity": args.purity}
    if per_clip:
        cl = list(per_clip.values())
        spk = [c["speaker"] for c in cl]
        for key in ("conf", "acc"):
            diff = [c[f"{key}_hi"] - c[f"{key}_en"] for c in cl]
            m, ci, _ = stats.boot_mean(diff, spk, rng)
            summary[f"{key}_hindi_minus_english"] = {"mean": m, "ci": ci}
            summary[f"{key}_hindi"] = float(np.mean([c[f"{key}_hi"] for c in cl]))
            summary[f"{key}_english"] = float(np.mean([c[f"{key}_en"] for c in cl]))
    json.dump({"summary": summary, "clips": per_clip}, open(os.path.join(args.out, "codeswitch_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
