"""Pick a head's learning rate by Split-A validation loss, then train further seeds at it.

Reads best_val from <arm><tag>_s0.pt for each candidate tag, copies the winner to the plain arm name
(<arm>_s<k>.pt for every seed already trained at that rate, and the +LO scoring variant), writes <arm>_lr_choice.json, and
trains the requested seeds under the plain name. Nothing here reads dev or test scores.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("WORK", "work"))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--lrs", required=True, help="comma-separated candidates; checkpoint tag is -lr<value>")
    ap.add_argument("--seeds", default="", help="seeds to train at the chosen rate (empty: only select)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--redo", action="store_true", help="the grid was extended: if the choice changed, replace the plain-name checkpoints")
    args = ap.parse_args()

    ck = Path(args.work) / "articsync_v3/checkpoints"
    vals = {}
    for lr in args.lrs.split(","):
        p = ck / f"{args.arm}-lr{lr}_s0.pt"
        if p.exists():
            vals[lr] = float(torch.load(p, map_location="cpu")["best_val"])
    if not vals:
        sys.exit(f"no candidate checkpoints for {args.arm}")
    best = min(vals, key=vals.get)
    print(f"[{args.arm}] validation loss by lr: {vals} -> {best}", flush=True)
    choice_p = ck / f"{args.arm}_lr_choice.json"
    if args.redo and choice_p.exists() and json.loads(choice_p.read_text())["lr"] != best:
        for a in (args.arm, args.arm + "+LO"):
            for sd in (0, 1, 2):
                (ck / f"{a}_s{sd}.pt").unlink(missing_ok=True)
        print(f"[{args.arm}] choice changed: old plain-name checkpoints removed", flush=True)
    choice_p.write_text(json.dumps({"arm": args.arm, "val_loss": vals, "lr": best}))
    pairs = [(f"{a}-lr{best}_s{sd}.pt", f"{a}_s{sd}.pt") for a in (args.arm, args.arm + "+LO") for sd in (0, 1, 2)]
    for src, dst in pairs:  # every seed already trained at the chosen rate keeps its weights
        if (ck / src).exists() and not (ck / dst).exists():
            shutil.copyfile(ck / src, ck / f"{dst}.tmp")
            os.replace(ck / f"{dst}.tmp", ck / dst)
    if args.seeds:
        cmd = [sys.executable, "-u", str(ROOT / "scripts/train_sfhead.py"), "--work", args.work, "--arm", args.arm,
               "--seeds", args.seeds, "--lr", best, "--steps", str(args.steps)]
        sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
