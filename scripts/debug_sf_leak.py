"""Debug: can an offset-classification head find the audio shift without matching lips to audio?

Why: the Synchformer-style heads trained on our features reject ~96% of in-sync clips at 1% wrong-speaker
acceptance, and on vb2_dev they predict offset 0 for wrong-speaker audio as often as for in-sync audio
(scripts/debug_sf_scores.py). Hypothesis: the offset is readable from the audio features alone.
  - shift-then-encode arms (wshift): shifted audio is a zero-padded waveform (shift_audio_f32) re-encoded by
    MMS, whose transformer sees the whole clip, so every frame can carry how much silence was added.
  - slicing arms: audio and video windows are cut from features of the full clip, which may carry absolute
    position, so the head can match positions instead of content.
Test, on Split-A val clips (never trained on), same windows as training:
  A  own video + own audio shifted by k      (the training task)            -> argmax should be k
  B  OTHER speaker's video + own audio shifted by k (no lip-audio match)    -> chance (~1/31) if no leak
  C  OTHER speaker's video + own unshifted audio                            -> no reason to say 0 if no leak
  D  zero video + own audio shifted by k                                    -> chance if no leak
Reports, per condition, the share of windows with argmax within 1 frame of k (exact-k share too).
argv: WORK, checkpoint path [checkpoint path ...].
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import train_sfhead as TS
from articsync.sfhead import MAX_LAG

W = Path(sys.argv[1])
torch.set_num_threads(8)
M, WIN = MAX_LAG, TS.WIN
N_WIN = 600  # windows per condition


def windows(cfg, pool, rng):
    """Yield (v_own, v_other, a_shift, a0, k) windows from val clips: other = a clip of another speaker-clip of the
    same language. Shifted audio follows the arm's own training construction."""
    out = []
    langs = [lg for lg in pool if len(pool[lg]) >= 2]
    while len(out) < N_WIN:
        lg = langs[rng.integers(len(langs))]
        i, j = rng.choice(len(pool[lg]), size=2, replace=False)
        c, d = pool[lg][i], pool[lg][j]
        if "n" in c:  # window bank (independently encoded windows): any window of the other clip
            k = int(rng.choice([x for x in c["a"] if x != 0]))
            w, w2 = int(rng.integers(c["n"])), int(rng.integers(d["n"]))
            out.append((c["v_clean"][w], d["v_clean"][w2], c["a"][k][w], c["a"][0][w], k))
            continue
        T = min(c["T"], d["T"])
        if c["sh"]:
            ks = [x for x in c["sh"]]
            k = int(rng.choice(ks))
            e = M if T - WIN - 2 * M >= 0 else 0
            if T - WIN - e < e:
                continue
            s = int(rng.integers(e, T - WIN - e + 1))
            a_k, a0 = c["sh"][k][s:s + WIN], c["a"][s:s + WIN]
        else:
            kmax = min(M, T - WIN)
            if kmax < 3:
                continue
            k = int(rng.choice([x for x in range(-kmax, kmax + 1) if x != 0]))
            s = int(rng.integers(max(0, k), T - WIN + min(0, k) + 1))
            a_k, a0 = c["a"][s - k:s - k + WIN], c["a"][s:s + WIN]
        out.append((c["v_clean"][s:s + WIN], d["v_clean"][s:s + WIN], a_k, a0, k))
    return out


@torch.no_grad()
def argmax_lag(head, v, a):
    lg = head(torch.from_numpy(np.stack(v)).float(), torch.from_numpy(np.stack(a)).float()).float()
    return (lg[:, : 2 * M + 1].argmax(-1) - M).numpy()


for ckp in map(Path, sys.argv[2:]):
    if not ckp.exists():
        print(f"\n{ckp.name}: missing", flush=True)
        continue
    ck = torch.load(ckp, map_location="cpu")
    cfg = ck["cfg"]
    head = TS.build_head(cfg)
    head.load_state_dict(ck["state"])
    head.eval()
    pools = (TS.load_pools_win(W, cfg["winenc"]) if cfg.get("winenc")
             else TS.load_pools(W, cfg["lips"], cfg["speech"], cfg.get("feats", "native"), cfg.get("wshift", False)))
    ws = windows(cfg, pools["val"], np.random.default_rng(0))
    vo, vx, ak, a0, k = (list(x) for x in zip(*ws))
    k = np.array(k)
    zeros = [np.zeros_like(x) for x in vo]
    res = {
        "A own video, shifted audio": (argmax_lag(head, vo, ak), k),
        "B other video, shifted audio": (argmax_lag(head, vx, ak), k),
        "C other video, unshifted audio": (argmax_lag(head, vx, a0), np.zeros_like(k)),
        "D zero video, shifted audio": (argmax_lag(head, zeros, ak), k),
    }
    print(f"\n{ckp.name}  arm={ck.get('arm')}  feats={cfg.get('feats', 'native')} wshift={cfg.get('wshift', False)} "
          f"obj={cfg.get('obj', 'native')}  windows={len(k)}  chance(|d|<=1)~{3 / (2 * M + 1):.2f}", flush=True)
    for name, (pred, tgt) in res.items():
        print(f"  {name:34s} argmax within 1 of target {np.mean(np.abs(pred - tgt) <= 1):.2f}  exact {np.mean(pred == tgt):.2f}"
              f"  argmax==0 {np.mean(pred == 0):.2f}", flush=True)
