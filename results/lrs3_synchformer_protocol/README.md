# LRS3, Synchformer's own offset protocol (exploratory, 3 Dec 2026)

Code: `scripts/lrs3_sf_protocol.py`. Clips: Synchformer's `data/lrs3_test.txt` with its fixed offsets
(21 classes, -2 to +2 s, 4.8 s crop). The mirror holds 3,821 of the 5,966 test clips (312 videos), so this is a
64% subset. Nothing was trained or tuned on LRS3.

| Model | Exact | Within one class |
|---|---|---|
| Released Synchformer, LRS3 checkpoint | 58.86 | 99.69 |
| Released Synchformer, AudioSet checkpoint | 95.08 | 99.95 |
| BiEncoder-1D (ArticSync head, multilingual encoders) | 99.78 +- 0.02 | 99.89 |
| BiEncoder-1D-AllEN (English-only encoders) | 99.79 +- 0.00 | 99.88 |
| PhaseSync-HT | 99.84 +- 0.03 | 99.91 |

Heads: mean +- sd over seeds 0-2 (per-seed file alongside). Released Synchformer: one deterministic run.

Caveats before any claim:
1. Reproduction check failed for the LRS3 checkpoint: 58.9 exact here vs 86.6 published. Error breakdown
   (`hpcq/login/lrs3sf_diff.sh`): 2,249 exact, 1,560 exactly one class late (+0.2 s), almost nothing else, and the
   same share at every true offset. So the checkpoint carries a constant offset of about +0.1 s on these copies.
   The AudioSet checkpoint, never trained on LRS3, shows no such shift (95.1 exact). Most likely the LRS3
   checkpoint learned a fixed audio-video delay of the authors' own re-encoded LRS3 videos, which the official
   mp4s do not have. Not established; until it is, no claim is made against the LRS3 checkpoint.
2. Task form differs: Synchformer classifies one pair into 21 classes; a head scores 21 candidate pairs and
   picks the best. Heads also read audio features encoded over the whole clip and then re-indexed, not
   re-encoded from shifted audio.
3. Near-ceiling accuracy for every head means this protocol does not separate heads; the 0.2 s grid is coarse.
