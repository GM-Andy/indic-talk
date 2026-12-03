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
1. Reproduction check failed for the LRS3 checkpoint: 58.9 exact here vs 86.6 published, while within-one-class
   is 99.7. Most errors are one class off, which points to a convention mismatch (crop, frame rounding or clip
   copies), not a weak model. Until this is resolved, no comparison against that checkpoint is valid.
2. Task form differs: Synchformer classifies one pair into 21 classes; a head scores 21 candidate pairs and
   picks the best. Heads also read audio features encoded over the whole clip and then re-indexed, not
   re-encoded from shifted audio.
3. Near-ceiling accuracy for every head means this protocol does not separate heads; the 0.2 s grid is coarse.
