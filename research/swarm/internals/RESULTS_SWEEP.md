# Internals sweep: results so far (exploratory, 28 Nov 2026)

Prereg: `PREREG_SWEEP.md` (S1 to S7). Gap = (English mean minus Japanese mean) / English SD, 577-clip TalkVid set, speaker-clustered bootstrap, 95% CIs. "Share" = fraction of the raw gap an edit removes. Everything here is exploratory.

## Headline so far
- In two judges with very different architectures, the English-vs-Japanese penalty is already present where the video enters the model, before any audio-video fusion.
  - AV-HuBERT: about 80% of the final gap is at the encoder input.
  - Synchformer (AudioSet checkpoint): erasing one ja-minus-en direction on the visual input tokens removes most of the gap with no loss of sync discrimination.
- Open question for both: is that input direction lip motion, or per-clip appearance or recording domain? S5b and S7 test this (queued 28 Nov).

## AV-HuBERT, English vs Japanese checkpoint, layer by layer (sw-int-avhprobe)
| layer | ja gap, English model | ja gap, Japanese model | CKA between models (video) |
|---|---|---|---|
| 0 (encoder input) | 1.51 | 0.73 | 0.67 |
| 4 | 1.56 | 0.44 | 0.62 |
| 8 | 1.83 | -0.12 | 0.56 |
| 12 (last, the judge) | 1.92 | -1.04 | 0.36 |
- Language is linearly decodable at every layer in both models (AUC 0.86 to 1.00). Lip speed is decodable from the video stream (R^2 0.79 at the input, 0.41 at the last layer).
- The checkpoints share no initialisation (median layer weight cosine 0.001), so the swap compares two independent trainings: training distribution (language plus domain), not language alone.

## AV-HuBERT front-end stitching (S5, sw-int-stitch, clips outside the fit set)
| condition | gap | share removed | swap AUC en / ja |
|---|---|---|---|
| English model, raw | 1.91 | | 0.998 / 0.982 |
| self stitch (control) | same as raw | 0% | same |
| Japanese visual front end into English model | 1.13 | 41% [36, 46] | 0.998 / 0.982 |
| Japanese audio front end | unchanged | about 0% | unchanged |
| random front end (floor) | | | 0.5 |
| Japanese model, raw | -1.07 | | |
| English visual front end into Japanese model | -0.50 | 53% [29, 86] | |
- The English model's rejection rate on Japanese falls from 95% to 83% with the Japanese visual front end.
- The audio front end is linear, so even a random one is stitched almost perfectly (R^2 0.9995). Audio front ends cannot carry the gap.
- Prereg reading: mixed. The visual front end carries about 41%, under the 50% threshold but above the 25% "transformer only" threshold.
- Caveat: the donor visual stitch fits only held-out English R^2 0.34 to 0.38. Part of the 41% may be information loss. S5b (self stitch degraded to the same R^2) is queued as `sw-int-stitch-s5b`.

## Synchformer, validated score pmax = logit max(p0, p+0.2 s) (sw-int-synch-pmax)
The earlier mzp run is superseded (the +0.2 s zero point was an old-pipeline artefact; D2 thread).
- The gap exists on pmax:
  - LRS3 checkpoint: 0.49 SD [0.21, 0.85], Japanese rejection 24%.
  - AudioSet checkpoint: 0.37 SD [0.11, 0.68].
  - Swap AUC 0.97 to 0.99 in both.
- AudioSet checkpoint, interventions:
  - All clips: erasing the ja-minus-en mean direction at the visual input (L0) removes 92% of the gap. Margin over the best rank-matched control is 0.76 [0.36, 2.8], so it passes the S1 rule.
  - Held-out speaker half B only (gap 0.55): the same erase removes 60% [25, 228].
    - Rank-matched controls at visual L0 remove: random 0%, top English PC 2%, rate direction 17%.
    - The same direction at the audio input (L0, L1) removes 47 to 48%.
    - Japanese swap AUC stays 0.983 throughout, so the erase is not removing sync information.
  - Steering Japanese clips along the lang direction at visual L0 removes 85%. Random steering at the same norm removes -18% to 9%.
- LRS3 checkpoint: no edit removes the gap specifically.
- Caveat: "lang" is a group-mean direction (mean ja minus mean en). On visual tokens it may encode face appearance, framing or recording domain rather than lip motion. S7 splits each erase into its clip-static and within-clip dynamic part, and tests transfer to ko, zh and hi (`sw-int-synch-pmax2`).

## Wav2Lip expert (sw-int-w2l)
- Raw gap 0.23. Swap AUC is weak (0.66 en, 0.61 ja), so Wav2Lip is a poor acceptance judge on this set. No edit is specific.

## Still running or queued (28 Nov)
- SyncNet v2 and StableSyncNet full sweeps (`sw-int-syncnet`, `sw-int-stable`).
- StableSyncNet en-FT vs ja-FT weight grafting, seeds 42 and 43 (S6, `sw-int-sgraft-*`).
- S5b matched-fidelity stitch control, S7 Synchformer follow-up.
