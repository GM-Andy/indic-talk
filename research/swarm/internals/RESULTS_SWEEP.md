# Internals sweep: results so far (exploratory, 27 Nov 2026, 23:15 UTC)

Prereg: `PREREG_SWEEP.md`. Gap = (English mean minus Japanese mean) / English SD, 577-clip TalkVid set, speaker bootstrap. Everything here is exploratory.

## AV-HuBERT, English vs Japanese checkpoint, layer by layer (sw-int-avhprobe, CPU, on bk-int-avh states)
| layer | ja gap, English model | ja gap, Japanese model | CKA between models (video) |
|---|---|---|---|
| 0 (encoder input) | 1.51 | 0.73 | 0.67 |
| 4 | 1.56 | 0.44 | 0.62 |
| 8 | 1.83 | -0.12 | 0.56 |
| 12 (last, the judge) | 1.92 | -1.04 | 0.36 |
- About 80% of the English model's final gap is already present at the encoder input, which is the front-end output. Its transformer adds about 0.4 SD on top.
- The Japanese model starts with half the gap and its transformer steadily reverses it.
- So the two checkpoints differ already in their front-ends and keep diverging with depth.
- Language is linearly decodable everywhere in both models (AUC 0.86 to 1.00), so "the model knows the language" is not the difference. What differs is how the lag score depends on it.
- Lip speed is decodable from the video stream (R^2 0.79 at the input, falling to 0.41 at the last layer). The English model encodes it slightly better than the Japanese one (0.79 vs 0.65 within English at the input).
- Weight grafting was skipped by its own gate: the two checkpoints share no initialisation (median layer weight cosine 0.001). Replacement test: front-end stitching (S5), queued.

## Synchformer (sw-int-synch, both checkpoints, residual stream, 577 clips)
Caveat (28 Nov 00:47 UTC, from the D2 thread): the +0.2 s zero point is an old-pipeline artefact; the validated acceptance score is max(p0, p+0.2 s), which has swap AUC 0.94 to 0.99 and shows en-ja 0.44 SD on MultiTalk. Every Synchformer number below uses mzp and is superseded by the rerun with that score (task sw-int-synch-pmax).
- On the zero-point margin (mzp) there is no Japanese gap to explain: LRS3 checkpoint 0.07 SD, AudioSet checkpoint -0.36 SD (Japanese higher). Swap AUC on mzp is weak (AudioSet: en 0.60, ja 0.83), so mzp is a poor acceptance score anyway.
- Inside, the judge does carry the information:
  - Visual tokens at the input encode lip speed within English (R^2 0.43 to 0.46).
  - Audio tokens encode language (en vs ja AUC 0.92 to 0.98).
- Along the judge's own speaking-rate axis (fit from r132 minus r076 on English, half A), Japanese projects like English slowed to:
  - LRS3 checkpoint: 0.76x (visual input) and 0.82x (block 1);
  - AudioSet checkpoint: 0.78x (visual input) and about 0.66x (block 2).
- The language direction points along "slower" at the visual input: cos(rate, lang) is -0.65 (LRS3) and -0.46 (AudioSet).
- So the judge represents Japanese as slow, but its output layer does not turn that into a penalty.
- Interventions (AudioSet checkpoint):
  - Erasing or steering along the language direction at the audio input moves the margin by about 45% of the (reversed) gap. It also cuts Japanese swap AUC from 0.83 to 0.71, so this is lost information, not removed bias.
  - Rate-direction edits move it by -3% to 18%. Matched random controls move it -14% to 11%.
  - None of these passes the prereg specificity rule.
- Edits after block 3 do nothing by construction (the offset head reads only the OFF token).

## Still running (as of 23:15 UTC)
SyncNet v2 and StableSyncNet full runs (probes, directions, erase and steer with matched controls), Wav2Lip (requeued after a scoring-call fix), AV-HuBERT front-end stitching (S5).
