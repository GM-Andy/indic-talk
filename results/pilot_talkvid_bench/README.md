# Pilot: SyncNet on real TalkVid-Bench clips

Run 19 Oct 2026 in the cloud session on CPU (code at commit `7d6b4f5`). Data: TalkVid-Bench language split, 195 real clips of about 5 s, 15 languages, 10 to 15 clips each (12 Hindi from 12 speakers, 15 English from 14 speakers). TalkVid used no SyncNet filter. All 195 clips processed, 0 failures.

Files: `summary.md` (full table with CIs), `summary.json`, `clips.csv` (per-clip scores), `regression_sync_c.json`, `summary.png`.

## What it shows

| Language | Speakers | Sync-C | Offset found, 0.5 s windows | Offset found, 1 s | AUC true vs other audio | Kept at Sync-C ≥ 4 |
|---|---|---|---|---|---|---|
| English | 14 | **7.51** | 0.96 | 0.98 | 0.97 | 0.93 |
| Hindi | 12 | 5.89 (−1.61*) | 0.92 (−0.05) | 0.99 | 0.91 (−0.06) | 0.83 |
| Japanese | 9 | 3.84 (−3.67*) | 0.65 (−0.31*) | 0.88 | 0.81 (−0.16*) | 0.33 (−0.60*) |
| French | 10 | 4.46 (−3.04*) | 0.77 (−0.20*) | 0.93 | 0.85 | 0.67 |

(* = 95% speaker-bootstrap CI of the difference from English excludes 0. Full table for all 15 languages in `summary.md`.)

1. **English gets the highest confidence of all 15 languages.** 12 of the 14 other languages score significantly lower Sync-C on real, correctly synced speech. Hindi is mid-pack: −1.6 raw, −1.8 after controlling for face size and voiced share (CI −3.0 to −0.6).
2. **For Hindi, timing is nearly intact.** On 1 s windows SyncNet recovers the true offset as well for Hindi as for English (0.99 vs 0.98). The Hindi gap is mostly in the *confidence scale*, which is what leaderboards and data filters read.
3. **Some languages lose timing as well** (Japanese, French, German, Chinese on 0.5 s windows), so the effect is not one uniform offset per language.
4. **Filter consequence (tentative):** at the PVSync cut-off (Sync-C ≥ 4), 93% of English clips survive vs 83% of Hindi and 33% of Japanese. With 12 to 15 clips per language these shares have wide CIs; only Japanese is significant.

## Limits (why this is a pilot)

- 10 to 15 clips per language; Italian and Polish have only 2 speakers, so their CIs are unreliable.
- Controls are face size and voiced share only. Speaking rate, recording channel and video quality are not yet controlled. English clips may differ systematically in style.
- Language labels come from TalkVid and were not re-checked.
- 73% of English and 50% of Hindi clips have a native audio-video lag above 1 frame in the source files. Sync-C is measured at the best lag, so this does not bias it, but it is a data-quality note.

Next: Phase A at scale (1,228 Hindi vs 1,228 category-matched English clips, jobs j004 to j007), then the Hinglish within-clip test (j006), which removes the face, camera and channel confounds entirely.
