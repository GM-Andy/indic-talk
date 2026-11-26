# Viseme-matched window test with MFA phone times (exploratory)

Run 26 Nov 2026. It uses the same clips and SyncNet windows as `../viseme_bench/` and `../viseme_pilot8/`. Only the phone times change: Montreal Forced Aligner 3.4.5 (`english_us_arpa`, `japanese_mfa` v3.0.0) replaces MMS_FA. Code: `hpc_next/20_mfa_phones.py` and `hpc_next/21_mfa_viseme.sh`. This is a deviation from the prereg, logged in `PREREG_VISEME.md` section 9. **Exploratory:** 35 clips, 13 Japanese speakers.

## Why the aligner changed
With MMS_FA the positive control failed (`../viseme_bench/README.md`). Its phone spans average 44 ms, and silent lip closures fall in gaps. MFA phones average 87 ms (en) and 78 ms (ja) and leave no gaps inside words.

## Result
| Set | Speakers (en / ja) | G0 raw (SD) | G1 content | G2 content + motion | Positive control (en) | Verdict |
|---|---|---|---|---|---|---|
| Bench (27 clips) | 14 / 9 | +0.95 (+0.72 to +1.18) | +0.90 (+0.66 to +1.14), 0.95 of G0 | +0.79 (+0.55 to +1.00), 0.83 | +0.36 (+0.10 to +0.62) | not content |
| Bench + pilot 8 (35 clips) | 18 / 13 | +0.71 (+0.46 to +0.95) | +0.67 (+0.45 to +0.90), 0.94 | +0.60 (+0.39 to +0.83), 0.85 | +0.40 (+0.14 to +0.72) | not content |
| Pilot 8 alone | 4 / 4 | see `pilot8/` | | | CI includes 0 (too few speakers) | inconclusive |

Gaps are English minus Japanese per-window valley depth, in SD of English windows. CIs come from 2,000 speaker-bootstrap draws. All controls are in each `viseme_match.md`.

Checks that now pass (pooled):
- **Positive control:** English lip-contact windows score +0.40 SD higher.
- **Aperture validity:** lip-contact windows have a smaller mouth opening than open-vowel windows, in both languages (en -0.092, ja -0.066, CIs exclude 0).
- **Negative control:** rolled labels leave the gap at G0 (1.03).
- **Coverage:** 99% (G1) and 84% (G2) of Japanese windows find a match.
- **Sensitivity:** both class-mapping variants agree with the main result.

## Reading
On these clips the gap barely changes when English and Japanese windows show the same mouth shapes (94% remains). It also barely changes when they show the same measured lip motion (85% remains). The pre-registered rule calls this "HV2, not HV3": a language-linked residual in SyncNet v2 confidence that content and visible motion do not explain. The prereg says this would make the fine-tune test the priority.

Limits:
- 13 Japanese speakers and public clips. The gap differs by sample (G0 +0.95 on bench, +0.71 pooled).
- Only SyncNet v2.
- Lip motion comes from MediaPipe aperture only.
- Transcripts come from Whisper and were not checked by hand.

Rerunning the wrapper gave the same phones for 6 of 8 clips. In two Japanese clips 1 to 2 phones differed, from Whisper int8 on CPU. Treat this as a hypothesis for the confirmatory run on the full en and ja set (about 433 en, 124 ja clips).
