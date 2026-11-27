# Red-team review of the MultiTalk replication (27 Nov 2026)

Checks are in `replication/red_team_checks.py`. Data: the 1,756 scored clips. Numbers below are
exploratory unless noted. The preregistered results in `RESULTS_LATEST.md` are unchanged; this
file says how far each can be trusted.

## (a) R3 and the zero point: the R3 verdict is not interpretable
- Clip lengths are equal (130 frames in every language), so the 5.2 s trimming is not the cause.
- SyncNet offsets are not centred at 0. Median offset: en -2, ja -2, hi -1, zh 0. Spread (SD in
  frames): en 1.1, ja 1.0, zh 2.3, hi 3.3.
- R3 counts |offset| <= 1 as correct. En and ja have almost the same shape, centred near -2.
  En has 26 clips at 0 and ja has 1, so ja sits about 0.3 frame lower, and that crosses the
  threshold. Counting within 1 frame of -2 instead, ja is 91% and en is 81%. Counting |offset|
  <= 3, en is 99% and ja 91%. The sign of the ja minus en difference depends on the zero point.
- A fixed -2 frame (80 ms) delay in en and ja fits the AAC encoder delay added when the clips
  were cut (about 1.6 frames). Zh and hi do not show it, so a per-language pipeline difference
  is also possible. I did not test which.
- Conclusion: R3 failed as preregistered, but it does not show that Japanese timing is worse.
  A zero point per language or per clip source is needed first. The TalkVid "equal timing"
  result is not contradicted either.

## (b) StableSyncNet gap flips sign: not resolved
- The Synchformer p0 gap flip is explained by the zero point. Synchformer p0 depends on the
  clip's offset: when SyncNet reads offset 0, the median p0 is 0.03 for English; at offsets of
  -2 and -3 it is 1.0. Ja clips have p0 above 0.93 at every offset. So p0 mostly measures
  whether the clip's own shift lands on class 0. The offset-free scores (pmax, full_pmax) give
  a positive en minus ja gap, 0.44 SD. Do not use p0 as a confidence score on this dataset.
- StableSyncNet's score (median minus minimum distance over shifts) does not use the zero
  point, so this does not explain its gap of -0.06 SD (TalkVid 0.70). BGR is ruled out by the
  plan thread. I did not test the window length (the 16-frame LatentSync window against the
  5.2 s clip). A test would rescore 40 en and 40 ja clips with other 16-frame sub-windows and
  with a longer clip. About 30 minutes on one T4 [estimate]. Not done.

## (c) Clustering
- CIs resample YouTube video ids (150 videos for 150 en clips, 136 for ja, 150 zh, 150 hi). So
  clip-level and video-level CIs are almost the same here.
- A video id is not a speaker. The same speaker or channel can appear in several videos, so
  the CIs may be too narrow. The sample table has no channel id. Not fixed.

## Other attacks
- R1 is tail-dependent. A mixed model of SyncNet z on language (video random intercept) gives
  mean shifts against en of ja -1.09, hi -1.05, zh -1.02. Adding log lip speed gives ja -0.83,
  hi -1.00, zh -0.75. So the three languages have a similar mean penalty; ja stands out only
  through the 10% tail (FRR 57% vs 35%). "Japanese is special" is a claim about the tail, not
  the mean.
- Lip speed removes about a quarter of the ja penalty (-1.09 to -0.83) and little of hi's.
- SyncNet's LSE-C is offset-free for shifts inside the search range (15 frames), so R1 and R5
  are not affected by the zero point.

## What to do next
1. Re-cut 40 clips per language from the source videos with the audio delay measured and
   removed, and check the median offset goes to 0 in every language.
2. Test the StableSyncNet window as in (b).
3. Add channel ids to the sample and cluster by channel.
