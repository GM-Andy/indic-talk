# Prereg: evidence-aware sequential judge (EASJ)

Written 27 Nov 2026, 22:15 UTC, before any evaluation-half number of this method was computed.
Worker 2 of the 28 Nov swarm. Course centrepiece candidate (2 Dec talk). Not a paper claim until
rerun under the paper prereg on held-out data (VoxBlink2 split B).

## 1. The problem in one paragraph
A stock judge returns one number per clip (SyncNet LSE-C = median minus minimum of the mean
audio-video distance over 31 lags). That number mixes two things: whether the audio belongs to
the video, and how much visible evidence the clip carries. A fixed cutoff (LSE-C >= 3) cannot
tell "out of sync" from "too little evidence to tell", so it rejects in-sync clips with little lip
motion. Japanese, Korean and Chinese clips have lower lip speed (MediaPipe median 0.40, 0.42,
0.44 vs English 0.59 on the 604-clip set) and are rejected more.

## 2. The method
Same frozen SyncNet v2 per-window embeddings as the stock judge (`embed.py`, reproduces the HPC
LSE-C to 4 decimals). Nothing in the judge sees language labels.

1. **Clip statistic.** After the first n windows, C_n = stock LSE-C computed on windows 1..n.
2. **Video-conditional null.** Score the same video windows against impostor audio:
   (a) the clip's own audio circularly shifted by at least 1 s (beyond the +-15 lag range), up to
   40 shifts (same speaker, same language, different words), and (b) 100 audio tracks of other
   speakers from the calibration half. mu_n, sd_n = mean and SD of C_n over impostors.
   Z_n = (C_n - mu_n) / sd_n. Under "audio does not belong", Z has the same distribution for a
   still face and a lively one, so a fixed Z cutoff gives the same false accept rate in every
   language and articulation band. This is cohort score normalisation (speaker verification,
   Z-norm / AS-norm), a known idea, here conditioned on the video.
3. **Evidence capacity.** A linear model g, fitted on English calibration true pairs, predicts
   the Z an in-sync clip would reach from video-only quantities (log sd_n, mean embedding motion
   ||v_t - v_{t-1}||, log n). Residual SD r from the same fit.
4. **Three-way sequential decision.** Read windows in steps of 5 (0.2 s). After each step:
   - accept if Z_n >= A (evidence the audio belongs);
   - reject if (Z_n - g_n) / r <= -z_beta and Z_n < A (the clip had enough evidence to show sync
     and did not);
   - otherwise read on. At the clip end, an undecided clip is "insufficient evidence".
   A is set so that 1% of English calibration swapped pairs are accepted (with the sequential
   looks included). beta = 0.05.
   Early stopping means fewer video windows go through the CNN.

Variants: EASJ-fixed (Z at the clip end, two-way, for AUC); EASJ-shift (null (a) only, needs no
external data); EASJ-L (learned per-window evidence head from `course/decide.py` in place of
the distance, fitted on English calibration clips; secondary, only if time allows).

## 3. Data and split
604-clip TalkVid study set (`sample_used.csv` of bk-course-eval-pre: en 126, zh 125, ja 124,
hi 123, ko 106), r100 crops. Swap pair = the `partner` column (another speaker, same language).
calib == 1 is the calibration half (all fitting and thresholds), calib == 0 the evaluation half
(every reported number). Primary calibration uses English calibration clips only (a deployer who
knows only English); the all-language calibration is secondary. Articulation band = tertile of
MediaPipe lip speed (`judges.csv` r100), cut points from the pooled calibration half; used only
for reporting, never by the judge. 95% CIs: speaker bootstrap within language, 2,000 draws.

## 4. Outcomes (evaluation half)
- **P1 false accepts are uniform.** Swap accept rate per language at the English-calibrated 1%
  threshold, stock LSE-C vs EASJ.
- **P2 hard false rejects.** Share of true pairs rejected, per language and per articulation
  band, at 1% English false accepts: stock (two-way) vs EASJ (reject only, abstains counted
  separately).
- **P3 abstain rates** per language and band (Jones et al. 2021: selective prediction can widen
  group gaps, so abstains are reported, not hidden), and accuracy on decided clips.
- **P4 discrimination.** Swap AUC, all and Japanese, EASJ-fixed vs stock.
- **P5 compute.** Mean video windows read per clip, sequential vs full clip.
- **S1 speed dose (secondary).** On true pairs of the slowed (r076) and sped (r132) versions:
  stock reject rate vs EASJ reject rate. A judge that separates evidence from sync should move
  slowed clips into "insufficient evidence", not "reject".

## 5. Decision rule (fixed before running)
EASJ is a success for the course if, at matched 1% English false accepts:
(i) the Japanese minus English hard-reject gap is at least 50% smaller than the stock gap, and
the Japanese hard-reject rate is within 5 points of English;
(ii) swap false accepts are at most 2% in every language (pooled over eval clips of that
language);
(iii) EASJ-fixed swap AUC is within 0.02 of stock (all and Japanese).
Failure of (iii) with (i) passing is reported as "fairer only by being weaker". If (i) passes only
because abstains swallow most Japanese clips (abstain rate above 50%), it is reported as such:
the judge then says the data cannot be judged, which is a finding about evidence, not a fix.

## 6. Not claimed
- Normalisation and SPRT are textbook; the contribution claimed is the separation of the
  decision into accept / reject / insufficient evidence with per-clip calibrated false accepts,
  and its effect on who gets filtered.
- Offset errors (right speaker, wrong lag) are a different decision; the max over +-15 lags
  treats them as "belongs". Reported only as offset accuracy.
- 604 clips, about 62 Japanese clips in the evaluation half: wide CIs.

## 7. Budget
CPU only. Embeddings about 1 h on 4 cores (done in the cloud session); judge about 10 min.

## Amendment 1 (27 Nov, 22:25 UTC, after a partial run)
A smoke run on the first 316 clips (all English and Hindi, 9 Japanese evaluation clips) showed the
per-look reject rule of section 2.4 (z_beta = 1.645 at every 0.2 s look) rejects 8% of English and
12% of Hindi true pairs, because about 40 looks are tested without correction. This was seen on
evaluation-half clips, so the change is disclosed here. New rule, symmetric with the accept
boundary: the reject boundary on (Z_n - g_n) / r is the 5th percentile, over English calibration
true pairs, of the minimum over looks. The original rule stays in the code (`--seq_rej 0`) and its
numbers are reported next to the amended ones. Nothing else changes.
