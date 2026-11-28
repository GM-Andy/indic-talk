# PREREG_SELECTIVE dev results, 28 Nov 2026

Design dev split only (TalkVid, MultiTalk v2, VoxBlink2 split A dev). Discovery evidence; nothing here is
confirmatory. Analyses follow PREREG_SELECTIVE.md (frozen 28 Nov 14:45 UTC) without changes, except where noted.
Raw outputs: hpc-queue results/export-cmee-2/out (xwc-dev, eda-eval2-*). Scripts: research/fix/xwc_analyse.py,
research/fix/eda_analyse.py.

## Main results

1. The three-way judge (Part A) removes the Japanese excess in hard false rejects, but the excess moves into
   abstentions. Japanese in-sync clips are accepted 70% of the time and English 83%. As a filter that drops
   abstentions, the yield gap is about the same as before.
2. Dose augmentation (Part B) does not help. EDA-H1 fails, so the prereg kill rule applies: the fix is plain
   multilingual fine-tuning plus Part A.
3. All 12 fine-tuned SyncNets (1,226 MultiTalk tracks, 3,000 steps) have higher FRR than stock SyncNet v2 in every
   language and condition at their own 1% English FAR threshold. Adding Japanese to training cuts Japanese clean FRR
   by 14 points relative to English-only training, but it stays 5 points above stock.

## Part A: XWC-M three-way judge (evaluation half, speaker-clustered bootstrap, B = 1000)

| estimand | value | 95% CI | prereg |
|---|---|---|---|
| SJ-H1 routed: share of ja in-sync clips rejected by comparator (i), raw searched LSE-C, that XWC-M abstains on | 0.704 | not bootstrapped | >= 0.50, kill < 0.30: pass |
| same, against the two-way g score | 0.971 | 0.900 to 1.000 | |
| same for English (two-way g) | 0.733 | 0.500 to 0.938 | routing is not specific to ja |
| hard FRR gap ja - en, comparator (i) | 0.153 | 0.033 to 0.276 | |
| hard FRR gap ja - en, two-way g | 0.045 | -0.057 to 0.148 | |
| hard FRR gap ja - en, XWC-M | -0.023 | -0.058 to 0.008 | SJ-H2 (<= half of (i)): pass |
| false accept on swaps, ja / ko / en | 0.001 / 0.000 / 0.002 | ja upper 0.003 | SJ-H3 (<= 2%): pass |
| English in-sync abstain | 0.143 | 0.077 to 0.214 | SJ-H3 (<= 15%): point estimate passes, CI crosses the cap |

Per language, speaker-weighted (en 84 speakers, hi 53, ja 71, ko 38, zh 98):

| lang | FRR (i) | hard FRR XWC-M | abstain | accept | swap FA | swap abstain | shift FA (i) | shift FA XWC-M |
|---|---|---|---|---|---|---|---|---|
| en | 0.143 | 0.030 | 0.143 | 0.827 | 0.002 | 0.680 | 0.019 | 0.015 |
| hi | 0.245 | 0.028 | 0.245 | 0.726 | 0.002 | 0.730 | 0.045 | 0.035 |
| ja | 0.296 | 0.007 | 0.289 | 0.704 | 0.001 | 0.804 | 0.012 | 0.005 |
| ko | 0.158 | 0.013 | 0.211 | 0.776 | 0.000 | 0.716 | 0.010 | 0.007 |
| zh | 0.148 | 0.020 | 0.173 | 0.806 | 0.002 | 0.715 | 0.029 | 0.019 |

Reading. SJ-H1 to SJ-H3 pass as written. Two facts limit what this supports. First, XWC-M abstains on 68 to 80% of
swap negatives rather than rejecting them, so "reject" is rare and most of the decision is accept vs not-accept.
Second, Japanese abstain (28.9%) is twice English (14.3%). The judge says "not enough evidence" for Japanese
instead of "out of sync", which is the more accurate label, but a pipeline that drops abstentions loses the same
Japanese clips. The claim this supports is narrow: an English-calibrated selective judge can stop labelling
Japanese in-sync clips as out of sync without raising false accepts. It does not close the yield gap.
The comparator in the prereg is (i), raw searched LSE-C; xwc_analyse.py computes "routed" against g by default,
so the 0.704 row was computed separately (same data, same rule). SJ-H4 and SJ-H5 are not run yet.

## Part B: EDA fine-tune (seeds 0 to 2 averaged per clip, paired speaker bootstrap, B = 300)

| contrast | value | 95% CI | prereg |
|---|---|---|---|
| EDA-H1: ja FRR over held-out doses, (en+ja, dose) - (en+ja, none) | +0.007 | -0.001 to +0.015 | needs <= -0.05: fail, kill |
| EDA-H2: clean pooled FRR, same contrast | +0.005 | -0.001 to +0.010 | <= +0.01: pass |
| EDA-H3: difference in differences (ja gain - en gain) | -0.005 | -0.017 to +0.006 | > 0: fail |
| EDA-H4: false accept on degraded swaps at the clean threshold, all arms | max 0.0041 | | <= 2%: pass |
| ja held-out FRR, (en, dose) - (en, none) | -0.037 | -0.053 to -0.024 | not preregistered |
| ja clean FRR, (en+ja, none) - (en, none) | -0.143 | -0.192 to -0.098 | language effect |
| ja clean FRR, (en+ja, none) - stock | +0.051 | +0.007 to +0.090 | fine-tune worse than stock |
| ja - en clean FRR gap, stock | +0.100 | +0.035 to +0.164 | |
| ja - en clean FRR gap, (en+ja, dose) | +0.118 | +0.049 to +0.184 | |

Clean FRR at 1% English FAR (speaker-weighted, seeds averaged):

| lang | stock | en none | en dose | en+ja none | en+ja dose |
|---|---|---|---|---|---|
| en | 0.080 | 0.140 | 0.127 | 0.130 | 0.124 |
| ja | 0.180 | 0.374 | 0.347 | 0.231 | 0.242 |
| ko | 0.145 | 0.341 | 0.326 | 0.228 | 0.237 |
| zh | 0.098 | 0.194 | 0.184 | 0.134 | 0.140 |
| hi | 0.240 | 0.368 | 0.344 | 0.365 | 0.368 |

Swap AUC on clean clips moves by at most 0.02 between arms (ja 0.923 to 0.935, stock highest for en and ko).
Full per-condition table: research/fix/results_dev/partB.md.

Reading. Augmentation gives a small gain only when the model has not seen Japanese (en arms, -3.7 points on held-out
doses); once Japanese is in training it adds nothing. The fine-tunes lose to stock SyncNet v2 on every cell, so the
earlier statement "plain en+ja fine-tune works on clean clips" holds only for the gap measured in score SD, not for
FRR at a fixed English FAR. Possible reasons, not tested: 1,226 tracks are too few to fine-tune all layers without
losing the stock model's general features, and the softmax objective changes the score scale. The size-matched
arms answer the training-language question (deliverable 2) cleanly; they do not give a fix that beats stock.

## What changes

- Deliverable 5 (fix): the dose-augmented fine-tune is dropped (prereg kill). The fix candidate is XWC-M on the
  stock backbone, presented as relabelling rejections as abstentions, with the yield gap stated.
- Deliverable 2 (training language): the size-matched en vs en+ja contrast (-14 points ja clean FRR, CI -19 to
  -10) is the cleanest training-language evidence so far.
- Open: SJ-H4 (dose) and SJ-H5 (longer window) for XWC-M; the PJ kill gate on the same protocol as Part B.
