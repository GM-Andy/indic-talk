# Red team of ArticSync (Antigravity, submission/dec2), 29 Nov 2026

Read only review of branch submission/dec2 at commit 9ee7341 (code in factorsync/articsync_p2.py, tables in research/factorsync/results/articsync_p2/). Nothing was run and split B was not read. Everything below comes from the code and the committed CSVs. Items I could not check without per-clip scores on the HPC are marked [needs scores].

## Ranked by whether it sinks the 2 Dec claim

### 1. The Synchformer comparison rests on a score that cannot see shifts (sinks any "beats Synchformer" line)
ArticSync is credited with fixing "99% of 5-frame shifts accepted" in Synchformer-AudioSet. That 99% comes from the max over classes -1..+1 score, and a 5-frame shift sits on class +1 or -1 by construction (see research/syncjudge/SYNCHFORMER_SHIFT_CHECK.md). With the zero-offset probability, Synchformer accepts 21.6% (VB2) and 24.4% (TalkVid) of 5-frame shifts, with shift AUC 0.89 and 0.94. ArticSync-enja has shift AUC 0.871 (VB2) and 0.939 (TalkVid) and accepts 46.9% and 51.9% of 5-frame shifts at the same 1% swap rule. So on a fair score Synchformer separates shifts as well or better (VB2 +0.02 AUC) and accepts about half as many. What Synchformer pays is clean false rejects (13.9% VB2, 5.2% TalkVid, against 2.5% and 0.8% for ArticSync). That is a trade between two operating points, not a win. Do not say Synchformer is shift-blind, and do not say ArticSync beats it.

### 2. Against the closest competitor (LagJudge, no lag net) the headline is a tie on false rejects and a loss on shifts
From paired_ci_vs_sota.csv, ArticSync-enja minus lagj_no_lagnet:
- TalkVid clean pooled false rejects +0.17 pp [-0.50, +0.81]; crf40 +0.34 [-0.49, +1.19]. No difference.
- VB2 false rejects -0.33 to -1.06 pp; only fps8 has a CI that excludes zero (-0.93 [-2.17, -0.07]).
- 5-frame shift acceptance is worse everywhere: +6 to +11 pp on TalkVid, +8 to +13 pp on VB2, all CIs above zero.
- VB2 shift AUC is lower at crf34 (-0.02 [-0.03, -0.01]) and not better clean.
The claim that holds is "better than English AV-HuBERT, delta_cos and stock SyncNet on degraded non-English clips". The claim "beats LagJudge" does not hold on this evidence.

### 3. The false-reject wins are measured at looser operating points
The 1% false accept threshold is set on English calibration speakers (60 clips TalkVid, 71 VB2) and applied to everyone. Held out English swap false accepts then differ a lot by judge (leaderboard_official.csv, far_en):
- VB2 clean: enja 2.11%, avh_base_en 0.76%, lagj_no_lagnet 1.81%.
- VB2 crf34 and fps8: enja 3.45% and 3.36%, avh 1.04% and 0.97%.
- TalkVid crf40: enja 3.11%, avh 0.83%, delta_cos 0.00%.
A judge that accepts 2 to 4 times as many wrong pairs will reject fewer right ones. The -11.8 pp crf40 gain over AV-HuBERT is therefore partly threshold drift. Fix: report false rejects at matched false accept (for example 1% and 3% on held-out English swaps), or use a calibration set of at least 200 clips. [needs scores]

### 4. Degradation wins use training augmentation that matches the test degradations
apply_feat_aug in articsync_p2.py trains with 8 fps subsampling (frame index i - i%3), contrast damping plus noise, and segment masking. The evaluation doses are fps8 and 75% mouth occlusion. Only ArticSync (and its ablations) saw these in training; AV-HuBERT, SyncNet and LagJudge baselines did not. The crf34 and crf40 doses are not in the augmentation, so those are the fairer columns. Training shifts (KS_SHIFT in code) include exactly the evaluation shifts of 3 and 5 frames, so shift AUC is in distribution only for ArticSync. The fair control is the same augmentation on LagJudge, or ArticSync trained without augmentation (not in the ablation set).

### 5. Design was tuned on the same dev sets it is scored on, and the headline arm is chosen after the fact
- Phase 2 added L_sh_floor and L_far_guard because Phase 1 showed high shift acceptance and fps8 false accepts on VB2 dev and modern dev. Phase 2 is then scored on VB2 dev again. No fresh held-out set was used for the redesign.
- The headline arm is articsync_enja. Its own ablation says the claimed SoftFloorEvNorm part hurts on TalkVid: articsync_no_evnorm has lower false rejects (0.42% vs 0.84% clean, 0.34% vs 0.76% mean degraded) and lower shift acceptance (45.2% vs 51.9%). The arm list is fixed in code but I found no prereg file for ArticSync. The Phase 2 arm table, hyperparameters (lr 6e-4, 3000 steps, loss weights 1.5, 1.5, 1.0) and thresholds (0.08, 0.02, 0.05) have no recorded search history, so I cannot rule out selection on dev. Say "dev results, unregistered" on the slide.
- Checkpoint choice is by validation loss on 18 held-out MultiTalk videos, which is clean.

### 6. Speaker disjointness is not actually verified for TalkVid or VB2
The assert in articsync_p2.py compares MultiTalk speaker_id (a YouTube video id such as H5QP8Gc52qw) with TalkVid ids (integers such as 8142) and VB2 ids (id147624). Different id spaces never intersect, so the assert always passes. Also, MultiTalk "speaker" is really a video, so train and val are split by video, not person (216 ids, 18 in val). TalkVid is also YouTube-sourced, so the same video or same person could sit in both sets. I could not test this from the manifests. Action: map TalkVid and MultiTalk clips to source video id or a face-embedding match and report the overlap count. For the Phase 1 and frontier arms, the 941 English clips come from modern/train.csv, which is not in the repo, so I could not check them against VB2 dev or TalkVid at all. I found no Hindi VB2 training data in this branch (the "v3" arm is not in the code I read).

### 7. CRF 40 versus CRF 34
The mismatch is real in Phase 1 and the CPU lab, not in Phase 2.
- Phase 1 REPORT table: ArticSync arms are shown at crf40 on VB2, while the SOTA rows only have crf34 (marked n/a). VB2 has no crf40 files in Phase 2 (VB2_CONDS has crf34 only). Those P1 numbers are not head to head and crf40 is the harsher dose (TalkVid avh_base_en 12.85% at crf40 vs 2.02% at crf34).
- Phase 2 leaderboard_official.csv has crf34 and crf40 for TalkVid and crf34 for VB2, all arms on the same dose. The mean degraded columns use the same doses for both sides (I recomputed enja and avh_base_en and matched the report). So Phase 2 conclusions are not changed by the mismatch.
- The TalkVid "crf40" headline (-11.8 pp vs AV-HuBERT) is the single dose where baselines are worst and ArticSync far_en is highest (3.11%). The crf34 gain over AV-HuBERT is -1.3 pp [-2.9, -0.1], close to zero. Use crf34 as the main degradation and show crf40 as a stress test.

### 8. Confidence intervals: speaker level, but narrow in what they cover
Code (articsync_p2.py lines 665 to 686) draws speakers within language and calibration group, shares the draws across arms and recomputes the threshold inside each draw. That is speaker level, which is correct. Gaps: seeds are averaged before the bootstrap, so training-seed spread is not in the CI (3 seeds, no per-seed table published); TalkVid has 419 speakers for 577 clips, VB2 300 for 574, so clip-level numbers like "577 clips" overstate the sample; language cells are small (ko 42 speakers in TalkVid). With 60 and 71 calibration clips a single speaker moves the threshold. The permuted-label check is fine as a sanity test.

### 9. Smaller items
- I could not reproduce the 59% shift acceptance from the brief. In leaderboard_official.csv (clean dose) enja gives shift5_fa_loc2 of 46.9% (VB2) and 51.9% (TalkVid), and the wider shift5_fa gives 63.2% and 70.6%. By either column it is worse than AV-HuBERT (loc2 34 to 46%; shift5_fa 51 to 60%), lagj_full (29 to 34%; 45 to 51%), delta_cos and stock SyncNet, and about equal to or worse than lagj_no_lagnet (38 to 46%; 57 to 62%). Only Synchformer with the max rule (98 to 99%) and en2k are higher.
- L_sh_floor helps less than claimed on TalkVid: enja 51.9% vs no_shfloor 59.0%, still higher than every baseline other than Synchformer-max.
- Hindi: enja HI false reject is 9.8% clean against 3.4% Japanese, so unseen-language familiarity cost remains; en2k Hindi 14.6%.
- A "no feature augmentation" ablation and an "enja trained, LagJudge-matched data" arm are missing; lagj_data_en2k only matches the English-only arm.
- Antigravity's own chats were not available to me; I did not read them.

## What the talk can safely say
1. ArticSync-enja cuts false rejects on degraded non-English clips relative to English AV-HuBERT, delta_cos and stock SyncNet (speaker-level CIs exclude zero), with the false accept and augmentation caveats above.
2. It matches the best LagJudge arm on false rejects and accepts more 5-frame shifts than every judge except Synchformer scored with the max rule.
3. Do not claim: beats Synchformer, beats LagJudge, held-out result, speaker-disjoint verified, shift problem solved.

## Checks to run before 2 Dec (cheap, none touch split B)
1. Recompute Synchformer with the zero-offset probability inside the same harness and put it on the leaderboard (script exists on this branch).
2. FRR at matched false accept (1% and 3% English held out) for all judges. Needs the per-clip score CSVs under factorsync/eval_csvs on the HPC.
3. Source video overlap between train_mt.csv and the two eval manifests.
4. Train ArticSync with no feature augmentation, and LagJudge with the same augmentation.
5. Report per-seed numbers and seed range next to every headline.
