# Central claims (draft, 28 Nov 2026)

Spine (NARRATIVE.md s1): lip-sync judges measure evidence, not only synchrony. Their confidence also tracks
how much visible, familiar lip evidence a clip carries, so a fixed threshold rejects in-sync speech that is
slow, degraded or in a language the judge did not train on.

Strength words used here:
- **discovery**: exploratory, dev splits (TalkVid 604, MultiTalk v2 dev, VoxBlink2 split A). Generates the
  hypothesis; cannot support a paper claim on its own (METHODOLOGY_AUDIT.md).
- **confirmed**: preregistered in PREREG_CONFIRMATORY.md and scored once on VoxBlink2 split B (plus the
  600-speaker wave 2 for between-speaker gaps). **Nothing is confirmed yet.**

Every number below is a dev number and is tagged [dev]. In DRAFT.md the paper's numbers are placeholders
`{key}` that get filled from confirmatory runs only. Withdrawn claims (LEDGER A) are not used anywhere.

## Claim 1. Judge confidence depends on visible, familiar evidence, with synchrony held fixed

What we claim: two independent interventions that leave synchrony unchanged move confidence in true clips.
(a) Removing mouth evidence lowers it, while discrimination of mismatched audio changes little at moderate
doses. (b) Changing only the judge's training language changes which languages lose confidence.

Evidence that exists:
| Result [dev] | Source |
|---|---|
| Slowing speech lowers confidence in all 11 judges, processing-matched. At 0.5x vs 0.99x: SyncNet -1.06 SD (-1.09 to -1.03), StableSyncNet -0.72, Synchformer -0.88, CIs below 0 in all five languages; SyncNet swap AUC 0.986 to 0.982. Speeding up gives no common direction | research/swarm/redteam_verdict.md (ladder2, speed ladder) |
| fps 8, crf 34 and mouth occlusion lower confidence in all 11 judges in dose order; the same pixel count on the forehead moves no judge by more than 0.07 SD, on TalkVid and VB2 | redteam_verdict.md |
| At fps 8 swap AUC drops by 0.015 or less for SyncNet and the English AV-HuBERTs (SyncNet 0.986 to 0.984) | redteam_verdict.md |
| Training-language swap, same architecture, same clips: AV-HuBERT en vs ja moves the en-ja confidence gap by 2.7 SD (TalkVid) and 3.3 SD (VB2 split A) | redteam_verdict.md, START_HERE s2 |
| At fps 8 the FR rise lands on the languages outside training: AV-HuBERT VoxCeleb en +0.8, ja +18.8, ko +14.0 points; Japanese-trained AV-HuBERT en +13.8, ja +4.6 (TalkVid). English-trained side replicates on VB2 (VoxCeleb en +1.3, ja +21.3, ko +22.7) | redteam_verdict.md |
| Adding Japanese to a SyncNet fine-tune narrows the ja-en FRR gap by 8.3 points (-12 to -2), 3 seeds | research/benchmark/RESULTS.md s5 |
| PJ with offset search: far more accurate than stock SyncNet, equally biased (ja gap 0.84 vs 0.87 SD). Bias follows training data, not architecture | LEDGER B (PJ gate, first half) |

Strength: **discovery, causal design.** Both handles are paired interventions with controls (processing-matched
null, forehead patch, same-clip swap). Weak points: the ja-trained flip fails the bias bar on VB2 (AUC 0.975 to
0.916, so partly lost discrimination); the en vs ja AV-HuBERT checkpoints differ in corpus size and domain, not
only language; the speed edit uses frame interpolation.

Still needed:
1. Size-matched training-language arms (en, ja, en+ja; matched clips; 3 seeds, audit asks 5) scored on clean
   clips and on the dose ladders. This turns 1(b) from "checkpoint swap" into "language, size held fixed".
2. Confirmatory dose ladder on split B with offset-invariant scores (max over +-3 frames), 20 swap donors per
   clip plus hard shifts, sham arms (double sham for speed), and AUC reported next to FR at every dose.
3. A natural-rate control for speed (same speaker, naturally slow vs fast utterances), so that the speed
   result does not rest on interpolation alone.

## Claim 2. At the operating points in use, this becomes selective false rejection that AUC hides

What we claim: a judge used as a filter at one fixed threshold rejects in-sync low-articulation and
non-training-language speech more often than English speech. Clean-clip gaps are moderate; ordinary quality
loss makes them large. AUC near 0.97 hides false reject rates from 5% to 26%.

Evidence that exists:
| Result [dev] | Source |
|---|---|
| FRR at 1% FAR, pooled, one threshold: AV-HuBERT base en 5.2%, SyncNet 8.8%, Synchformer 12.1%, StableSyncNet 26.2%, at pooled AUC 0.914 to 0.970 | research/benchmark/RESULTS.md s1 |
| D2, 1% English FA: ja minus en FRR SyncNet +14 (7 to 21), Synchformer +13 (6 to 22); StableSyncNet shows no ja gap. Point estimates show the ja gap in each of the 3 datasets | /mnt/project-files/d2/D2_RESULTS.md |
| Lowest vs highest lip-speed tercile: +5.8 to +15.7 FRR points in all five judges tested, CIs exclude 0; survives adjustment for language, dataset and voice measures | benchmark/RESULTS.md s4 |
| Under fps 8 or crf 40 (threshold set on clean clips) FR rises mostly for non-training languages: Synchformer crf 40 TalkVid en +4.9, ja +25.7; VB2 crf 40 en +4.7, ko +36.7. False accepts stay near 1% | redteam_verdict.md, benchmark/RESULTS.md s3 |
| Thresholds do not transfer between datasets (1% FAR on VB2 gives SyncNet 19% FRR on MultiTalk) | benchmark/RESULTS.md s1 |
| Practice: DeepMind's 20-language dubbing corpus kept about 5% of segments after a sync-confidence filter, no per-language retention reported | lit card arxiv_2011.03530 |

Strength: **discovery, observational for clean-clip gaps; causal for the degradation part (paired).** LEDGER A
narrows this: at 5% FA no clean-clip gap is a significant decision harm, and the clean filter yield ratio is
0.81. The large harm is under degradation. The D2 judge-free offset reference is weak (about 23% coverage).

Still needed:
1. Between-speaker clean gaps on 600 new speakers per language (en, ja, ko, zh), early-January freeze.
2. Gold set v1 (blind hand labels) and the 150-clip human verification pack, so "in-sync" has a checked truth.
3. Per-dataset thresholds on offset-corrected clips (the NARRATIVE kill test for this claim).
4. CIs clustered on channel_id for MultiTalk.

## Claim 3. Adding evidence reduces the harm; a third output holds back what remains

What we claim (if the preregistered tests pass): (a) a size-matched multilingual, dose-augmented fine-tune
lowers the non-English false reject rate without costing English accuracy; (b) a three-way judge (accept,
reject, not enough evidence) with class-conditional conformal calibration routes in-sync low-evidence clips to
"not enough evidence" while keeping false accepts at the English level.

Evidence that exists:
| Result [dev] | Source |
|---|---|
| SyncNet fine-tune en to en+ja: gap -8.3 points, English FRR -0.5 (-3 to +1), AUC +0.006 (0.002 to 0.010), 3 seeds. Caveat: the MultiTalk English fine-tune first made SyncNet worse than the pretrained model | benchmark/RESULTS.md s5 |
| Re-scoring (cohort z) and training-language swap move the gap but cost English accuracy (cohort z: English FRR +8.1). Reported as baselines | benchmark/RESULTS.md s5, LEDGER B |
| Earlier abstention designs failed: EASJ abstained on 0 to 2%; PonderNet accepted 30% of ja swaps in one seed | LEDGER B |
| EDA-FT (2x2 language x augmentation, 3 seeds) and XWC-M (Mondrian conformal selective judge) are frozen in PREREG_SELECTIVE.md; no numbers yet | research/fix/PREREG_SELECTIVE.md |

Strength: **weakest of the three.** (a) has one dev result that is not size-matched across all arms; (b) has
only negative results so far. Both use known techniques (multilingual and augmented training; split conformal
prediction), and the paper must name them as such.

Still needed: PREREG_SELECTIVE Part A (SJ-H1, SJ-H3 are the kill tests) and Part B (EDA-H1, EDA-H4), then the
winner goes into PREREG_CONFIRMATORY.md and split B. If both fail, claim 3 becomes "multilingual training
narrows the gap; abstention did not work in three designs", reported as a negative result.

## Supporting finding (methods section, not a headline claim)
About one in three "in-sync" clips sits 2 or more frames off, and in TalkVid English clips more often than
Japanese (34% vs 22%) [dev]. Confidence scores accept 52% to 96% of clips shifted by 10 frames [dev]. Our own
first explanation was fooled by this (LEDGER A, 28 Nov 09:10). Protocol: estimate offsets first and use an
offset-invariant score in every group comparison. Source: research/judge/RESULTS_TV577.md, benchmark/RESULTS.md s2.
