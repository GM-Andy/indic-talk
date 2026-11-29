# Addendum A1 to PREREG_SELECTIVE: learned head on a frozen backbone

Status: approved by the owner 28 Nov 2026, 16:38 UTC. Written before any number from these runs exists.
Dev data only (TalkVid 577 and VB2 split A dev 574 manifests from `research/factorsync/manifests/`, pinned
by SHA-256 in `research/factorsync/DEC2_REPORT.md`). VoxBlink2 split B and VividHead are not read.
Results are discovery; claims need PREREG_CONFIRMATORY.md.

## Why this addendum exists

The Antigravity runs (branch `antigravity/factorsync-dec2`) showed that FactorSync beats a SyncNet fine-tune,
but that fine-tune had damaged the backbone (clean ja FRR 16.8% vs 4.2% for stock SyncNet). The zero-parameter
per-clip normalisation alone (`delta_cos`) beat FactorSync on VB2 degraded clips and on hard-shift AUC. So
the open question is narrow: does a learned temporal head add anything over per-clip normalisation when
the backbone is left untouched?

## Arms (10 runs)

FactorSync head (`factorsync/model.py`, unchanged) on SyncNet v2 with the backbone frozen
(`LR_BACKBONE=0`, BatchNorm statistics frozen as before), trained on MultiTalk en+ja (1,000 + 1,000 clips,
`train_mt.csv`), 2,000 steps, batch 16, head lr 3e-4, best validation loss checkpoint.

| Arm | Augmentation | Seeds |
| --- | --- | --- |
| `fsfz_enja_aug` | FactorSync's built-in augmentation (amplitude attenuation, 8 to 12.5 fps hold, resolution drop) | 0 to 4 |
| `fsfz_enja_noaug` | none | 0 to 4 |

Comparators, already scored with the same harness and manifests: `stock_syncnet`, `delta_cos`, `fs_enja`
(fine-tuned backbone), `snft_enja`. Note: the augmentation here is FactorSync's own, not the PREREG_SELECTIVE
B2 set (crf and slow speech are not in it). EDA-FT in Part B stays the test of the B2 augmentation.

Scoring: `factorsync/eval_harness.py` as used for the Antigravity runs (offset-searched `conf_local` within
3 frames; 20 swap donors per clip; hard shifts of 3 and 5 frames; doses v_null, v_fps8, v_crf34, v_crf40
(TalkVid only), v_occ75, v_occfh50). Threshold: 1% false accept on clean English calibration swaps, applied
unchanged to every dose. Statistics: `factorsync/analyse.py`, two-level bootstrap over seeds and speakers,
B = 2000, paired contrasts with shared speaker draws.

## Hypotheses and kill rules

- **A1-H1 (primary).** `fsfz_enja_aug` minus `delta_cos`, Japanese FRR at 1% FA, averaged over the VB2 dev
  doses v_fps8, v_crf34, v_occ75: below 0, with the 95% CI excluding 0.
- **A1-H2 (non-inferiority).** Hard-shift AUC (5 frames) on TalkVid and VB2 v_null within 0.01 of `delta_cos`,
  and pooled clean FRR no more than 1 point worse.
- **A1-H3 (safety).** Swap false accept at the clean threshold on degraded doses no more than 2%, every language.
- **A1-H4 (secondary).** `fsfz_enja_aug` beats `fsfz_enja_noaug` on the same average as A1-H1.
- **Kill.** If A1-H1 or A1-H2 fails, the learned head is not a contribution. The 2 Dec talk then presents
  per-clip normalisation plus the three-way decision as the fix, and FactorSync as an ablation.

## Abstention on these scores

When Part A (XWC-M) code exists, apply it unchanged to the `delta_cos` and `fsfz_enja_aug` scores as two more
rows of the Part C table, with the Part A hypotheses SJ-H1 to SJ-H4. FactorSync's own `ev_score` abstention is
not used: its evidence term depends on lag-peak sharpness, which a swap also lowers (it accepted 4 to 13% of
decided swaps in the Antigravity runs).

## Also run (analysis only, no new GPU)

Paired `stock_syncnet` vs `delta_cos` contrasts on the existing 56 Antigravity CSVs with `analyse.py`, so the
talk can show the gain from normalisation alone with a CI.

## Budget

10 runs x about 1.5 h on an 8 GB slice, including scoring [estimate]. Queue file: `hpcq/backlog/factorsync_a1.json`.
