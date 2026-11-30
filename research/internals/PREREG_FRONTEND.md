# Prereg: which tower of SyncNet v2 holds the missing Japanese evidence (fix phase, F1 to F4)

Status: written 30 Nov 2026, before any training. Builds on `research/internals/RESULTS.md` (602-clip runs, 577-clip reruns queued).
Code: `fix/e2e_syncnet.py --trainable {all,visual,audio}`, `hpc_next/29_e2e_syncnet.sbatch` (`TRAINABLE=`), backlog `hpcq/backlog/frontend.json`.
Shares the English crops, steps, scorer and gate (`$WORK/fix/GO_FIX`) with `research/fix/PREREG_E2E.md`.

## Why this experiment
The diagnosis says: the Japanese gap in SyncNet v2 (1.49 SD) is not signal energy (equalising it removes 0.19), not a static offset (0.05), not readout scaling (an energy-free readout keeps 0.87 of the gap), and not motion size (English would have to be cut to 0.27 of its motion to match Japanese; the measured lip-speed ratio is 0.68). Lip-audio evidence first becomes readable in the conv stack, the Japanese to English ratio is already 0.67 there, and a Japanese-fit linear projection recovers only 0.04 of the 0.17 gap. So the evidence is mostly missing from the conv features, not badly projected. Training language sets the direction of the bias in the AV-HuBERT family.
What is not known is which tower has lost it. A joint CCA cannot say. Updating one tower at a time, on the same English-only data, tests that causally: if updating only the visual tower closes the gap, the visual front end is the locus, and the fix is a visual-front-end change. If neither tower closes it on English data, the evidence limit is the training language, and the next step is Japanese training data (already running as the ja-FT and bk-obj tasks), not more English tuning.

## Relation to the E2E prereg
`PREREG_E2E.md` aims its decorrelation arm (`softmax_decor`) at lip-motion salience. This diagnosis does not support motion size as the main route. Keep `softmax_decor`, but it runs last and is exploratory. The arms here use the E2E `softmax` objective and the E2E `contrastive` and `softmax` (all weights) runs as references, so they cost no extra control runs.

## Arms (seeds 0, 1, 2; 6 trained runs)
All start from public `syncnet_v2.model`, AdamW 1e-5, weight decay 0.01, grad clip 1, bf16, 3,000 steps, batch 16 clips x 16 windows, frozen BatchNorm statistics, same speaker-disjoint validation split and English TalkVid training clips as E2E.
- `softmax-visual`: softmax over 31 offsets; only `netcnnlip` and `netfclip` update.
- `softmax-audio`: same, only `netcnnaud` and `netfcaud` update.
- References from the E2E backlog, same seeds: `pretrained`, `contrastive` (all weights), `softmax` (all weights).
Evaluation unchanged: 604 clips of `judge_sample.csv` at r076, r100, r132, `fix/analyse.py`, `fix/dose.py`, 577-clip headline set, 95% speaker-clustered bootstrap (2,000 draws), diverged seeds reported.

## Outcomes (paired by seed against `contrastive`, means over seeds)
- **F1, visual tower:** `softmax-visual` cuts the English minus Japanese gap at r100 by >= 0.3 SD, CI excluding 0.
- **F2, audio tower:** the same for `softmax-audio`.
- **F3, evidence kept:** swap AUC (all clips and Japanese) within 0.02 of `contrastive` for any arm counted in F1 or F2.
- **F4, share:** gap cut of a single tower divided by the gap cut of `softmax` (all weights).
Readings, fixed now:
- Visual locus: F1 and F3 hold and the audio arm does not meet F2, and the visual share is >= 0.7.
- Audio locus: the mirror image.
- Both towers: F1 and F2 both hold, or neither share reaches 0.7 while `softmax` (all) meets the 0.3 SD cut.
- English data cannot fix it: `softmax` (all weights) itself cuts under 0.3 SD. Then no single-tower claim is made, the evidence limit is the training language, and the AV-HuBERT result is the supported explanation.
- A gap cut that loses swap AUC is not a fix and is reported as a trade-off.

## Prediction and stopping rule
Prior [estimate]: 30% that any arm meets 0.3 SD, since SyncNet was already trained on English and the E2E softmax arm has the same data. Run seed 0 of both arms first. If `softmax-visual`, `softmax-audio` and E2E `softmax` all cut under 0.1 SD at seed 0, cancel seeds 1 and 2 and record the negative result.

## Budget
Per run [estimate]: 1.5 h training plus 1 h evaluation on a 24 GB slice; a frozen tower needs less memory than E2E (8 to 12 GB). 6 runs, about 15 lane-hours, packable. Needs `bk-e2e-download`, `bk-e2e-prep` and `bk-e2e-smoke` first (about 4 h, shared with E2E). The gate file `$WORK/fix/GO_FIX` must exist; the coordinator or owner writes it.

## Not claimed
No claim that SyncNet is fixed, or that the tower with the larger share is the only locus. English-only tuning that moves the gap is evidence about capacity in that tower, not about Japanese data. Conv-stack CCA of the final checkpoints (`30_internals`) is a follow-up only if F1 or F2 holds.
