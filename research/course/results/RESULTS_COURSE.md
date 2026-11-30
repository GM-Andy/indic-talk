# Course fix results (30 Nov 2026)

Evaluation half: 62 English and 36 Japanese speakers (SyncNet v2 scoring, 5 s clips). Threshold = 99th percentile of swapped-audio scores of English speakers (1% false accept). Intervals: speaker-clustered bootstrap, 2,000 draws, paired against the stock judge. Tables: passrule_finetunes.csv, passrule_decide.csv.

| Arm | Japanese false rejection | change vs reference (95% CI) | English false rejection | swap accuracy |
|---|---|---|---|---|
| Stock SyncNet | 15.2% | | 4.7% | 0.987 |
| Zero-training per-clip BatchNorm | 9.1% | -6.1 (-11.9, -1.4) | 4.7% | 0.990 |
| Plain fine-tune, English crops (3 seeds) | 13.1% | -2.0 (-7.8, +2.9) | 4.7% | 0.989 |
| Per-clip-norm fine-tune, English crops (3 seeds) | 12.1% | -3.0 (-9.4, +2.8) | 4.7% | 0.990 |
| MultiTalk English-only fine-tune (3 seeds) | 22.2% | +7.1 (+2.5, +12.6) vs stock | 6.3% | 0.978 |
| MultiTalk English+Japanese fine-tune (3 seeds) | 14.1% | -8.1 (-14.5, -3.1) vs the English-only fine-tune | 5.7% | 0.987 |
| Trained evidence model, English only (3 seeds, identical) | 1.5% | -13.6 (-21.9, -6.3) | 1.6% | 0.997 |

Pass rule (PLAN_FIX): Japanese false rejection falls by at least 5 points with the interval excluding 0, English rises by at most 2, swap accuracy falls by at most 0.02.
- Evidence model passes. All three seeds give the same counts.
- Per-clip BatchNorm without training passes on the interval but is a single zero-training run, not a trained fix.
- Fine-tunes on English crops do not pass (intervals include 0).
- Japanese exposure helps against its matched English-only control (-8.1) but only returns the model to roughly stock level. The English-only MultiTalk fine-tune made things worse than stock.

Caveats to state in the talk:
1. The evidence model gap in mean score is almost unchanged (1.32 SD against 1.49 SD for stock). It wins because it separates swapped audio far more widely, so the 1% cutoff sits far below Japanese scores. It fixes filtering, not the score difference.
2. It was trained on swapped-audio negatives, the same kind used to set the cutoff. Shifted-offset negatives were not tested.
3. decide.py scored only the evaluation half, so its cutoff comes from English evaluation swaps (no Japanese used). Fine-tune cutoffs come from English calibration speakers.
4. Stock FRR here is 15.2% on 36 speakers; the earlier 12.1% figure used a different split.
