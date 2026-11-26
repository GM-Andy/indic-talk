# Calibration across languages and bootstrap power (exploratory, run 26 Nov 2026)

Data already seen, so this is exploratory. Script `research/backlog/calpower.py`, outputs `research/backlog/results/calpower/`. Input: the 577-clip run (`hpc_next/results_hpc`), headline exclusions, Synchformer offsets corrected by -5 frames.

## Results
- Calibration: at equal confidence (z-scored on English), Japanese offset hits are not more likely than English ones. Logistic log-odds vs en: SyncNet ja +0.37 (CI -0.21 to +0.96), StableSyncNet ja +0.20 (-0.32 to +0.69). The point estimates say "under-confident on Japanese", but the data cannot tell. Offset hits only exist for shifts 0 and +-2, which is a weak test.
- Power (simulated studies resampling observed speakers): SyncNet's ja excess rejection is detectable with 20 speakers per language (84% power). StableSyncNet's needs about 200 speakers per language for 84% (we have 73). The Synchformer gap (about 0.1 SD) is not detectable even at 400 speakers per language (52%). So no Synchformer bias claim is possible from TalkVid between-speaker comparisons; only paired, within-clip designs have the power.
- Paired noise floor: r100 vs r1null retest correlation 0.95 (SyncNet), 0.96 (StableSyncNet), 0.89 (Synchformer). Minimum detectable change in the en-ja gap for paired designs at 73 speakers: 0.13, 0.12, 0.15 SD. This is why the stream and cross-dub arms are paired.
