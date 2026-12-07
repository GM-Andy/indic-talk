# Experiment 2: who do published SyncNet filters remove?

Exploratory (all three clip sets were used in earlier work). 7 Dec 2026.

## Question
LatentSync (arXiv 2412.09262, sec. 4, "Data preprocessing") and VoxDub (arXiv 2610.25259, sec. 3.1)
correct each clip's offset with SyncNet and drop clips whose SyncNet confidence (LSE-C) is below 3.0.
Applied to real, unedited talking-face clips, which languages lose more in-sync data than English?

## Data
Per-clip LSE-C from the official syncnet_python maths (S3FD track, 224 crop, +-15 frame search,
median minus min), 5.2 s clips. `data/real_clip_scores.csv`, built by `assemble_scores.py`.

| Set | Clips | Clusters for bootstrap | Languages |
|---|---|---|---|
| TalkVid (unedited r100) | 604 | 435 speakers | en ja ko zh hi |
| MultiTalk (prereg replication sample, valid clips) | 1,392 | 1,378 videos | 20 |
| VoxBlink2 Split A (Split B untouched) | 1,504 | 784 speakers | en ja ko zh |

## Result (`results/exp2_filter/`)
At LSE-C 3.0, extra in-sync clips removed versus English, points, 95% cluster-bootstrap CI,
Holm-adjusted one-sided p within dataset:

| Language | TalkVid | VoxBlink2-A | MultiTalk |
|---|---|---|---|
| Japanese | +18.6 [10.5, 27.2], p = .001 | +19.8 [14.6, 25.1], p = .001 | +5.3 [0.1, 11.0], p = .36 |
| Korean | +2.6 [-3.4, 9.3] | +16.7 [10.6, 22.9], p = .001 | n/a |
| Chinese | 0.0 [-4.8, 4.9] | +4.8 [1.6, 8.2], p = .002 | +8.7 [3.3, 14.7], p = .03 |
| Hindi | -2.3 [-6.5, 1.6] | n/a | +8.7 [3.3, 14.7], p = .02 |
| Ukrainian | n/a | n/a | +11.3 [2.0, 22.0], p = .14 |

English keeps 96 to 97% everywhere. Japanese keeps 77% (TalkVid), 76% (VoxBlink2), 92% (MultiTalk).

The gap grows with the cutoff (`fig_retention_sweep.png`). At LSE-C 5, VoxBlink2 keeps English 79%,
Japanese 32%, Korean 38%; TalkVid keeps English 83%, Japanese 23%.

Robustness: restricted to clips that StableSyncNet and Synchformer both accept (each at its own
cutoff rejecting 10% of English), Japanese still loses +15.2 [7.4, 23.7] (TalkVid) and
+17.3 [11.9, 22.9] (VoxBlink2); Korean +11.1 [6.0, 16.5] (VoxBlink2). The MultiTalk gaps fall to
within noise there.

## Caveats
- MultiTalk was pre-filtered by its authors with TalkNet active-speaker detection at "conservative
  thresholds" (arXiv 2406.14272), so its hardest clips may already be gone; its LSE-C is higher overall.
- No human sync labels. Real YouTube clips can carry true offsets or dubbing; LSE-C is offset-searched,
  so offsets alone do not lower it, and the newer-judge subset is the check against bad clips.
- LatentSync and VoxDub score longer segments than 5.2 s; how LSE-C scales with length is untested.
- Confirmatory read: VoxBlink2 Split B (preregister first).

## Reproduce
```
python research/audit/assemble_scores.py RAW research/audit/data/real_clip_scores.csv
python research/audit/filter_retention.py research/audit/data/real_clip_scores.csv research/audit/results/exp2_filter
python research/audit/plot_retention.py research/audit/results/exp2_filter
```
RAW sources are listed in the docstring of `assemble_scores.py`.
