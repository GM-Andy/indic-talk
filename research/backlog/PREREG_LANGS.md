# Prereg: new languages from TalkVid (es, pt, ru, fr, ar)

Status: written 26 Nov 2026; sample fixed in `hpc_next/results_hpc/lang_sample.csv` (seed 1) before any download or score.

## Question
Is the SyncNet penalty specific to Japanese and East Asian languages, or does every non-English language score lower? The 577-clip run found ko 0.86 SD and zh 0.75 SD below English, hi 0.38 SD.

## Sample
`26_lang_sample.py`: TalkVid clips >= 8.5 s, speaker round robin, at most 4 clips per speaker, segment [start + 0.25 s, start + 8.25 s]. es 300 clips / 252 speakers, pt 79 / 20, ru 56 / 15, fr 42 / 11, ar 39 / 13, and a fresh English reference of 300 clips / 300 speakers. TalkVid holds no more speakers for pt, ru, fr and ar, so their CIs will be wide; es is the powered test.

## Pipeline
Login node download (`hpcq/login/lang_download.sh`, same yt-dlp recipe as the yield audit), then `replication/rep_judges.py` via `20_rep_judges.sbatch` (S3FD crops, SyncNet v2, StableSyncNet, Synchformer crop and full frame, true and swapped audio). Analysis `26b_lang_analyse.py`.

## Predictions
- L1: SyncNet rejects es at the 10%-English cutoff at more than 10% (CI lower bound > 10%). The gap in SD is reported for every language with CIs.
- L2, scope: if es, pt, ru and fr gaps are all below 0.3 SD while this run's English reference reproduces the TalkVid English distribution, the penalty is specific to the East Asian languages tested, not to "non-English". If they are as large as ko and zh, the paper's scope is "non-English".
- L3: the ranking of languages by gap is the same for SyncNet and StableSyncNet (Spearman > 0 over the 5 new plus 4 old languages), which is what a shared cause (articulatory salience) predicts.
- Swap AUC per language must stay >= 0.8, otherwise that language's clips are flagged as dubbed or out of sync (as with the TornadoLabs Spanish clips in the fix pilot), not as evidence of bias.

## Budget
Download: login node, about 2 to 4 h [estimate]. Scoring: 816 clips x about 10 s = about 2.5 GPU-h, 2 shards on 24 GB slices.
