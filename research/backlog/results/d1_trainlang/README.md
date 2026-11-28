# D1 training-language part, StableSyncNet, dev split (27 Nov 2026)

Exploratory (dev speakers only). Not a confirmatory result.

## What was run
- Judges: public StableSyncNet, and six fine-tunes from it on MultiTalk (3,000 steps, batch 64, same N per language): ja-FT and en-FT, seeds 42, 43, 44.
- Scores: TalkVid 577-clip sample, r100, shift 0 (`hpc_next/results_hpc/judges_ft_*.csv`). Exclusions as in `research/repro/headline`. Dev = speakers in `judge_sample_devA.csv`: 287 clips, 212 speakers (en 51, ja 58, hi 68, ko 41, zh 69 clips).
- Script: `research/backlog/d1_trainlang.py`. gap = (English mean minus language mean) / English SD. T = gap(en-FT) minus gap(ja-FT), paired by seed, averaged over 3 seeds. 95% CI from 2,000 speaker bootstrap draws within language, the same draw for every judge.

## Result (`d1_trainlang_dev.csv`)

| Language | Public gap | ja-FT gap | en-FT gap | T (95% CI) |
|---|---|---|---|---|
| ja | 0.62 | 0.58 | 1.18 | 0.60 (0.42 to 0.86) |
| hi | 0.47 | 0.13 | 0.19 | 0.06 (-0.04 to 0.18) |
| ko | 0.10 | 0.11 | 0.55 | 0.45 (0.31 to 0.66) |
| zh | 0.08 | -0.04 | 0.19 | 0.23 (0.11 to 0.37) |

Per seed, T for Japanese is 0.50, 0.65 and 0.65; each seed's CI excludes 0.

## How to read it
- The Japanese gap depends on the fine-tune language, in all three seeds. The effect comes almost entirely from the English side. Fine-tuning on English widens the gap (0.62 to 1.18 SD): English scores rise and Japanese scores stay flat. Fine-tuning on Japanese raises Japanese and English scores alike, so the gap barely moves (0.62 to 0.58).
- So for StableSyncNet, training language is a real lever on the gap. But more Japanese data alone does not close the gap the public judge already has. The prereg defines a "share of the public gap" (T / public gap = 0.96 for ja). Do not read it as "96% of the gap is training language". T compares two fine-tunes. It is not a removal of the gap.
- English SD is about the same across judges (0.13 to 0.16), so the gaps are not inflated by a narrower English spread.

## Caveats
- Swap AUC was not scored for the fine-tunes. A fine-tune that only shifts confidence is not ruled out. Score swapped-audio negatives before any claim.
- Scoring lanes that ran at the same time shared one temp wav path (a race, fixed in `08_judges.sbatch`). It cost a few retries (for example hi_00418). Rows with a score look normal, but a read of a half-written temp file cannot be fully ruled out for the stalled H200 run.
- Seed 42 en-FT was rescored on 27 Nov (job ft-e42). Its earlier scoring (job 15428) left no rows.
- By mistake, the script was also run once on all speakers, test split included. Its output was printed once, then deleted, and it is not used anywhere. The D1 test readout after the freeze should note this.
- Offset check (28 Nov). The design builds may carry a constant offset of about -2 frames, and some design clips had language-dependent offsets. This scoring did not use the design builds. It used the original TalkVid r-versions (`$WORK/versions`, no `VERSIONS_DIR`), and the fine-tune training lists predate the design builds (`15_ft_prep`, 21 to 22 Nov). Any offset in the original TalkVid clips is shared by all seven judges, so it mostly cancels in T. StableSyncNet also searches over offsets. Still to check: whether the original TalkVid or MultiTalk clips carry a language-dependent offset. If D2 finds one, rerun with the rebuilt clips.
