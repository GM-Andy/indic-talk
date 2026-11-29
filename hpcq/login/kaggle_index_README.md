# indicsync datasets

Data for the lip-sync judge audit: how SyncNet, StableSyncNet, Synchformer and related judges score clips in English, Japanese, Korean, Chinese and Hindi, and what changes those scores. All datasets are private on Kaggle account iztanmaymohan. Share them with named teammates only, from each dataset's Settings page, then Sharing.

Do not make any dataset public. The clips are YouTube videos owned by their creators. The source datasets (TalkVid, VoxBlink2, MultiTalk) release links and timestamps, not video. The MultiTalk agreement also forbids publishing derived data. If the team later wants a public release, only `indicsync-derived` is a candidate (see below).

All numbers in the tables are development results, not the final confirmatory test. VoxBlink2 split B, the later collection waves and VividHead are not included anywhere.

Base link: https://www.kaggle.com/datasets/iztanmaymohan/

## One dataset with everything: `indicsync-all`

https://www.kaggle.com/datasets/iztanmaymohan/indicsync-all holds the same content in one place, one folder per part:
`tables_derived`, `tables_multitalk`, `course_embeddings`, `gold_set_v1`, `clips_talkvid`, `clips_voxblink2_splitA`,
`clips_design_v2`, `clips_multitalk`, `clips_speed_versions`, `clips_new_language`, `clips_label_check`,
`judge_code_weights`. Share this one link with the team. It contains MultiTalk material (`tables_multitalk`,
`clips_multitalk`, and MultiTalk clips inside `clips_design_v2`), so share it with the research team only.
The separate datasets below stay as they are, for people who need just one part.

## Tables and labels (no video or audio)

| Dataset | What it holds | Sharing |
|---|---|---|
| `indicsync-derived` | About 430 results tables: judge scores, features, labels, summaries, for about 9,800 clips from TalkVid, VoxBlink2 split A and NPTEL. `clips_manifest.csv` gives the YouTube id and timestamps per clip. File names are the repository path with `/` replaced by `__`. | Private. The only one that could be released later (CC BY-NC-SA 4.0). |
| `indicsync-derived-multitalk` | The same kinds of tables, MultiTalk clips only. | Private. The MultiTalk agreement forbids publishing it. |
| `indicsync-course-emb` | SyncNet embeddings per window for the 577 course study clips and the English training clips (2.2 GB). | Private. |
| `indicsync-gold-v1` | The gold-set labelling bundle: 432 items with frame strips and spectrograms. The answer key is not included, so labelling stays blind. | Private. |

## Clips

| Dataset | What it holds | Size |
|---|---|---|
| `indicsync-talkvid-clips` | TalkVid source clips (main study set and yield set), 3,750 files. | 1.8 GB |
| `indicsync-vb2a-clips` | VoxBlink2 split A clips, 1,902 files. | 669 MB |
| `indicsync-design-v2` | Design set v2 clips from TalkVid, MultiTalk and VoxBlink2 split A. | 473 MB |
| `indicsync-multitalk-clips` | MultiTalk training clips. | 2.7 GB |
| `indicsync-versions` | Judge-sample clips at three playback speeds (r076, r100, r132), video and audio. | 1.0 GB |
| `indicsync-langclips` | 733 TalkVid clips for the new-language arm. | 353 MB |
| `indicsync-labelcheck` | 195 blind clips and a label sheet for the human lip-closure timing check. | 37 MB |

## Judges

| Dataset | What it holds |
|---|---|
| `indicsync-judgesw` | Code and weights for SyncNet, StableSyncNet and Synchformer, so the judges run the same way on Kaggle as on the cluster (3.0 GB). The weights belong to their authors: link to the original repositories rather than publishing this. |

## Sources and licences

- TalkVid and TalkVid-Bench: CC BY-NC 4.0, non-commercial research use.
- VoxBlink2: CC BY-NC-SA 4.0, annotations only (YouTube links, timestamps, speaker labels).
- MultiTalk: non-commercial research only. No copying, publishing or distributing any portion, including derived data, except internal copies at one site.
- NPTEL: CC BY-NC-SA.

## Loading the data

Clip datasets are stored as `.tar` files (Kaggle keeps them as one archive each). Unpack with `tar -xf name.tar`. Table datasets are plain CSV. Clip ids (`uid`) match across datasets: `en_00492` is the same clip in the scores, manifest and clip archives.

## Code

The scoring and export code is in the indic-talk repository (GitHub GM-Andy/indic-talk, branch `claude/project-thread-hj62an` for the exporter). Start with `START_HERE.md` there.
