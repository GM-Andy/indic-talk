---
name: voxblink2-sample
description: VoxBlink2 speaker-scale ja/ko/zh/en talking-face sample: where code, prereg, metadata tricks and clips live (26 Nov 2026)
metadata:
  type: project
  modified: 2026-11-26T19:59:27.973Z
---

26 Nov 2026, thread "Scrape more Japanese speaker datasets". Solves Japanese speaker sparsity (TalkVid has only 89 ja / 51 ko speakers in total; MultiTalk 198 ja videos).

- Source: VoxBlink2 (arXiv 2407.11510, CC BY-NC-SA 4.0, annotations only): per-frame face tracks at 25 fps, face-verified speaker ids, Whisper-medium language per utterance. Eligible speakers (>=90% one language, >=2 videos): ja 1,266, ko 907, zh 2,300, en 41,927.
- Code + prereg: GM-Andy/indic-talk branch `claude/project-thread-1jofv4`, `PREREG_VOXBLINK2.md`, `scrape/voxblink2/` (candidates, sample, download with MultiTalk crop recipe, LID check). 2 clips/speaker from different videos, 5.2 s, split A (exploratory) / B (confirmatory) by sha1(spk) parity.
- Drive quota: gdown fails on vb2_meta.tar.gz (10.6 GB); HTTP Range requests on drive.usercontent.google.com/download?id=...&confirm=t work in 100 MB chunks until quota trips (35/102 chunks on 26 Nov), resume later. Wave 1 = speakers in those chunks.
- yt-dlp (Nov 2026) from cloud needs cookies plus `--js-runtimes node --remote-components ejs:github`, else only storyboards. ~2.9 s/clip at 6 workers on the 4-CPU container.
- faster-whisper decode_audio breaks on the installed av; decode with ffmpeg instead.

**Why:** later threads need the sample, not a re-scrape.
**How to apply:** score with replication/rep_judges.py; analyse split A first, B once. Related: [[indic-talk-project-state]], [[kaggle-access]], [[backlog-round2]]
