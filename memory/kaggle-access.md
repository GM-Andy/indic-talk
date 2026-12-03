---
name: kaggle-access
description: Kaggle account used by cloud threads, what Anahad's data is visible, and the working viseme kernel (26 Nov 2026)
metadata:
  type: reference
  modified: 2026-11-26T15:56:19.818Z
---

- KAGGLE_API_TOKEN in the cloud env is Tanmay's account `iztanmaymohan`. Max 2 concurrent GPU sessions; from 18:00 UTC 26 Nov keep one slot for the MultiTalk replication thread.
- Visible from `anahadsingh3` (shared 26 Nov): dataset `indicsync-pilot-clips` (20 clips, 4/lang), kernel `indicsync-causal-v11` outputs (judge_sample.csv, judges.csv, phonetic.csv...). Still private: `indicsync-talkvid-clips` (all 1,188 TalkVid mp4s; needed for full-scale en/ja runs), `indicsync-study-code`, `indicsync-causal-phon`.
- Working pipeline: kernel `iztanmaymohan/indicsync-viseme-bench` + code dataset `iztanmaymohan/indicsync-viseme-code`, code in `hpc_next/kaggle/` (PR #4 on GM-Andy/indic-talk). py3.10 uv venv; ~20 s/clip, also runs on CPU in the cloud container at similar speed.
- Public fallback data: TalkVid-Bench language split on Hugging Face (FreedomIntelligence/TalkVid), 195 clips, 15 languages; videos at TalkVid-bench/language/videos_w_audios/<Language>/<id>.mp4.

Viseme test (26 Nov, 35 exploratory clips): MMS_FA phones failed the positive control; Montreal Forced Aligner phones (hpc_next/20_mfa_phones.py, 21_mfa_viseme.sh) pass all controls, verdict HV2-not-HV3 (85% of en-ja gap survives content+motion matching). MFA models download from github.com releases (works via proxy); Japanese model needs meta language set to unknown to skip sudachi. See [[indic-talk-project-state]].
