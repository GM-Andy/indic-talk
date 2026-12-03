---
name: colab-access
description: How cloud threads start Colab GPU runtimes (Colab CLI, headless sign-in), what the account can get, YouTube blocked (26 Nov 2026)
metadata:
  type: reference
  modified: 2026-11-26T17:27:34.627Z
---

- Guide: GM-Andy/indic-talk `colab/SETUP.md` + `colab/login.py` (PR #8, branch claude/project-thread-lp75vo -> causal-study).
- Auth: `uv tool install google-colab-cli`; `login.py start` prints a Google URL, Tanmay signs in and pastes the code, `login.py finish CODE` writes ~/.colab-auth/adc.json; then `GOOGLE_APPLICATION_CREDENTIALS=... colab --auth adc ...`. Project-wide env vars COLAB_ADC_JSON (restore with `login.py restore`) and YTDLP_COOKIES_B64 are SAVED and verified 26 Nov 17:48 UTC (Colab usage OK; yt-dlp with cookies downloaded a clip from both the cloud container and a Colab CPU runtime). Never print adc.json.
- Account (Tanmay's Google): 175.5 compute units on 26 Nov. L4 = 2.33 units/h, 24 GB, 12 vCPU, 52 GB RAM. H100 not entitled; A100/G4/T4 were "Service Unavailable" (capacity). Only 1 GPU runtime at a time.
- Tanmay: no T4s ("too slow"); use L4 or better and pack several jobs into one runtime.
- YouTube: anonymous yt-dlp fails on Colab (bot check) and in cloud container (403 on video data). Needs cookies: decode $YTDLP_COOKIES_B64, `yt-dlp[default]`, `--cookies --js-runtimes node`, low rate. Colab has general internet otherwise.
- YouTube rate limit (26 Nov): with cookies from the cloud container, 3 workers + 1-8 s sleeps got the account rate-limited for ~1 h after ~1,150 clips in 2.7 h. Use 2 workers, --sleep-interval 6 --max-sleep-interval 15, and stop on "rate-limited" errors.
Related: [[kaggle-access]], [[hpc-job-queue]]
