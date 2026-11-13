# Does lip slowness *cause* the Japanese penalty in sync judges?

Study design, 13 Nov 2026. For the team and for the professors who will vet it.

## 1. Why what we have is not proof yet

What we have now is a **correlation**: Japanese lips move slower, and slower lips get lower scores.
A senior reviewer will raise four objections at once:

1. **Confounding.** Japanese clips may differ in other ways too: camera, compression, face size, which sounds are spoken, how fast people talk.
2. **Measurement.** MediaPipe might track Japanese or East Asian lips worse, so "slow" could be a tracking artefact.
3. **One judge.** SyncNet is from 2016. Maybe newer judges do not care.
4. **Small, oddly sampled data.** 236 clips, over-sampled for rejection. Re-weighted, lip speed explains ~15% of the gap; lip speed plus lip-voice coupling (Japanese lowest, 0.20 vs English 0.30) explain ~32% (95% range 12% to 60%). The sound's syllable rate is the same across languages, so Japanese lips do less per syllable.

A correlation cannot answer these. **An intervention can.** If we change only the lip speed of the *same clip* and the score moves by the amount the correlation predicts, then slowness is a cause. If it does not move, it is not. That is the core of this design.

## 2. The four tests

### T1. Counterfactual playback rate (the main causal test)
Take each clip and re-time it to rates r = 0.75, 0.87, 1.0, 1.15, 1.32.
- Audio: pitch-preserving time stretch (ffmpeg `atempo`, WSOLA-type).
- Video: frame-rate conversion with learned frame interpolation (RIFE, MIT, 5.7k stars, hzwer), back to 25 fps.
- Same speaker, same words, same face, same camera. Only speed changes.
- **Null control:** r = 1.0 passed through the same stretch and interpolate pipeline (×2 then ÷2). Any change here is pipeline damage, not speed. All effects are measured against this null, not against the raw clip.

Two counterfactuals answer the supervisor's question directly:
- **"Japanese-ise" English:** slow English clips to Japanese median lip speed (r ≈ 0.47 / 0.62 ≈ 0.76). How much does English false rejection rise?
- **"English-ise" Japanese:** speed Japanese clips to English median (r ≈ 1.32). How much of the Japanese loss comes back?

**Attributable fraction (AF)** = (Japanese false rejections − Japanese false rejections after speeding up) ÷ (Japanese false rejections − English false rejections). This is the number the professors want. 95% CI by resampling speakers.

We also check **judge accuracy, not just scores**: shift the audio by known amounts (±1, ±2, ±5 frames) and ask whether the judge finds the true offset. If speeding Japanese raises its offset accuracy, slowness is costing real accuracy, not just confidence.

### T2. Visual-only motion scaling (rules out "it is the audio")
T1 changes sound speed too. So T2 leaves the audio untouched and changes only how far the lips move.
- Warp the mouth region with MediaPipe landmarks (piecewise affine) so each frame's lip opening is pushed away from the clip's mean opening by factor k = 0.7, 1.0, 1.4. Timing is untouched; lip velocity scales by k.
- **Null control:** k = 1.0 through the same warp.
- If T1 and T2 agree, the cause is visual motion, not audio rate.

### T3. Three judges, three time windows (generality and the architecture argument)
Run every condition through:
| Judge | Who | What it sees |
|---|---|---|
| SyncNet v2 | Oxford VGG (Chung and Zisserman 2016), `joonson/syncnet_python`, 0.9k stars | 5 frames (0.2 s) |
| StableSyncNet | ByteDance, inside `bytedance/LatentSync`, 6.3k stars | 16 frames (0.64 s) |
| Synchformer | Oxford VGG (Iashin, Xie, Rahtu, Zisserman, ICASSP 2024), `v-iashin/Synchformer`, 0.1k stars | longer clip context, transformer |

**Prediction if the mechanism is "too little motion inside a short window":** the Japanese penalty and the lip-speed slope shrink as the judge's window grows (SyncNet > StableSyncNet > Synchformer). That is a dose-response across architectures, and it is the evidence behind the design advice "use longer windows".
**If all three are equally hurt:** the signal itself is weaker in Japanese video (an information limit), not a SyncNet flaw. Experiment E3 (lip-voice coupling) then measures that limit directly.

### T4. Population-scale observational model with real controls (external validity)
On every talking clip of English, Japanese, Korean, Chinese and Hindi (about 1,300, not 236), with population weights:
- **Mediator:** lip speed. Measured with two independent trackers: MediaPipe (Google, 37.7k stars) and FAN (`1adrianb/face-alignment`, 7.6k stars). If both agree, objection 2 falls.
- **Controls:** video quality (DOVER), face size, frame rate, compression bitrate, gender, age, **speech rate** (syllables or morae per second) and **viseme mix** (share of lip-closing and lip-rounding sounds). The last two come from Whisper large-v3 transcripts (`SYSTRAN/faster-whisper`, 26.7k stars) and forced alignment (torchaudio MMS aligner with `uroman` romanisation).
- **Model:** mixed-effects regression, speaker as a random effect, then causal mediation (natural indirect effect) with the Imai, Keele and Tingley (2010) sensitivity analysis. The sensitivity analysis states how strong a hidden confounder would have to be to erase the effect. Reviewers respect that.
- **Replication on a second dataset:** MultiTalk (KAIST, Interspeech 2024, 20 languages incl. Japanese, `kaist-ami/MultiTalk`). Check its licence terms before use.

## 3. Pre-registration
Before any HPC run, commit `PREREG.md` to GitHub (the timestamp is the proof). It fixes in advance:
- H1: in T1, judge score rises monotonically with r for every language (Spearman, per-clip, one-sided).
- H2: AF for Japanese is > 0 (CI excludes 0). We will report the number whatever it is.
- H3: in T2, score rises with k at fixed audio.
- H4: the T1 per-SD slope is within the 95% CI of the observational slope (correlation ≈ causation check).
- H5: Japanese penalty ordered SyncNet ≥ StableSyncNet ≥ Synchformer.
- Exclusions: clips labelled not-talking; faces found on < 60% of frames; failed downloads (all reported).
- Multiple tests: Holm correction across H1 to H5.

## 4. What each outcome would mean
| Result | Meaning | Paper |
|---|---|---|
| T1 and T2 move scores; AF clearly > 0; window dose-response holds | Slowness causes part of the penalty, through the short window | Strong: mechanism + fix ("longer windows / motion-aware threshold") |
| T1 moves scores, T2 does not | It is speech **rate** (audio side), not visual motion | Still publishable; redirects the fix to the audio encoder |
| Neither moves scores | Slowness is a bystander | Negative result; the residual becomes the question (audio encoder, coupling) |
| All three judges equally hurt | Information limit in the data | Benchmark paper: per-language "sync information" ceiling |

Every row is a result a reviewer can take seriously, because each comes from an intervention with a null control.

## 5. What it costs
About 2 to 3 GPU hours on one RTX 6000 plus CPU jobs in parallel. Main trick: detect and crop faces once, then apply every intervention to the crops. No paid APIs. Details in `HPC_AGENT_PROMPT.md`.

## 6. Known weak points (say them before a reviewer does)
- Time stretching changes prosody slightly; the null control measures that damage but cannot remove it.
- Mouth warping can look unnatural at k = 1.4; we report a frame-level realism check (judge score on k = 1.0 warped vs raw).
- TalkVid and MultiTalk are both YouTube; studio data (LRS3) is English only.
- The talking / not-talking labels still need a human re-check (two people, with audio, Cohen's kappa).
