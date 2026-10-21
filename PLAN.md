# Plan: is the lip-sync judge fair to Hindi? An open Hindi and Hinglish lip-sync benchmark

Version 4, 19 Oct 2026. **Status: approved by the owner on 19 Oct 2026** (reframe, code and HPC runner).
Also the Deep Learning course project (4 to 6 weeks). Earlier versions: `archive/PLAN_course_v3.md` (6-week generator plan), `archive/PLAN_interspeech_v2.md` (17-week audit). Evidence: `RESEARCH.md`. Papers and reading guide: `LITERATURE.md`.

---

## 1. The question, from the bottom

A lip-sync **judge** (SyncNet) looks at 0.2 s of mouth video and 0.2 s of audio and outputs a distance: small means "these match". Papers use it to rank generators (Sync-C, LSE-D), and dataset builders use it to throw away clips below a confidence cut-off (LatentSync drops < 3, PVSync drops < 4). SyncNet learned "match" from English BBC television.

Three things can go wrong for Hindi, and each has its own test:

| If SyncNet... | Then... | Test |
|---|---|---|
| finds the right timing but with **lower confidence** on correctly synced Hindi | leaderboards under-score Hindi and data filters discard more Hindi clips | A1, A3 |
| **finds the wrong timing** more often on Hindi | it cannot even tell good from bad Hindi lip-sync | A1 (offset recovery), A2 (discrimination) |
| is fine | Hindi numbers can be trusted, and the open benchmark (Phase C) is the contribution | all |

Ground truth without humans: take a real clip, shift its audio by k frames. We know the right answer is k, and the clip is compared with itself, so face, camera and lighting cancel out.

## 2. Phases and gates

### Phase A: does SyncNet behave differently on Hindi? (week 1 to 2)

| Step | Data | What | Where |
|---|---|---|---|
| A0 Pilot | TalkVid-Bench language split: 195 clips, 15 languages, 12 Hindi (hosted on Hugging Face) | Sync-C, LSE-D, offset recovery, discrimination | **Done in the cloud on CPU**, results in `results/pilot_talkvid_bench/` |
| A1 Main | TalkVid full, YouTube clips: 1,228 Hindi (130 speakers) + 1,228 English matched on video category + 400 each Spanish, Japanese, Korean, Chinese | Same metrics, speaker-level bootstrap | HPC jobs j004, j005 |
| A2 Controls | Same clips | Regression: Sync-C ~ language + face size + DOVER + voiced share + speaking rate, speaker random effect | CPU |
| A3 Filter consequence | Same clips | Share of clips kept at Sync-C ≥ 3 and ≥ 4, per language | CPU |
| A4 Second judge | Same clips | LatentSync StableSyncNet (different architecture and training data) | HPC |

TalkVid applied no SyncNet filter (paper Sec. 3, verified), so it is a fair test set for the judge.

**Gate 0 (before scaling, added 21 Oct):** see RESEARCH.md 0.3d. The downloads (j004) wait for the StableSyncNet check (j009). Continue past Phase A only if the English premium survives at scale and after the mouth-motion control; otherwise pivot.

**Gate A (end of week 2):** if the Hindi gap in Sync-C or offset accuracy has a 95% CI excluding 0 after controls, go to Phase B as the lead result. If not, report "SyncNet is fair to Hindi" as a finding and make Phase C the lead.

### Phase B: why? (week 2 to 3, only if Gate A finds a gap)

- **B1 Hinglish natural experiment.** In code-switched clips the same speaker, face, camera and microphone produce both English and Hindi words. Compare SyncNet on English-word windows vs Hindi-word windows inside the same clip. Words labelled by script in the Whisper large-v3 transcript (Latin vs Devanagari), timed with word timestamps. This isolates language from everything else.
- **B2 Sound classes.** Forced alignment (torchaudio MMS_FA) and confidence by class: bilabial, labiodental, aspirated, retroflex, vowels.

### Phase C: open Hindi and Hinglish benchmark (week 3 to 5)

- **Test set:** 120 teaching clips from TalkVid's Hindi "Online Course/Lecture", "Academic Course", "Language Learning" and "Popular Science" categories (≈ 295 candidates), plus Hindi-medium NPTEL lectures if needed. Hindi vs Hinglish from the transcript's code-mixing index. Speaker-disjoint from anything used in Phase B calibration.
- **Generators (RTX 6000):** Wav2Lip, MuseTalk 1.5, LatentSync 1.6 in self-audio reconstruction (identity frame from another segment of the same speaker) and cross-audio mode.
- **Scores:** Sync-C, LSE-D, FVD, landmark lip error (ground truth exists in reconstruction), and the language-calibrated score from Phase A (cSync: Sync-C relative to real Hindi clips).
- **Release:** clip IDs and timestamps, code, per-clip scores, a small leaderboard page.

### Phase D: stretch (week 5 to 6)

- LatentSync stage-2 fine-tune on Hindi. **Constraint found 19 Oct:** the owner is on the general tier, which cannot use the h200 partition and caps jobs at 12 h and 1 GPU. Options, owner to choose when we get there: (a) `stage2.yaml` at 256 px (30 GB per README) on one `gpu:2g.48gb` slice in 12 h chunks with checkpoint and resume; (b) ask a faculty member for faculty QoS to run `stage2_512.yaml` (55 GB) on an H200.
- Small human check: 5 native speakers, 15 minutes each, A/B choices ("which video matches the speech better?"). Used only to check that the judge ranks systems as people do.

## 3. GPU hours [estimate until j002 measures throughput]

CPU pilot: ≈ 30 s per 5 s clip on 4 cloud CPUs (measured). GPU speeds below are guesses.

| Stage | GPU | Hours |
|---|---|---|
| j000 to j002 survey, setup, smoke test | login node + RTX 6000 | 0.5 |
| j003 TalkVid-Bench re-run (reproducibility) | RTX 6000 | 0.5 |
| j005 SyncNet on ≈ 4,000 TalkVid clips | RTX 6000 | 2 to 4 |
| A4 StableSyncNet on the same clips | RTX 6000 | 2 to 4 |
| B1, B2 Whisper large-v3 word timestamps + MMS_FA on Hindi clips (≈ 3 h audio) | RTX 6000 | 1 to 2 |
| C zero-shot generation, 3 models × 2 modes × 120 clips | RTX 6000 | 5 to 9 |
| C metrics (SyncNet, StableSyncNet, I3D for FVD, landmarks) | RTX 6000 | 1 to 2 |
| D LatentSync fine-tune | rtx `gpu:2g.48gb` (general tier) or H200 (needs faculty QoS) | 24 to 48 |
| **Total** | | **RTX ≈ 12 to 22 GPU-hours on `gpu:1g.24gb` slices; D adds 24 to 48** |

Downloads (j004) run on the login node: ≈ 4,000 clips × (download time + 2 s pause) ≈ 6 to 12 h over several jobs [estimate].

## 4. How jobs run

Claude writes job files in `jobs/queue/`; `hpc/runner.sh` on the login node pulls, checks policy, submits and pushes results to the `hpc-results` branch (`hpc/README.md`). One-time setup by the owner: deploy key + `bash hpc/install.sh` + one cron line.

## 5. Fixed decision rules

- A language difference is reported as real only if the speaker-bootstrap 95% CI of the difference vs English excludes 0 **and** it survives the A2 controls.
- "Filter bias" is claimed only if the kept share at the threshold differs by more than its CI.
- Results from TalkVid-Bench (12 Hindi clips) are a pilot only and never the headline.
- Generator rankings use calibrated and raw scores side by side; neither is hidden.

## 6. Out of scope

Dravidian languages (too little open data), new recordings, paid raters, deepfake detection.
