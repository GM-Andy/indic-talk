# Pre-registration: does the Japanese sync-judge penalty hold across hundreds of speakers? (VoxBlink2 sample)

Date: 2026-11-26 (committed before any VoxBlink2 clip is scored by any judge)
Branch: `claude/project-thread-1jofv4`. Code: `scrape/voxblink2/`.
Status: sample drawn and downloading. No judge has seen these clips.

## 1. Why
Every speaker-level claim so far rests on few Japanese speakers: 73 in TalkVid (89 exist in all
of TalkVid), about 100 more in MultiTalk (198 Japanese videos in total). The power analysis
(`research/backlog/results/calpower`) says the StableSyncNet Japanese excess needs about 200
speakers per language, and the Synchformer gap cannot be detected between speakers at all with
fewer than about 400. Both existing sets are curated HD crawls, so they also cannot tell a
language effect from a recording-condition effect.

VoxBlink2 (Lin et al., Interspeech 2024, arXiv 2407.11510; CC BY-NC-SA 4.0; annotations only)
lists 111,284 YouTube speakers with per-frame face tracks (25 fps), active-speaker filtering,
face-verified speaker identity (92% precise in the authors' check) and Whisper-medium
transcripts with language labels. It is an independent crawl of personal channels (vlogs,
phone and webcam video, vertical shorts), so recording conditions differ from TalkVid and
MultiTalk.

## 2. Questions
- Q1. Is the Japanese excess rejection a property of the language population, or of the few
  speakers and channels in TalkVid and MultiTalk?
- Q2. Does it survive a change of recording condition (in-the-wild phone and webcam video)?
- Q3. How much of a judge's score variance is speaker-level versus clip-level? (Two clips per
  speaker from different videos.)

## 3. Sample (fixed before download; `vb2_candidates.py`, `vb2_sample.py`)
- Language of a speaker: VoxBlink2's own Whisper label. Eligible if at least 90% of the
  speaker's utterances carry one label in {ja, ko, zh, en} and the speaker has utterances in at
  least 2 videos. Eligible speakers (all of VoxBlink2): ja 1,266, ko 907, zh 2,300, en 41,927.
- Order: eligible speakers shuffled per language with seed string `voxblink2-<lang>-0`.
- Usable speaker: at least 2 videos with an utterance of at least 5.4 s. Two videos are drawn
  (seed `voxblink2-<spk>-0`), one utterance of at least 5.4 s each; the clip is its first 5.2 s.
- Face box: union of VoxBlink2's per-frame track over the clip. Processing is the MultiTalk
  recipe (`replication/mt_download.py`): box expanded by 0.02, squared, cropped, 512 x 512,
  25 fps, H.264 CRF 23; audio 16 kHz mono.
- Speaker id: VoxBlink2 id (`idNNNNNN`). Clustering unit for every CI: speaker.
- Split: speaker-disjoint halves by sha1(speaker id) parity. Split A is exploratory, split B is
  confirmatory and is analysed once, after the A analysis is written down.
- Targets: 400 usable speakers per language (about 200 per split), candidates kept to 1.4 x.
- Waves. The face-track archive (10.6 GB on Google Drive) hit a download quota after 35 of 102
  chunks. Wave 1 is every eligible speaker whose tracks are in those chunks (tar order is
  filesystem order, unrelated to any score): usable ja 426, ko 295, zh 548, en 492 (3,522
  candidate clips). Wave 2 adds the remaining speakers, in the same shuffled order, when the
  archive completes. The analysis uses both waves; the wave is recorded and tested as a
  covariate.

## 4. Exclusions (all counts reported per language)
1. Download failure (private, deleted, region-blocked video).
2. Language check fails: faster-whisper small on the clip's own audio gives the target
   language a probability below 0.5 (`vb2_lid.py`).
3. Box out of frame (`oob` = 1 in `_status.csv`).
4. The judge pipeline's own S3FD rule: face track on fewer than 60% of frames or fewer than
   100 frames.
A speaker with one surviving clip stays in; speakers with none drop out.

## 5. Judges and scores
Exactly the `replication/rep_judges.py` pipeline used for MultiTalk (S3FD 224 crop; SyncNet v2
LSE-C and offset; StableSyncNet; Synchformer zero-offset probability plus the +0.2 s and
max-class variants; swapped-audio negative from the next speaker of the same language).
Any extra judge added in other threads is run on these clips with its own preregistered score.

## 6. Hypotheses and decision rules
Threshold tau_j = 10th percentile of English true-pair scores for judge j, within this sample.
FRR = share of a language's clips below tau_j. CIs: 2,000 speaker-level bootstrap resamples
within language, tau re-estimated inside each resample.

- V1 (primary). SyncNet FRR(ja) minus max(FRR(ko), FRR(zh)) > 0; one-sided 95% lower bound > 0.
- V2. StableSyncNet FRR(ja) minus FRR(en) > 0.10 (one-sided lower bound > 0); this is the claim
  the power analysis said needs about 200 speakers.
- V3. en minus ja gap in pooled z is ordered SyncNet > StableSyncNet > Synchformer (both
  bootstrap differences with lower bound > 0).
- V4 (secondary). Per-language AUC of true versus swapped pairs, per judge. Prediction: ja AUC
  within 0.05 of en for StableSyncNet and Synchformer.
- V5 (secondary). Speaker share of variance (ICC from a mixed model, speaker random intercept)
  per judge and language.
- V6 (secondary). Recording condition: the ja minus en gap is estimated with log bitrate,
  frame height, portrait orientation and median face width as covariates; the gap is
  reported with and without them.
Holm correction across V1 to V3. Each is tested on split A (exploratory, reported) and then on
split B (confirmatory, the result that counts).

## 7. What each outcome means
- V1 and V2 hold on split B: the Japanese penalty is a population property, not a TalkVid or
  MultiTalk speaker artefact, and holds in-the-wild.
- V1 holds but V2 does not: only the old filter is affected at the population level.
- V1 fails: the penalty does not generalise beyond curated HD crawls; recording condition
  (V6) becomes the lead explanation.

## 8. Budget
Download: cloud container CPU, about 3.6 s per clip at 4 workers (measured on 24 clips).
Scoring: one Kaggle or HPC RTX 6000 job, under 10 GPU-hours [estimate].

## 9. Deviations
Any change after scoring starts is written here with the date and the reason.
- 26 Nov, before download: a 24-clip smoke test (3 speakers per language) downloaded 20 clips;
  4 failed as private videos. The language check kept 19 of 20 (one English clip of a
  Filipino speaker scored 0.43 English, 0.52 Tagalog).
