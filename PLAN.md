# Plan: Hindi and Hinglish lip-sync for teaching videos (6-week course version)

Version 3, 19 Oct 2026. **Status: awaiting approval. Nothing gets built until this file is approved (Section 9).**
This is the Deep Learning course project. The 17-week Interspeech audit plan (v2) is paused in `archive/PLAN_interspeech_v2.md`; parts of this project feed it later (Section 8). Evidence and overlap check: `RESEARCH.md` Section 0.

---

## 1. Question and deliverables

**Question:** how well do open lip-sync models work on Hindi and Hinglish teaching videos, does the standard judge (SyncNet) score them fairly, and does a small Hindi fine-tune help?

| # | Deliverable | What it is |
|---|---|---|
| D1 | Test set | 100 to 150 clips of Hindi and Hinglish teaching speech, face visible, released as clip IDs + timestamps + labels (no video re-hosting) |
| D2 | Zero-shot results | Wav2Lip, MuseTalk 1.5, LatentSync 1.6 on D1, on the RTX 6000s |
| D3 | Hindi-aware sync judge | StableSyncNet fine-tuned on Hindi speech, with a Hindi viseme head; validated against offsets and human ratings |
| D4 | LatentSync Hindi fine-tune | Stage-2 fine-tune of LatentSync 1.6 on one H200 |
| D5 | Metrics and ratings | Sync-C, LSE-D, FVD, the D3 judge, and 10 native-speaker ratings |
| D6 | Course report + code | Report, slides, repo with SLURM scripts and per-clip scores |

**Out of scope for 6 weeks:** encoder probes (RQ2), Dravidian languages, other generators, real-time or streaming models.

## 2. Test set (D1)

| Item | Choice | Why |
|---|---|---|
| Size | 120 clips target (60 Hindi, 60 Hinglish); accept 100 to 150 | Enough for paired tests at clip level; small enough to curate by hand |
| Clip | 5 to 10 s, 25 fps, 16 kHz, one frontal speaker, face ≥ 160 px, no captions over the mouth | Matches the input the three models expect |
| Speakers | ≥ 20, at most 8 clips per speaker | Stops one teacher dominating the result |
| Hindi vs Hinglish | Code-Mixing Index (CMI, Das and Gambäck 2014) from a Whisper large-v3 transcript: Hindi if CMI < 5, Hinglish if CMI ≥ 15, drop between; owner checks every label by ear (≈ 1 h) | A number anyone can recompute, with a human check |
| Sources, in order | (1) NPTEL courses **originally taught** in Hindi or Hinglish; (2) Creative Commons (CC BY) teaching videos on YouTube; (3) TalkVid-Bench Hindi clips only as an out-of-domain check set | Licensed, public, teaching domain |
| Excluded | NPTEL **dubbed** Hindi translations (the audio does not match the lips), screen-only lectures, multi-speaker frames | They break the ground truth |
| De-duplication | Drop any source video whose YouTube ID appears in TalkVid (bench or train) or in the fine-tune / judge training pool | No train-test leakage |
| Freeze | Clip list hashed and committed before any model is run | Prevents tuning to the test set |

Each clip has a **matching driving audio** from another clip of the same speaker (for the cross-audio mode in Section 4).

## 3. Models and judge

**Generators (zero-shot, RTX 6000):** Wav2Lip (mel input, 96×96 mouth), MuseTalk 1.5 (whisper-tiny, 256×256, MIT), LatentSync 1.6 (whisper-tiny, 512×512, Apache-2.0, needs 18 GB at inference per README).

**Hindi-aware judge (D3).** First principles: a sync judge is two encoders (mouth crop, audio window) trained so that matching pairs sit close and shifted pairs sit far. SyncNet learned "close" from English BBC speech, so Hindi sounds with distinct lip shapes (aspirated stops, retroflexes, Hindi vowel lengths) may sit in the wrong place. Fix:
1. Start from LatentSync's StableSyncNet (Apache-2.0, training script `train_syncnet.sh` released).
2. Fine-tune its contrastive objective on Hindi speech only: MAVOS-DD Hindi real clips (3,632, not SyncNet-filtered) plus VividHead Hindi (2,302). Speaker-disjoint from D1 by construction (different sources).
3. Add a viseme head in the style of PVSync (RESEARCH.md 0.1): torchaudio MMS_FA forced alignment of Hindi transcripts, phones mapped to a Hindi viseme table (bilabial, labiodental, dental/retroflex, rounded, open, spread, aspirated release, closed/neutral).
4. Report three judges side by side: SyncNet, StableSyncNet, Hindi judge.

**Validation of the judge (fixed tests):** offset recovery within ±1 frame for shifts k ∈ {−10..+10}; AUC for in-sync vs 5-frame shift vs other-sentence audio; clip-level Spearman with the human sync ratings. With only 5 systems, system-level rank correlation is uninformative (5 points), so the human check is per clip.

**Fine-tune (D4, one H200).** Start from the LatentSync 1.6 checkpoint, config `stage2_512.yaml` (55 GB per README, so it needs the H200 and fits on one). Data: the same Hindi pool, run through LatentSync's own filters (sync confidence ≥ 3, hyperIQA ≥ 40). Supervision keeps the **original** StableSyncNet sync loss, so the Hindi judge stays an independent referee. One ablation run uses the Hindi judge as the sync loss and is labelled as such.

## 4. Evaluation protocol

Two driving modes per clip:
- **Self-audio reconstruction:** the clip's own audio drives the clip. Ground truth exists, so FVD and landmark error are paired. The reference (identity) frame is taken from **another segment of the same speaker**, so a model cannot copy the true mouth shape.
- **Cross-audio:** another sentence by the same speaker drives the clip. No ground truth; only sync metrics, judges and humans.

| Metric | Definition | Notes |
|---|---|---|
| Sync-C | SyncNet confidence at best offset (same quantity as LSE-C) | Higher is better |
| LSE-D | Minimum SyncNet audio-video distance over offsets ±15 frames (Wav2Lip protocol) | Lower is better |
| FVD | Fréchet distance of I3D features, 16-frame windows, same window set for every system | 150 clips is small for FVD: use ≈ 12 windows per clip (≈ 1,800 windows) and report a bootstrap CI |
| Hindi judge score | D3 confidence | Reported next to SyncNet so disagreements are visible |
| Human ratings | 1 to 5 lip-sync MOS and 1 to 5 visual quality | Section 5 |

Statistics: paired Wilcoxon per metric between systems, bootstrap 95% CI over clips, results split by Hindi vs Hinglish.

## 5. Native-speaker ratings (zero budget)

- 10 native Hindi speakers, unpaid volunteers (classmates), informed consent; ask faculty whether IRB review is needed.
- Stimuli: 40 clips from D1 × 5 conditions (real, Wav2Lip, MuseTalk, LatentSync zero-shot, LatentSync fine-tuned), self-audio mode, plus 10 attention checks (real clip with audio shifted 5 frames). 210 items, every rater sees all, random order.
- Time per rater ≈ 55 min **[estimate]**, split into two 30-minute sessions. Free tool (Google Form or a static page).
- Rater agreement reported as ICC; raters failing > 3 attention checks are dropped.

## 6. Compute budget per stage [estimate]

Basis: 120 to 150 clips × ≈ 8 s ≈ 30,000 frames per driving mode, 60,000 frames for both modes. Hindi training pool ≈ 5,900 clips, ≈ 10 to 12 h **[estimate]**. Speeds are guesses until the W1 throughput probe replaces them.

| Stage | GPU | GPU-hours | Basis |
|---|---|---|---|
| S0 `env_check` + `throughput_probe` (all models on 10 clips, 50 fine-tune steps) | RTX 6000 (+ 0.5 h H200) | 1 to 2 | short tests |
| S1 Test-set prep: face detect and crop, Whisper large-v3, MMS_FA, landmarks on ≈ 10 h of candidate lectures | RTX 6000 | 3 to 5 | mostly face detection |
| S2 Training-pool prep: same + LatentSync filters (affine align, hyperIQA, sync confidence) | RTX 6000 | 4 to 8 | ≈ 6k clips |
| S3a Wav2Lip zero-shot, both modes | RTX 6000 | 0.5 to 1 | GAN, single pass |
| S3b MuseTalk 1.5 zero-shot | RTX 6000 | 1 to 2 | README: 30 fps+ on V100; plus preprocessing |
| S3c LatentSync 1.6 zero-shot (20 denoising steps) | RTX 6000 | 3 to 6 | ≈ 3 to 5 fps at 512 **[estimate]** |
| S4 Metrics: SyncNet, StableSyncNet, I3D for FVD, landmarks on 5 systems × 2 modes | RTX 6000 | 1 to 2 | forward passes only |
| S5 Hindi judge: 2 to 3 fine-tune runs + validation | RTX 6000 | 12 to 24 | small encoders, ≈ 6k clips |
| S6 LatentSync stage-2 fine-tune: main run + 1 ablation | **H200** | 24 to 48 | needs 55 GB; ≈ 6k to 8k steps per run, checkpoint every 30 min |
| S7 Fine-tuned model inference + metrics, both modes | RTX 6000 | 4 to 7 | same as S3c + S4 |
| S8 Rating stimuli, statistics, figures | CPU | 0 | |
| **Total** | | **RTX 6000 ≈ 30 to 57 h; H200 ≈ 24 to 48 h** | add 25% for failed runs: RTX ≤ 70 h, H200 ≤ 60 h |

Decision rule for S6: if the probe shows more than 36 h per run, cut to 4k steps; if even that does not fit in W4 to W5, drop the ablation run.

## 7. Timeline (6 weeks, Mon 19 Oct to Sun 29 Nov 2026)

| Week | Dates | Work | Exit check |
|---|---|---|---|
| W1 | 19 to 25 Oct | Approve plan. HPC: S0 job, measure throughput. Accept MAVOS-DD terms, HF token on HPC. Shortlist source lectures | Measured speeds replace Section 6 guesses |
| W2 | 26 Oct to 1 Nov | S1: cut, label (CMI + owner check), de-duplicate, **freeze and hash D1**. S2 download and prep of the Hindi pool | D1 frozen |
| W3 | 2 to 8 Nov | S3 zero-shot runs and S4 metrics. S5 judge training starts | Zero-shot table |
| W4 | 9 to 15 Nov | S5 judge validation. S6 fine-tune main run on H200 | **Gate:** judge beats StableSyncNet on Hindi offset recovery, or we report it as a negative result |
| W5 | 16 to 22 Nov | S6 ablation, S7 evaluation. Build stimuli; run ratings (10 raters) | Ratings collected |
| W6 | 23 to 29 Nov | Statistics, report, slides, release code and clip IDs | Report submitted |

Course deadline still to be confirmed (HANDOFF.md, open question 1); the plan shifts if it is earlier than 29 Nov.

## 8. Fixed decision rules

- The fine-tune counts as an improvement only if the human lip-sync MOS improves (paired Wilcoxon, p < 0.05). Judge scores alone do not count, because the model was trained with a SyncNet-family loss.
- The Hindi judge counts as better only if its offset accuracy on held-out Hindi exceeds StableSyncNet's by more than the bootstrap CI, **or** its clip-level correlation with human ratings is higher with non-overlapping CIs.
- A language label is kept only if the CMI rule and the owner's check agree.
- Link to the paused Interspeech plan: D1, the Section 4 offset tests and D3 are reusable as the Hindi part of RQ1.

## 9. Approval checklist

- [ ] 6-week scope approved (D1 to D6, Section 1)
- [ ] Test-set sources approved: NPTEL Hindi-medium lectures, CC BY YouTube lectures (download route confirmed, HANDOFF.md question 2)
- [ ] Training sources approved: MAVOS-DD Hindi real (CC BY-NC-SA) and VividHead Hindi (CC BY)
- [ ] Rating study approved: 10 unpaid volunteers with consent; faculty asked about IRB
- [ ] Course deadline and report format supplied
