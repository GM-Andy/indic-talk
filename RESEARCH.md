# Research: Language bias in lip-sync judges and talking-head audio encoders

Version 2, 19 Oct 2026 (zero-budget direction). The funded benchmark research (v1) is in `archive/RESEARCH_funded_v1.md`; its literature review (Sections 1.1 to 1.3) is still valid and is summarised in Section 6 here.

Every number below comes from a primary paper, an official repository, or a file I downloaded and counted. My own estimates are marked **[estimate]**.

---

## 0. Course re-scope: overlap check and new facts (19 Oct 2026)

The project is now also a 6-week Deep Learning course project (PLAN.md v3). This section holds the evidence that the new plan relies on. Sections 1 to 8 below still describe the paused Interspeech direction.

### 0.1 PVSync (arXiv 2610.09223, 6 Oct 2026)

Read from the arXiv HTML (v1). *PVSync: A Unified Lip-Sync Expert for Timing and Articulation*, Stephen, Menon, Mertens, Drobyshev.

| Aspect | PVSync | Our plan |
|---|---|---|
| What it is | A learned judge: offset estimation + viseme-level articulation score | Same kind of object (D3), adapted to Hindi |
| Architecture | Video: AV-HuBERT Base, 88×88 grey mouth ROI, 25 fps. Audio: wav2vec2-base, layer 8. 12-frame (480 ms) window, 512-d shared space | StableSyncNet (LatentSync) backbone, fine-tuned; viseme head added |
| Training data | VoxCeleb2 (967k clips, 2,073 h), an internal set, Hallo3, CelebV-HQ, CelebV-Text, VFHQ, MEAD, RAVDESS; 420k clips / 1,055 h after filtering; 1.88M phone spans | MAVOS-DD Hindi real (3,632 clips) + VividHead Hindi (2,302 clips) |
| Languages | No non-English language named; phone examples are English; aligner is Montreal Forced Aligner | Hindi and Hinglish; torchaudio MMS_FA |
| Visemes | 8 classes (e.g. bilabial /p b m/, labiodental /f v/) | Hindi viseme table including aspirated release and retroflex |
| Filtering | Drops clips with SyncNet confidence < 4 or offset > 3 frames from the dataset mode | We test whether such a filter is fair to Hindi (paused RQ1, test T5) |
| Human study | 13 unnamed generators, 324 clips, 180 Prolific raters (1 to 5), plus 400 chunks of 480 ms rated yes/no by 96 raters | 40 clips × 5 conditions, 10 volunteer native speakers |
| Results | Spearman with human model ranking 0.83 (LSE-C 0.34); offset accuracy within 1 frame 92.7%; viseme-match AUC 0.91 | |
| Compute | 8 × H100, batch 512, 300k + 20k + 10k steps | ≈ 12 to 24 RTX 6000 hours **[estimate]** |
| Release | "Code and benchmark data will be released upon acceptance" | Code, clip IDs and scores |

**Overlap verdict: method overlaps, language and data do not.** The idea of a viseme-aware learned judge is theirs; we must cite it and frame D3 as a language adaptation and test, not as a new architecture. Three consequences:
1. PVSync cannot be a baseline yet (no code or weights). Baselines are SyncNet and StableSyncNet.
2. Its audio encoder is wav2vec2-base, an English-only model; this supports the motivation that English judges may misread Hindi.
3. Its headline human check is a rank correlation over 13 systems. We have 5 conditions, where a rank correlation has almost no power, so our human check is per clip.

Risk: a multilingual PVSync release would weaken D3's novelty. Re-check arXiv and GitHub weekly.

### 0.2 TalkVid-Bench Hindi clips (arXiv 2508.13618)

Counted from the Hugging Face file listing of `FreedomIntelligence/TalkVid`, folder `TalkVid-bench/language/videos_w_audios/`, on 19 Oct 2026:
- 15 language folders: Arabic, Chinese, English, French, German, **Hindi**, Italian, Japanese, Korean, Other, Polish, Portuguese, Russian, Spanish, Thai.
- **Hindi: 12 clips**, about 0.9 to 2 MB each. File names carry the source YouTube ID (e.g. `videovideo9055_q7cMtI1dmyE-scene31_scene2.mp4`).
- The whole bench is 500 clips stratified by age, ethnicity, gender and language; the paper abstract does not name its metrics on the arXiv page.

**Overlap verdict: small.** 12 clips are too few to carry a Hindi result, and they are general talking clips, not a teaching set. Uses: (a) de-duplicate our test set against their YouTube IDs, and against TalkVid training IDs; (b) run our metrics on the 12 clips as an out-of-domain check. None of our three generators were trained on TalkVid, so there is no leakage from that side.

### 0.3 Facts for the new plan

| Fact | Source |
|---|---|
| LatentSync latest is 1.6 (11 Jun 2025), trained at 512×512; inference needs 18 GB (1.5 needs 8 GB) | LatentSync README |
| LatentSync U-Net training memory: `stage1.yaml` 23 GB, `stage2.yaml` 30 GB, `stage2_efficient.yaml` 20 GB, `stage1_512.yaml` 30 GB, `stage2_512.yaml` 55 GB | LatentSync README |
| LatentSync data recipe: 25 fps, 16 kHz, 5 to 10 s clips, InsightFace affine alignment, drop sync confidence < 3, drop hyperIQA < 40 | LatentSync README |
| LatentSync licence Apache-2.0; `train_syncnet.sh` and `train_unet.sh` released | LatentSync README |
| MuseTalk 1.5: whisper-tiny, 256×256 face, "30fps+ on an NVIDIA Tesla V100", MIT code; README lists Chinese, English, Japanese, not Hindi | MuseTalk README |
| NPTEL licence: most sources say CC BY-SA, one older source says CC BY-NC-SA; not confirmed on nptel.ac.in | web search, 19 Oct 2026 |
| NPTEL has translated 200+ courses into Hindi, but these are translations (dubbed audio, subtitles); the lips follow the original English, so they are unusable for lip-sync | IIT Madras announcement via Careers360, Apr 2024 |
| Sync-C is the same quantity as LSE-C (SyncNet confidence) | Wav2Lip evaluation protocol |

### 0.3b Who already does Hindi lip-sync (checked 19 Oct 2026)

| Who | What exists | Open? | Evaluation published |
|---|---|---|---|
| Sarvam AI | Dubbing product in 11 to 12 Indian languages; lip-sync "available for select projects" (Content Studio FAQ) | Closed | None found |
| NeuralGarage (VisualDub) | Lip and jaw re-animation for dubbed video, "tested in more than 30 languages"; Amazon India ad dubbed from Hindi into 7 languages | Closed | None found |
| TrueFan AI | Blog "Lip Sync Accuracy Benchmark India" (10 Feb 2026) comparing 5 dubbing products; ranks its own product first | Closed | No clip count, rater count, data or code |
| AI4Bharat | 145 models and 92 datasets on Hugging Face; none for lip-sync, talking faces or video (name search) | n/a | n/a |
| IIT consortium (arXiv 2211.01338, Nov 2022) | Pipeline to dub English NPTEL lectures into 9 Indian languages, with lip-sync | Paper only | Lip-sync MOS 3.74 / 5 for Hindi and Tamil, ratings not released |
| Academia (TalkVid, PVSync) | 12 Hindi bench clips; English-only learned judge | Partly | No Hindi-specific result |

Reading: **generating** Hindi lip-sync is shipped by several companies and works with open models. **Measuring** it in the open is missing: no public Hindi lip-sync benchmark, no released human ratings, vendor numbers are self-reported, and the standard judge (SyncNet) was trained on English television.

### 0.3c TalkVid as the main data source (counted 19 Oct 2026)

From `data/filtered_video_clips.json` (188,127 clips) on `FreedomIntelligence/TalkVid`:
- **Hindi: 1,623 clips, 9.5 h, 130 speakers ("Person ID"), 272 YouTube videos.** English: 131,946 clips, 869 h.
- Hindi categories: Vlogger/Creator 622, Religion and Spirituality 212, Personal Experience 185, **Online Course/Lecture 137**, Motivational Speech 94, Social Issues 87, **Popular Science 64**, Health Advice 56, Global Culture 53, **Language Learning 48**, **Academic Course 46**. Teaching-like total ≈ 295.
- No speaker appears in more than one language, and no video has more than one language label.
- Each record has absolute YouTube start and end times, DOVER quality, face resolution and head-pose scores (useful covariates).
- The TalkVid paper's filters are DOVER ≥ 7.0, CoTracker stability 0.85 to 0.999, and head movement, rotation, orientation, resolution and completeness thresholds. **No SyncNet or lip-sync filter** (checked in the paper, Sec. 3). This matters: our test set is not pre-selected by the judge we audit.
- YouTube refuses downloads from this cloud container ("Sign in to confirm you're not a bot"), so downloads run on the HPC login node (job j004), with an optional cookies file kept on the HPC.

### 0.3d Critical review of the direction (21 Oct 2026, after the pilot)

**Prior art found on a second, deeper search:**
- *DH-FaceVid-1K* ([2410.07151](https://arxiv.org/abs/2410.07151), v2 Jul 2025, Li Auto and others): one sentence, "the SyncNet pre-trained on LRW showed significant scoring deviations for non-English speech", after which they retrained a SyncNet with LatentSync's recipe. No languages, no numbers, no analysis.
- *Seeing the Sound* (MDPI Computers 2025): states SyncNet may be biased towards some languages, untested.
- *BioLip* ([2604.16808](https://arxiv.org/abs/2604.16808)): argues spectral audio features carry language-dependent patterns and builds an audio-free detector for that reason (deepfake detection, not sync scoring).
- No paper found that measures per-language behaviour of SyncNet or any sync judge.

**So:** "SyncNet is off for non-English speech" is practitioner folklore. Our contribution would be the first measurement, its size per language, its consequence for filtering, and its cause. That is real but modest novelty. Three threats decide whether it is worth a paper:

| Threat | Why it matters | How we test it | Job |
|---|---|---|---|
| A. Already fixed by newer judges | StableSyncNet was trained on VoxCeleb2 + HDTF (multilingual). If it shows no English premium, the field only needs to switch judges | Same 195 pilot clips through StableSyncNet | j009 |
| B. Not a judge bias but a language property | Japanese has fewer visible consonant categories (3 vs 6 visemes for English per the perception literature) and Japanese listeners rely less on lips. Less lip motion gives any judge less to match, so lower confidence would be correct behaviour | Mouth-motion energy now stored per clip and used as a control; the Hinglish within-speaker test (j006) | j003, j005, j006 |
| C. Pilot confounds | 10 to 15 clips per language, curated differently per language | 1,228 vs 1,228 category-matched clips | j005, j007 |

Counterpoint that keeps the question relevant even if A holds: LatentSync's own evaluation script (`eval/eval_sync_conf.py`) still reports confidence from the old `syncnet_v2`, and most papers report LSE-C from it. A biased metric still in daily use is worth documenting.

**Gate 0 (after j009 and j005):** continue only if the English premium in SyncNet survives at scale **and** after the mouth-motion control. If it disappears, stop and pivot (owner chooses a new direction). If it survives but StableSyncNet does not show it, the result shrinks to a short note ("the reported metric is biased; use a multilingual judge"), which is fine for the course project but thin for a paper.

### 0.4 HPC

Facts and rules now come from `~/.claude/context/hpc.md` (admin note, 19 Oct 2026): RTX 6000 for tests and inference, H200 only for real training runs, checkpoint every 30 minutes, job scripts via https://kestrel-lab.github.io/slurm-builder/, problems via helpdesk ticket. Not yet confirmed: maximum job length, home and scratch quotas, internet on compute nodes, containers.

---

## 1. Why the direction changed

The v1 plan needed about ₹2.8 lakh for recordings and paid raters. With no budget, the new rule is: **only questions that real, already-public videos can answer, scored against ground truth that we create by corrupting those videos.** That removes the need for new recordings and for human raters.

## 2. The idea from first principles

Language touches a talking-head system in three places:

| Part | What it is | Built on | Question nobody has answered |
|---|---|---|---|
| **Ear** | Audio encoder that turns speech into features (whisper-tiny, wav2vec2, HuBERT) | Mostly English or Chinese speech | Does its lip information transfer to Hindi and Dravidian speech? |
| **Mouth** | Generator that draws the lips (MuseTalk, LatentSync, FlashHead, Live Avatar) | Mostly English or Chinese video | Does it inherit the ear's gap? |
| **Judge** | Lip-sync scorer (SyncNet, LSE-C / LSE-D) used to grade models and to filter training data | SyncNet: English BBC television | Is it equally reliable for other languages? |

If the judge is biased, two things go wrong at once: papers report misleading numbers for Indian languages, and datasets filtered with it throw away more Indian-language clips, which makes the next model worse at them. That feedback loop is the story.

**The trick that removes human raters.** Take a real clip, then make a broken copy of it (audio shifted by k frames, or audio from a different sentence). The correct answer is known because we did the breaking. The clip is compared with itself, so face size, lighting and camera quality cancel out.

## 3. Whitespace check (searched papers, web, GitHub, Hugging Face)

| Question | Closest prior work | Gap |
|---|---|---|
| Lip-sync scorer reliability across languages | *What Do Audio-Visual Synchronization Metrics Actually Measure?* (arXiv 2608.25157, Aug 2026): audits AV-Align, ImageBind, JavisScore, Synchformer with controlled distortions; no lip-sync scorers, no language axis. PVSync (2610.09223, Oct 2026): LSE-C agrees with human rankings at Spearman 0.34; English only. | **Open.** No per-language offset recovery, discrimination or filtering study for SyncNet-family scorers. |
| Lip information in talking-head audio encoders across languages | *How Bilingual Are SSL Speech Models?* (2606.31527): EMA sensors, Finnish and Russian only; lips less predictable than tongue. *From Tokens to Faces* (2606.13630): 4 encoders, English 3D blendshapes. | **Open.** No probe of the encoders that shipped 2D talking-head models use, against video lip motion, in many languages including Indian ones. |
| Language gap of 2D generators | TalkVid-Bench (one model, V-Express). MuEx (Hindi only in a human study). MAVOS-DD authors: "EchoMimic struggles with languages other than English and Mandarin", fixed by fine-tuning on 1,000 clips per language. | **Mostly open.** No multi-model audit with ground-truth lip metrics independent of SyncNet, and no link to the encoder. |
| Cross-lingual lip-sync deepfake detection | MAVOS-DD (8 languages incl. Hindi), HAV-DF (Hindi), BioLip, BabelFake, ArEnAV | **Crowded. Skip.** |
| Tamil / Telugu audio-visual face dataset | None found anywhere | Real gap, needs recordings, so out of scope until funded |

Closest-competitor risk: 2608.25157 shows that metric audits are publishable now and that others are working nearby. Move quickly.

## 4. Free data inventory

| Source | Licence | Access | Languages we need (counted or reported) | Caveat |
|---|---|---|---|---|
| **VividHead** (`Soul-AILab/VividHead`) | CC BY 4.0 | Open on Hugging Face; 10 tar files, 262 GB total; `metadata.jsonl` 50 MB | Counted from `metadata.jsonl` (336,577 clips): Hindi 2,302 (≈ 5.3 h per card), Malayalam 173, Urdu 167, Telugu 143, Tamil 58; English ≈ 282k; also Chinese, Russian, Spanish, Portuguese, German, French, Korean, Arabic, Japanese | **Pre-filtered with SyncNet** (dataset card), so it shows survivorship; use it for encoder probes and for the truncation plot, avoid it for the main scorer test. Labels mix codes (`hi`) and names (`Hindi`). 2,136 "Welsh" clips suggest automatic, noisy language ID: re-check. Clips are 512×512 face crops at 25 fps. |
| **MAVOS-DD real videos** (`unibuc-cs/MAVOS-DD`) | CC BY-NC-SA 4.0 | Gated: accept terms on HF, then use a token | Real clips per language folder (HF file listing): English 8,210, Russian 5,513, Arabic 4,430, German 4,366, Romanian 4,081, **Hindi 3,632**, Spanish 2,960, Mandarin 2,365 | Segmented with TalkNet active-speaker detection, **not thresholded on SyncNet** (paper Sec. 3): the fair set for the scorer test. Same news / street-interview style across languages. Its fakes (EchoMimic, Memo, Sonic, LivePortrait) are free generated videos in 8 languages. |
| **TalkVid-Bench** (`FreedomIntelligence/TalkVid`) | CC BY-NC 4.0 | Open; 500 mp4 clips hosted | 15 languages incl. Hindi (~a dozen clips) | Filtered on quality and motion, not SyncNet. Cross-check only. |
| NPTEL (optional) | CC BY-NC-SA | Lectures hosted on YouTube | Hindi and Indian English, some same-professor pairs | Use only if YouTube downloading is allowed from the HPC. |

Dravidian coverage is thin (≈ 374 clips across Tamil, Telugu and Malayalam). Report them pooled as "Dravidian" with wide confidence intervals, and say plainly that this is a limitation.

## 5. Research questions, hypotheses and tests

### RQ1. The judge: is lip-sync scoring fair across languages?

Scorers: SyncNet (`joonson/syncnet_python`, MIT) giving LSE-C and LSE-D; LatentSync StableSyncNet (Apache-2.0); two training-free landmark measures (Section 5.3).

| Test | Procedure | Bias signature |
|---|---|---|
| T1 Offset recovery | Shift audio k ∈ {−10…+10} frames; scorer predicts the offset | Lower % within ±1 frame for Hindi / Dravidian |
| T2 Discrimination | In-sync vs 5-frame shift vs other-sentence audio (same speaker) | Lower AUC for non-English |
| T3 Raw score gap | LSE-C ~ language + face size + DOVER quality + speaking rate + (1 \| source channel), on MAVOS-DD real clips | Significant negative language coefficient |
| T4 Phone-level | Forced alignment (torchaudio MMS_FA, supports Hindi / Tamil / Telugu via romanisation); window confidence by dominant sound class (bilabial, retroflex, aspirated, vowel) | Low confidence on Indic-specific classes |
| T5 Filter consequence | Apply thresholds used in practice (e.g. PVSync drops confidence < 4) to unfiltered MAVOS-DD | Hindi loses a larger share than English |
| T6 Truncation | LSE-C histogram per language in VividHead | Non-English piled up at the cut-off |

**H1:** SyncNet's T1 accuracy and T2 AUC are lower for Hindi than English, and the drop concentrates on aspirated and retroflex windows. A null result is also reportable as validation.

**Constructive output:** a language-calibrated score (cSync): a scorer's value expressed relative to its distribution on real, in-sync clips of the same language. Show that it removes the T3 gap and the T5 filtering skew.

### RQ2. The ear: which encoders carry lip information across languages?

Targets from the *real* video, per frame (MediaPipe Face Mesh): mouth opening, mouth width, a protrusion proxy, and the first 5 principal components of normalised lip landmarks. Inputs: frozen features from each encoder, every layer. Probes: ridge regression and a 2-layer MLP.

| Encoder | Used by (verified from repo READMEs) |
|---|---|
| whisper-tiny | MuseTalk 1.5, LatentSync |
| wav2vec2-base-960h (English LibriSpeech only) | SoulX-FlashHead, V-Express |
| chinese-wav2vec2-base | SoulX-FlashTalk |
| HuBERT (streaming variant) | Ditto |
| mel-spectrogram / MFCC | Wav2Lip, SyncNet |
| Controls: whisper-small, whisper-large-v3, wav2vec2-XLS-R-300m, MMS-300m, an Indic SSL model (AI4Bharat IndicWav2Vec) | candidate replacements |

Measures: **transfer gap** (in-language R² minus English-trained R², tested on each language), **bilabial detection AUC** from audio alone, and the **layer curve**.

**H2:** English-only encoders (wav2vec2-base-960h) show the largest transfer gap on Hindi and Dravidian speech; Whisper-family and multilingual SSL encoders show smaller gaps.

### RQ3 and RQ4 (second paper)

RQ3: run Wav2Lip, MuseTalk 1.5, LatentSync 1.6, Ditto, SoulX-FlashHead and Live Avatar in reconstruction mode (real clip + its own audio), score with ground-truth lip metrics, and test whether each model's language gap tracks its encoder's RQ2 gap. RQ4: fine-tune MuseTalk stage 2 on non-English CC-licensed clips; an H200 (141 GB) fits the README's recommended stage-2 setting (≈ 85 GB/GPU).

### 5.3 Metrics defined (enough to reimplement)

- **LSE-C / LSE-D:** SyncNet confidence and minimum audio-video embedding distance over offsets ±15 frames (Wav2Lip evaluation protocol).
- **Bilabial-closure accuracy (BCA):** for each forced-aligned /p b m pʰ bʰ/ segment, did the normalised lip opening fall below a threshold calibrated on real clips? BCA = fraction that closed.
- **Energy-aperture correlation:** Pearson correlation between audio RMS envelope and mouth opening over time; training-free sanity measure.
- **cSync:** z-score of a scorer's value against that language's real-clip distribution.

## 6. Literature carried over from v1 (full text in the archive)

- TalkVid (2508.13618): 1,244 h, 15 languages, mostly English and Chinese; TalkVid-Bench 500 clips; V-Express fine-tune costs 3 days on 4 A100s.
- MuEx (2510.06612): phoneme / viseme prototypes and mixture of experts; landmark metrics LSE-D (lip-landmark version) and TMDC.
- MuseTalk (2410.10122): real-time single-step latent inpainting, whisper-tiny, MIT, training code released.
- LatentSync (2412.09262): SyncNet supervision fixes shortcut learning; StableSyncNet; Apache-2.0.
- Live Avatar (2512.04677): 14B causal few-step streaming, 45 FPS on 5 H800s; inference-only release.
- 2026 streaming distillation (Lip Forcing, DynaForcing, Routed Forcing, SoulX-FlashHead): self-forcing + DMD; mouth region survives distillation better than body motion.
- MultiTalk (2406.14272): 20 languages incl. 24.41 h Hindi for 3D talking heads.
- The name "IndicTalk" is already used by a text corpus (2607.23242); irrelevant now that the project is an audit, but avoid it in any paper title.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Language confounded with channel or recording style | MAVOS-DD's shared collection style; mixed model with channel random effect; T1/T2 compare each clip with itself |
| Noisy language labels | Re-run language ID (Whisper large-v3 plus MMS-LID); keep clips where both agree |
| Too few Dravidian clips | Pool as "Dravidian"; report bootstrap CIs; state as a limitation |
| Null result in RQ1 | Publish as validation; RQ2 still carries novelty |
| Concurrent paper appears | Re-run the search monthly; post to arXiv soon after submission |
| HPC compute nodes lack internet | Download on login or transfer node; stream tars to extract only needed clips |

## 8. Key links

- VividHead: https://huggingface.co/datasets/Soul-AILab/VividHead
- MAVOS-DD: https://huggingface.co/datasets/unibuc-cs/MAVOS-DD · paper https://arxiv.org/abs/2505.11109
- TalkVid: https://huggingface.co/datasets/FreedomIntelligence/TalkVid
- AV-sync metric audit: https://arxiv.org/abs/2608.25157
- PVSync: https://arxiv.org/abs/2610.09223
- SSL articulatory probing (Finnish/Russian): https://arxiv.org/abs/2606.31527
- From Tokens to Faces: https://arxiv.org/abs/2606.13630
- SyncNet code: https://github.com/joonson/syncnet_python
- LatentSync: https://github.com/bytedance/LatentSync · MuseTalk: https://github.com/TMElyralab/MuseTalk · SoulX-FlashHead: https://github.com/Soul-AILab/SoulX-FlashHead
