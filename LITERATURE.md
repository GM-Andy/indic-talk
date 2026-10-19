# Literature review and reading guide

19 Oct 2026. For the owner: what to read, in what order, what you need to know first, and where the open questions are. Every arXiv ID below was checked against the arXiv API on 19 Oct 2026.

---

## Part 1. Prerequisites, built from the bottom

Learn these in order. Each one is the minimum needed to read the papers in Part 2.

### 1.1 Sound as numbers
- Audio is a list of air-pressure samples. 16 kHz means 16,000 numbers per second.
- A **spectrogram** slices audio into 25 ms windows every 10 ms and measures energy per frequency. The **mel** scale squeezes high frequencies the way the ear does.
- **MFCC** = a compressed mel spectrogram, 13 numbers per 10 ms. SyncNet's ear reads MFCCs.
- Self-supervised speech encoders (wav2vec 2.0, HuBERT, Whisper's encoder) replace hand-made MFCCs with learned features, one vector per 20 ms.
- Check yourself: why does SyncNet read 20 MFCC frames for every 5 video frames? (20 × 10 ms = 200 ms = 5 × 40 ms at 25 fps.)

### 1.2 Video as numbers
- 25 fps = one frame every 40 ms. A frame is H × W × 3 colour values.
- Lip-sync work crops the face, often just the lower half (the mouth), and stacks a few frames so the network sees motion.
- **3D convolution** slides a filter over (time, height, width) at once, so it can detect "the mouth is opening".

### 1.3 Matching two things with embeddings (contrastive learning)
- Train two encoders, one for the mouth clip, one for the audio clip, so that a matching pair lands close in vector space and a mismatched pair lands far.
- **Distance** small = "in sync". This is all SyncNet is.
- **Sync-C (LSE-C)** = how much smaller the best distance is than the typical one over ±15 frame shifts. High = a clear, confident match.
- **LSE-D** = the best distance itself. Low = good.
- Check yourself: if a person keeps their mouth still, why does Sync-C drop even though nothing is "out of sync"? (No offset stands out, so the curve is flat.)

### 1.4 Phonemes, visemes, and what is special about Hindi
- A **phoneme** is a sound unit. A **viseme** is what the lips look like while making it. Many phonemes share one viseme: /p/, /b/, /m/ all look like closed lips.
- Lips show only a few things: closed, teeth on lower lip (/f/, /v/), rounded (/u/, /o/), spread (/i/), open (/a/).
- Hindi adds sounds English lacks: **aspirated** stops (kʰ, pʰ, bʰ: a puff of air), **retroflex** stops (ʈ, ɖ: tongue curled back), nasal vowels, and a different vowel length system. Most of these happen at the tongue or throat, where the camera cannot see. Bilabial aspirates (pʰ, bʰ) are the visible exception.
- Prediction from first principles: a judge trained on English should get Hindi **timing** roughly right (the lip shapes are shared), but its **confidence** may shift, because Hindi pairs some familiar lip shapes with unfamiliar sounds.

### 1.5 Generators
- **GAN** (Wav2Lip): a generator draws the mouth, a discriminator says "real or fake", and a frozen SyncNet says "in sync or not".
- **Latent diffusion** (LatentSync): work in a compressed image space; start from noise and denoise step by step, conditioned on audio (whisper-tiny features). SyncNet loss is added during training.
- **Single-step inpainting** (MuseTalk): mask the lower face and fill it in one pass from audio features. Fast enough for real time.

### 1.6 Evaluation statistics you will use
- **AUC**: pick one true pair and one fake pair at random; AUC is the chance the judge scores the true one higher. 0.5 = coin flip, 1.0 = perfect.
- **Bootstrap CI**: resample your data with replacement 2,000 times, recompute the number each time, and take the middle 95%. Resample whole speakers, because clips from one person are not independent.
- **Mixed-effects regression**: "Sync-C depends on language, face size and video quality, plus a per-speaker offset". It asks whether language matters after the other things are accounted for.
- **FVD**: distance between the distributions of real and generated videos in an I3D feature space. It needs many samples; with 120 clips use many short windows and report a CI.

---

## Part 2. Reading list, in order

For each paper: why it matters to us, what to read, what to skip, and one question you should be able to answer afterwards.

### Tier 1: read these first (about 6 hours total)

| # | Paper | Why | Read | Skip | Question to answer |
|---|---|---|---|---|---|
| 1 | Chung and Zisserman, *Out of Time: Automated Lip Sync in the Wild*, ACCV workshops 2016 ([PDF](https://www.robots.ox.ac.uk/~vgg/publications/2016/Chung16a/chung16a.pdf)) | This is the judge we are auditing | Sec. 3 (architecture, contrastive loss), Sec. 4 (offset estimation) | Active speaker detection | What data trained it, and in which language? |
| 2 | Prajwal et al., *A Lip Sync Expert Is All You Need* (Wav2Lip), [2008.10010](https://arxiv.org/abs/2008.10010) | Defines LSE-C / LSE-D, the numbers every paper reports | Sec. 3 (expert discriminator), Sec. 4.2 (metrics) | GAN training details | Why can a generator beat real video on LSE-C? |
| 3 | Li et al., *LatentSync*, [2412.09262](https://arxiv.org/abs/2412.09262) | Strongest open generator; StableSyncNet is our second judge; its data recipe drops clips with confidence < 3 | SyncNet section, data pipeline | Diffusion maths | Which part of their pipeline would silently discard Hindi? |
| 4 | Stephen et al., *PVSync*, [2610.09223](https://arxiv.org/abs/2610.09223) | Newest learned judge: shows LSE-C agrees with humans at only 0.34; trained in English | Abstract, method overview, human study | Training stages 2 and 3 | Which of their design choices assume English? |
| 5 | *TalkVid*, [2508.13618](https://arxiv.org/abs/2508.13618) | Our main data source; no SyncNet filter | Sec. 3 (pipeline), Appendix C (bench) | Model training | Why does "no SyncNet filter" make it fair for our test? |
| 6 | Sharma and Tapadiya, *What Do Audio-Visual Synchronization Metrics Actually Measure?*, [2608.25157](https://arxiv.org/abs/2608.25157) | The audit method we borrow (controlled distortions, CIs, "reliability card") | Protocol section | Metric zoo details | What would a "reliability card" for SyncNet on Hindi contain? |

### Tier 2: context and closest neighbours

| Paper | One-line takeaway |
|---|---|
| Zhang et al., *MuseTalk*, [2410.10122](https://arxiv.org/abs/2410.10122) | Real-time inpainting generator, whisper-tiny ear; one of our three models |
| Su et al., *MuEx: Phoneme-Viseme Alignment ... Every Face to Speak Multiple Languages*, [2510.06612](https://arxiv.org/abs/2510.06612) | Closest multilingual generator paper: 12 training languages, Hindi only as a zero-shot language in a 300-person human study; reports Sync-C only as an overall average, never per language |
| Yaman et al., *AV-HuBERT as a lip-sync expert and metric*, [2405.04327](https://arxiv.org/abs/2405.04327) | Replaces SyncNet with AV-HuBERT features for loss and evaluation; English |
| Kadandale et al., *VocaLiST*, [2204.02090](https://arxiv.org/abs/2204.02090) | Transformer sync judge trained on LRS2 (English); a third judge to test |
| *THEval*, [2511.04520](https://arxiv.org/abs/2511.04520) | Talking-head evaluation framework; notes LSE-C/D correlate weakly with humans and are sensitive to encoding |
| Ma, Petridis, Pantic, *Visual Speech Recognition for Multiple Languages in the Wild*, [2202.13084](https://arxiv.org/abs/2202.13084) | Lip reading needs language-specific data; adding other languages helps. Evidence that visual speech is partly language-specific |
| Prakash et al., *Dubbing Lecture Videos into Indian Languages*, [2211.01338](https://arxiv.org/abs/2211.01338) | NPTEL lecture dubbing with lip-sync; Hindi and Tamil lip-sync MOS 3.74/5; ratings not released |
| Prajwal et al., *Towards Automatic Face-to-Face Translation* (LipGAN), [2003.00418](https://arxiv.org/abs/2003.00418) | IIIT Hyderabad; Hindi to English face translation; the same group's predecessor to Wav2Lip |
| Croitoru et al., *MAVOS-DD*, [2505.11109](https://arxiv.org/abs/2505.11109) | 8-language deepfake set incl. Hindi; real clips not SyncNet-filtered; later replication data |
| Rafiei Oskooei et al., *Seeing the Sound*, Computers (MDPI) 14(1):7, 2025, [doi:10.3390/computers14010007](https://doi.org/10.3390/computers14010007) | States that SyncNet "may be biased towards certain languages" and adds native-speaker ratings; does not test the claim |

### Tier 3: background models (read the abstract and the figure, return when needed)

AV-HuBERT [2201.02184](https://arxiv.org/abs/2201.02184) · wav2vec 2.0 [2006.11477](https://arxiv.org/abs/2006.11477) · Whisper [2212.04356](https://arxiv.org/abs/2212.04356) · FVD [1812.01717](https://arxiv.org/abs/1812.01717) · MMS (forced alignment in 1,000+ languages) [2305.13516](https://arxiv.org/abs/2305.13516)

**How to read a paper in this area in 45 minutes:** (1) abstract and Figure 1: what goes in, what comes out; (2) the loss function: what is being made close and what far; (3) the data section: which language, which filters; (4) the main table: which metric, compared with what; (5) write three lines: claim, evidence, what they did not test.

---

## Part 3. Is this an untapped area?

| Claim | Evidence | Status |
|---|---|---|
| SyncNet "may be biased" across languages | Stated without a test in *Seeing the Sound* (2025); our search found no published per-language audit of SyncNet (web, arXiv, GitHub, 19 Oct 2026) | **Open** |
| LSE-C is a weak proxy for human judgement | PVSync (Spearman 0.34), THEval, AV-HuBERT metric paper | Known, English only |
| Multilingual generators need multilingual data | MuEx, MAVOS-DD authors, TalkVid | Known |
| Hindi lip-sync products exist | Sarvam, NeuralGarage, TrueFan (RESEARCH.md 0.3b) | Shipped, closed, unmeasured in public |
| Dataset filters use SyncNet thresholds | LatentSync (< 3 dropped), PVSync (< 4 dropped), VividHead (SyncNet-filtered per its card) | Known practice; its per-language effect is **open** |

Verdict: the **generation** side is crowded and partly solved. The **measurement** side for Hindi is open: nobody has tested whether the standard judge treats Hindi and English alike, or what its thresholds do to Hindi data. The risk is a null result (SyncNet is fine), which is still useful and publishable as a short paper or a benchmark note.

## Part 4. Scope

1. **Course project (now):** Phase A + C of PLAN.md v4 is a complete project: a measured answer plus an open benchmark.
2. **Short paper:** Interspeech 2027 (deadline around 10 Feb 2027 per our earlier note; re-check the call) fits "a speech-side metric is biased across languages". An ICASSP-style or workshop paper also fits.
3. **Benchmark and leaderboard:** an open Hindi/Hinglish lip-sync leaderboard is something companies (Sarvam, NeuralGarage, dubbing startups) and researchers can cite. This is the distribution angle.
4. **Extension:** the same test applies to every Indian language with open video (MAVOS-DD Hindi, VividHead Dravidian clips).

## Part 5. More interesting nuances, ranked

1. **The confidence scale shifts, the timing does not (calibration bias).** Early pilot sign (12 Hindi clips): Hindi Sync-C is lower while offset recovery is equal. If that holds at scale, the bias lives in the *confidence scale*. Consequence: fixed thresholds (≥ 3, ≥ 4) discard more correctly synced Hindi clips, so datasets built with SyncNet contain less Hindi, so models get worse at Hindi. A feedback loop, measurable with TalkVid (unfiltered) vs VividHead (filtered).
2. **Hinglish as a natural experiment.** Inside one code-switched clip, the same face, camera and microphone produce English and Hindi words. Comparing SyncNet on the two kinds of windows separates "language" from "everything else about the video". This design is cheap and unusually clean.
3. **Which sounds?** Is the gap carried by aspirated stops, retroflexes, or vowels? Gives a phonetic explanation, not just a number.
4. **Do generators inherit it?** Models trained with SyncNet loss may learn English-like mouth shapes. Test later by comparing Hindi lip landmarks of generated vs real video.

## Part 6. Open-source tools and repos

| Tool | Use here | Licence | Link |
|---|---|---|---|
| syncnet_python | The judge (vendored in `third_party/syncnet/`) | MIT | https://github.com/joonson/syncnet_python |
| LatentSync | Generator, StableSyncNet judge, FVD and sync eval scripts, weights mirror | Apache-2.0 | https://github.com/bytedance/LatentSync |
| MuseTalk | Generator | MIT | https://github.com/TMElyralab/MuseTalk |
| Wav2Lip | Generator | non-commercial research licence (check before release) | https://github.com/Rudrabha/Wav2Lip |
| TalkVid | Data (YouTube IDs + times), download scripts | code Apache-2.0, data CC BY-NC 4.0 | https://github.com/FreedomIntelligence/TalkVid |
| torchaudio MMS_FA | Forced alignment for Hindi | BSD | https://pytorch.org/audio/stable/tutorials/forced_alignment_for_multilingual_data_tutorial.html |
| Whisper large-v3 | Transcripts and word timestamps | MIT | https://github.com/openai/whisper |
| AV-HuBERT | Alternative judge features | AV-HuBERT licence agreement (research) | https://github.com/facebookresearch/av_hubert |
| VocaLiST | Third judge | CC BY-NC 4.0 | https://github.com/vskadandale/vocalist |
| auto_avsr | Multilingual lip-reading models (possible Hindi-aware features) | Apache-2.0 | https://github.com/mpc001/auto_avsr |
| MediaPipe Face Mesh | Lip landmarks for training-free lip measures | Apache-2.0 | https://github.com/google-ai-edge/mediapipe |
| DOVER | Video quality score (a control variable; TalkVid already includes it) | S-Lab License 1.0 (non-commercial) | https://github.com/VQAssessment/DOVER |
| yt-dlp | Clip downloads with exact time sections | Unlicense | https://github.com/yt-dlp/yt-dlp |
| Hugging Face skills | Agent skills (Hub, datasets, jobs, Trackio) for Claude Code; no SLURM skill, so we wrote our own runner | Apache-2.0 | https://github.com/huggingface/skills |

Licence notes to re-check before any public release: Wav2Lip weights and AV-HuBERT are research-only; TalkVid is non-commercial. We release code, clip IDs and scores only.
