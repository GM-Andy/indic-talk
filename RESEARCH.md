# IndicTalk: Research Notes (Phase 1)

Working title: **IndicTalk, an open benchmark for lip-synced talking heads in Indian teaching speech (Hindi, Hinglish, Tamil, Telugu), plus a fine-tuned open real-time model that leads it.**

Status: research only. Written 18 Oct 2026. Every number below comes from the primary paper, the official repository README, or the official website, and the source is named next to it. Lines marked **[estimate]** are my own calculations and say how they were derived.

---

## 0. Summary of findings (read this first)

1. **No existing benchmark covers our scope.** I searched arXiv (via a research-paper index), the web, GitHub, and Hugging Face. No dataset or benchmark evaluates 2D talking-head generation on Tamil, Telugu or Hindi-English code-mixed speech, and none targets teaching speech or tests whether the lip-sync scorer is fair across Indian languages.
2. **Hindi is already partly covered, so the novelty claim must be scoped.** Three works touch Hindi:
   - **MultiTalk** (Interspeech 2024) has **24.41 h of Hindi** YouTube video (16,120 clips), used for **3D mesh** talking heads. It has no Tamil or Telugu.
   - **TalkVid-Bench** includes Hindi as one of 15 languages on its language axis (195 clips across 15 languages, so roughly a dozen Hindi clips **[estimate: 195/15]**).
   - **MuEx** evaluates Hindi only as an unseen zero-shot language in a human study (20 native raters). It releases no Hindi data.
   So the defensible claim is: *"the first open benchmark for 2D talking-head lip-sync in Indian languages that covers Dravidian languages and Hindi-English code-mixing, built from teaching speech, with a native-speaker rating protocol and a test of scorer bias."* Do not claim "first benchmark with Hindi".
3. **Name collision.** "IndicTalk" is already the name of a 2026 code-mixed conversational text corpus (arXiv 2607.23242, IIT Gandhinagar, on Hugging Face as `LingoIITGN/IndicTalk`). Reviewers and search engines will confuse the two. Rename before any public release. Options: **VaktaBench** (vakta = speaker), **ShikshaSync**, **IndicTalkingHeads**. I use "IndicTalk" below as the working name only.
4. **NPTEL native-language video is scarce.** NPTEL's site footer states the content is "Distributed under Creative Commons Attribution-ShareAlike CC BY-NC-SA". But its regional-language material is mostly *translation* (subtitles, transcripts, e-books, and some dubbed audio). Dubbed audio does not match the lips on screen, so it cannot be ground truth. Natively taught Hindi courses exist (dozens), natively taught Tamil and Telugu courses are rare. **Consequence: Tamil and Telugu test sets must come mainly from consented recordings.** The dubbed tracks are still useful as a separate cross-lingual dubbing track (Section 2.7).
5. **The standard sync scorer is weakly tied to human judgement even in English.** PVSync (Oct 2026) reports that LSE-C (SyncNet confidence) agrees with human rankings of 13 talking-head models at Spearman 0.34, against 0.83 for their phoneme-aware model. SyncNet was trained on English BBC television. This makes the "is SyncNet biased on Hindi?" test both well motivated and likely to produce a publishable result either way.
6. **Best fine-tune target: MuseTalk 1.5.** It is real-time (30 fps+ on a V100), has released training code, an MIT code licence, weights usable "for any purpose", and a multilingual audio encoder (whisper-tiny). The 2026 streaming models (Live Avatar, SoulX-FlashHead) release inference only, so they are baselines, not fine-tune targets.

---

## 1. Literature review

### 1.1 How audio-driven talking-head models work (first principles)

Every system in this area solves the same mapping: **audio window → mouth shape → photorealistic frame**, while keeping identity and background fixed. Four components recur:

| Component | Job | Typical choice | Why it matters for Indian languages |
|---|---|---|---|
| Audio encoder | Turn ~0.2 to 0.5 s of audio into a feature vector per video frame | Whisper (multilingual), wav2vec2 / HuBERT (often English-only pretraining) | An English-only encoder may never have learned to separate Indic phonemes such as retroflex /ʈ ɖ ɳ/ or aspirated /pʰ bʰ/. This is a testable hypothesis (Section 5, N2). |
| Identity / reference path | Supply who the person is | Reference frame(s) concatenated or fed to a ReferenceNet | Language-independent. |
| Generator | Produce the mouth region (inpainting) or the whole frame | GAN (Wav2Lip), single-step latent inpainting (MuseTalk), latent diffusion (LatentSync, V-Express), video DiT (Live Avatar) | Determines speed: single-step models are real-time on one GPU, diffusion needs distillation. |
| Sync supervision | Force mouth to follow audio | A pretrained "lip-sync expert" (SyncNet) used as a loss | If the expert is biased against a language, the model trained with it inherits the bias. |

Two task variants exist, and the benchmark should support both:
- **Video-to-video lip-sync (dubbing):** keep the original video, regenerate only the mouth for new audio. Wav2Lip, MuseTalk, LatentSync. Ground truth exists when the audio is the clip's own audio (reconstruction setting).
- **Image-to-video (portrait animation):** one photo plus audio produces a whole video with head motion. V-Express, Live Avatar, SoulX-FlashHead, Ditto. Ground truth exists only in the reconstruction setting (first frame of a real clip plus its audio).

### 1.2 Primary papers requested

#### TalkVid (arXiv 2508.13618; CVPR 2026 Findings per the GitHub README)
- **What:** 1,244 h of video, 7,729 speakers, 15+ languages, from YouTube (lectures, reviews, vlogs). English 867.1 h and Chinese 248.9 h dominate, so the "diverse" set is still ~90% two languages.
- **Pipeline (Sections 3.1, Appendix B):** collect 6,000+ h of 1080p+ video with yt-dlp; PySceneDetect shot boundaries; discard segments under 5 s; drop segments without speech using transcript timings; then all of: DOVER aesthetic score ≥ 7.0, CoTracker point-tracking stability ratio in [0.85, 0.999] (lower bound removes blur, upper bound removes frozen shots), five head-detail scores (movement, rotation, orientation, resolution, completeness). Videos resampled to 25 fps, short side 512 px. Human validation: 100 borderline clips per filter, two blind annotators, mean Cohen's kappa 0.79, filter accuracy 95.1%.
- **Throughput (Appendix D):** real-time factors on 96 CPU cores + 8 A800s: CoTracker 64.2, DOVER 87.4, head filtering 72.5. These let us budget our own preprocessing (PLAN.md).
- **TalkVid-Bench:** 500 five-second clips stratified by age (105), gender (100), ethnicity (100) and language (195 across 15 languages including Hindi).
- **Training experiment (Section 4.1):** they train **V-Express** on HDTF, Hallo3 data, or TalkVid-Core (160 h). Three stages of 40k, 75k and 50k steps, AdamW, lr 1e-6, global batch 8 / 4 / 2, 512×512 face crops. **"Training for each condition requires 3 days on 4 NVIDIA A100 GPUs"**, i.e. **12 A100-days per fine-tune**. This is the compute anchor used in Section 4.
- **Metrics:** FID, FVD, Sync-C, Sync-D (SyncNet).
- **Licence:** dataset CC BY-NC 4.0, code Apache-2.0, distributed as URLs plus timestamps.
- **Relevance:** gives us a proven filtering recipe and a stratified-benchmark design to imitate. Its finding that aggregate metrics hide subgroup gaps is exactly our motivation, applied to Indian languages.

#### MuEx: phoneme-viseme alignment (arXiv 2510.06612)
- **Problem stated:** English-trained models give wrong mouth shapes and rigid faces in other languages.
- **Method:** cluster audio features into K = 40 phoneme prototypes and visual features into 40 viseme prototypes (K-means++, refreshed every 10 epochs); align them with a Jensen-Shannon mutual-information objective (PV-Align); route a sparse mixture of experts using pseudo-phoneme labels (PG-MoE). Best setting: top-2 of 4 experts.
- **Data:** HDTF first, then their MTFB (named MTFD in the abstract): 95.04 h of news and interviews in 12 languages (English, Chinese, Spanish, French, German, Japanese, Arabic, Dutch, Russian, Italian, Thai, Vietnamese).
- **Metrics:** FVD, Sync-C, and two landmark metrics they propose: **LSE-D** (mean L2 distance over 26 MediaPipe lip landmarks between generated and real frames; note this reuses the name of the SyncNet distance but is a different quantity) and **TMDC** (Pearson correlation of five mouth-shape features over time: width, height, area, aspect ratio, openness). Real video Sync-C = 8.914.
- **Hindi:** only as an unseen language in a ranked human study (300 participants, 15 language groups of 20 native speakers). MuEx scored 5.55 / 5.00 (lip-sync / teeth, rank-weighted out of 6) against EchoMimic 5.30 / 4.45.
- **Relevance:** the TMDC and lip-landmark metrics are cheap and language-agnostic, so we adopt them. The idea of using phonemes as a language-neutral bridge informs novelty option N4. I found no code or data link in the paper text I read.

#### MuseTalk (arXiv 2410.10122; repo TMElyralab/MuseTalk)
- **Architecture (README):** works in the latent space of the frozen `ft-mse-vae`; audio from frozen **whisper-tiny** (multilingual); generator is the UNet of Stable Diffusion v1.4 with audio fused by cross-attention; **single-step latent inpainting**, so inference is one forward pass with no denoising loop. Face region 256×256.
- **Training:** stage 1 "facial abstract pretraining" with Informative Frame Sampling (pick reference frames whose pose matches the target, so the model cannot copy the mouth); stage 2 "lip-sync adversarial fine-tuning" with Dynamic Margin Sampling (choose the inpainting region to balance sync and teeth detail), plus perceptual, GAN and sync losses.
- **Speed:** 30 fps+ at 256×256 on a V100. Minimum tested GPU: RTX 3050 Ti laptop, 4 GB, fp16.
- **Training memory (README, measured on H20 96 GB):** stage 1 batch 32 ≈ 74 GB/GPU (batch 8 ≈ 32 GB); stage 2 batch 2 with grad-accum 8 ≈ 85 GB/GPU, batch 1 with grad-accum 8 ≈ 54 GB. **On A100-80GB, stage 2 must run at batch 1 with gradient accumulation 16.**
- **Licence:** code MIT; "the trained model are available for any purpose, even commercially"; dependent models (whisper, VAE, DWPose, S3FD) keep their own licences. Trained on HDTF plus a private dataset.
- **Relevance:** the main fine-tune target. Real-time, open, trainable, multilingual audio encoder.

#### LatentSync (arXiv 2412.09262; repo bytedance/LatentSync)
- **Key insight (paper):** audio-conditioned latent diffusion models learn a **shortcut**: they predict the mouth from neighbouring visual frames and ignore the audio. Adding a SyncNet loss in pixel space fixes this, but only if the SyncNet itself converged well. They study SyncNet convergence and propose **StableSyncNet** (accuracy 91% → 94% on HDTF test) and **TREPA** (temporal representation alignment) for temporal consistency.
- **Versions (README):** 1.5 adds temporal layers, "improves performance on Chinese videos", stage-2 VRAM down to 20 GB; 1.6 trains at 512×512.
- **Memory (README):** inference minimum 8 GB (1.5) / 18 GB (1.6). Training: stage1 23 GB, stage2 30 GB, stage2_efficient 20 GB, stage1_512 30 GB, stage2_512 55 GB. Inference uses 20 to 50 denoising steps, so it is offline.
- **Ships a SyncNet training script** and a pretrained StableSyncNet (94% on VoxCeleb2 and HDTF). This is our route to an Indic-trained sync expert.
- **Licence:** Apache-2.0.
- **Relevance:** strongest open offline lip-sync baseline, and the 1.5 note about Chinese is evidence that language-specific data helps this model family.

#### Live Avatar (arXiv 2512.04677; repo Alibaba-Quark/LiveAvatar; ECCV 2026 spotlight per README)
- **What:** distils a pretrained bidirectional 14B video diffusion model (base: Wan2.2-S2V-14B) into a **causal, few-step (4-step) streaming** model; adds long-horizon strategies against identity drift (stable past 10,000 s); **Timestep-forcing Pipeline Parallelism** puts one denoising timestep on each GPU so the sequential chain becomes a pipeline. **45 FPS, time-to-first-frame 1.21 s on 5 H800s.** Introduces GenBench for long-form evaluation.
- **Repo status:** inference code and weights released (Apache-2.0 code, Apache-2.0 weights on Hugging Face `Quark-Vision/Live-Avatar`). Real-time path needs 5 GPUs with ≥80 GB; single 80 GB GPU works offline; FP8 allows 48 GB GPUs. **Training code is still unchecked in their TODO list.**
- **Relevance:** the strongest streaming baseline we can evaluate offline on one 80 GB GPU. We cannot fine-tune it.

#### Streaming distillation work from 2026
The 2026 literature converges on one recipe and one failure mode.

**Recipe.** Take a bidirectional (full-sequence) audio-to-video diffusion teacher. Make a causal student that generates chunk by chunk, conditioned on its own previous outputs ("self forcing", which removes the train/test mismatch called exposure bias). Reduce steps with **Distribution Matching Distillation (DMD)**, which trains the student so its output distribution matches the teacher's.

**Failure mode.** DMD minimises a reverse KL divergence, which is mode-seeking: the student collapses to low-motion outputs. For avatars this shows up as stiff heads and damped mouths.

| Paper | Contribution | Key number |
|---|---|---|
| **Lip Forcing** (2606.11180) | First autoregressive diffusion method for video-to-video lip-sync. Distils a 14B teacher into 1.3B and 14B causal students. Finds a CFG trade-off (no-CFG favours identity fidelity, CFG favours sync in a mid-trajectory band), adds Sync-Window DMD and a **SyncNet reward**. | 1.3B student 31 FPS, 2 steps, no CFG |
| **DynaForcing** (2608.17707) | Names "dynamic collapse" in self-forcing DMD; fixes it with hybrid forcing (anchor rollouts to real dynamics), a motion reward, and reference perturbation. Also cuts self-forcing GPU footprint by over 10× via graph pruning and gradient replay. | Sync-C 7.03 → 7.68 |
| **Routed Forcing** (2609.30963) | Collapse is region-dependent: body regions lose most diversity, the mouth region loses little. Applies real-data supervision to the person region at high noise, keeps DMD on mouth and background. | dynamics up to +45% |
| **Decoupled Self-Forcing** (2609.10317) | Generate low-dimensional motion latents with a small causal transformer, then render with a distilled diffusion renderer. | 15.4 FPS, 1.3 s latency |
| **SoulX-FlashHead** (2602.07449) | 1.3B streaming talking head. Weights released (Lite and Pro), training code and pretrained checkpoint not released. **Audio encoder: wav2vec2-base-960h (English LibriSpeech).** | Lite 96 FPS on one RTX 4090; Pro 10.8 FPS on one 4090 |
| **SoulX-FlashTalk** (2512.23379) | 14B, self-correcting bidirectional distillation. Inference > 64 GB VRAM. | real-time on 8×H800 |
| **AvatarForcing** (2603.14331) | One-step streaming via local-future sliding-window denoising. | one step |
| **AVTR-1** (2609.22913) | Open stack for interactive avatars around a 153M autoregressive flow-matching motion model. | 153M params |
| **No Distillation Needed** (2610.11070) | Argues audio-to-face motion is low-dimensional enough that a single-pass GAN suffices if noise is shaped correctly. | single pass |

**What this means for us.** Distilling a large teacher on our budget is out of reach (teachers are 14B). But two findings transfer: (a) the mouth region survives distillation better than the body, so a lip-sync benchmark is a fair test of streaming models; (b) every streaming system above was trained and evaluated on Chinese/English data. Our benchmark is the first place their Indian-language behaviour can be measured.

### 1.3 Evaluation literature

- **SyncNet / LSE-C / LSE-D** ("Out of time", Chung and Zisserman 2016; repo joonson/syncnet_python, MIT licence). Two-stream network over 5-frame mouth crops and 0.2 s MFCC windows, trained on BBC television (English). Sync-D is the minimum audio-video embedding distance over offsets ±15 frames; Sync-C (confidence) is median distance minus minimum distance. Wav2Lip (2008.10010) popularised them as LSE-D and LSE-C.
- **PVSync** (2610.09223): human rankings of 13 models (1,620 ratings, 180 blind raters): LSE-C Spearman 0.34, PVSync 0.83. PVSync combines window-level contrastive sync with a phoneme-level loss that aligns same-viseme audio and video spans across clips, using forced alignment (MFA, English) and 8 viseme classes. Also builds a label-free benchmark: pair every video phone span with audio spans from other speakers, "good" if the viseme class matches. Code not yet released. **We can rebuild this benchmark for Indic languages** with a multilingual forced aligner (N3).
- **THEval** (2511.04520): 8 metrics over quality, naturalness, synchronisation; 85,000 videos from 17 models; finds models good at lip-sync but weak at expressiveness.
- **Temporally-aligned evaluation** (2606.01031): 20 methods, 15 metrics, Soft-DTW sequence alignment. Lists **cross-lingual audio** as an unexplored stress factor in its limitations.
- **Content bias in FVD** (Ge et al., CVPR 2024): I3D-based FVD is sensitive to per-frame content more than motion; a self-supervised video encoder (VideoMAE-v2) gives a motion-sensitive variant. Relevant because talking-head videos have near-identical content and differ mainly in motion.
- **PSP** (2604.25476, Indic TTS accent benchmark): measures **retroflex collapse** in TTS; collapse rises Hindi ≈1% < Telugu ≈40% < Tamil ≈68%. Evidence that Dravidian phonology stresses English-centric speech models, a useful prior for our Tamil/Telugu hypotheses.

### 1.4 Benchmark-existence search (the "search hard" item)

Queries run across a research-paper index (arXiv, PubMed, bioRxiv), general web search, a developer index (GitHub READMEs, issues), and Hugging Face. Queries included: Indian languages talking head benchmark; Hindi/Tamil/Telugu lip sync dataset; Hinglish or code-mixed talking face; Indic dubbing lip sync; Hindi lip reading audio-visual corpus; IIIT Hyderabad CVIT Indian language lip sync dataset; multilingual SyncNet bias.

| Candidate | Covers | Why it does not pre-empt us |
|---|---|---|
| MultiTalk (2406.14272) | 20 languages incl. **Hindi 24.41 h**; no Tamil, Telugu | 3D mesh task; in-the-wild YouTube; evaluated on 4 languages (En, It, Fr, El); AVLR metric relies on MuAViC lip-readers, which have no Hindi model |
| TalkVid / TalkVid-Bench (2508.13618) | 15 languages incl. Hindi | ~a dozen Hindi test clips; no Tamil, Telugu, Hinglish; no Indic-specific analysis |
| MuEx / MTFB (2510.06612) | 12 languages; Hindi as zero-shot human study | Hindi absent from data; no release found |
| IIT Madras lecture dubbing pipeline (2211.01338) + `smtiitm/generate_lipsync_videos` | NPTEL English lectures dubbed into 9 Indian languages; MOS for Hindi and Tamil (reported 4.09 overall and 3.74 lip-sync) | A production pipeline, with no released benchmark or metric study. Important related work and potential collaborators (same NPTEL ecosystem). |
| CVIT "Towards automatic face-to-face translation" (LipGAN era) | 2.5 h Hindi AV corpus | Not publicly released (per CVIT project page) |
| Wav2Lip for Indian languages (ResearchGate 391001849) | En → Ta/Hi/Bn/Te translation demo | System demo, no benchmark |
| HAV-DF (2411.15457) | Hindi audio-video deepfakes incl. lip-sync fakes | Detection dataset, no generation benchmark |
| Vaani (2603.28714), IndicVoices (2403.01926) | Massive Indic speech | Audio only (Vaani pairs speech with images, not faces) |
| BabelFake (2610.06339) | Multilingual AV deepfake | 5 European languages |
| TrueFan "Lip Sync Accuracy Benchmark India 2026" (blog) | Hindi/Tamil/Telugu dubbing vendors | Vendor marketing, no public data or method |

**Conclusion: the plan stands, with the claim scoped as in Section 0.2.** Re-run this search in Week 18 (before submission) because the field moves monthly; set an arXiv alert for "talking head" AND (Hindi OR Tamil OR Telugu OR Indic).

---

## 2. Data plan

### 2.1 Sources and their constraints

| Source | Licence / basis | What it gives | Main problem |
|---|---|---|---|
| **NPTEL natively taught Hindi courses** (e.g. Signals and Systems in Hindi, IIT Mandi / IISER Bhopal; IIT Kanpur's six Hindi courses; Machine Learning in Hindi, IIIT Delhi) | CC BY-NC-SA (site footer) | Hindi and naturally code-mixed Hinglish teaching speech | Faculty often small in frame, at a board, or in picture-in-picture over slides |
| **NPTEL English courses by Indian faculty** | CC BY-NC-SA | Indian-English control condition; same-speaker pairs when a professor also teaches in Hindi | Same framing problem |
| **NPTEL dubbed tracks** (11 languages; subtitles, transcripts, some dubbed audio) | CC BY-NC-SA | A cross-lingual **dubbing track**: real English lecture video + real Hindi/Tamil/Telugu dubbed audio | Audio does not match lips, so never use as ground truth or training data |
| **Consented recordings** (Plaksha plus partner colleges in Tamil Nadu, Andhra Pradesh, Telangana) | Signed consent (Section 2.6) | Clean, frontal, 1080p, same-speaker multilingual pairs, phonetically balanced script | Recruitment effort; this is the critical path for Tamil and Telugu |
| **YouTube videos with the Creative Commons (CC BY) licence flag**, Tamil and Telugu teaching channels | CC BY | Extra Tamil/Telugu training hours | Heterogeneous quality; verify licence per video and store proof |
| **MultiTalk Hindi subset** (24.41 h) | YouTube IDs, research use | Extra Hindi training data | Licence unclear for redistribution; use for training only, never in our released test set |

Notes on NPTEL licensing:
- ShareAlike means any released clips derived from NPTEL must also be CC BY-NC-SA, so release the benchmark under CC BY-NC-SA 4.0. The NC term blocks commercial use of the benchmark, which suits a research release.
- The CC licence covers copyright. A professor's face and voice are still personal data. Recommendation: (a) email NPTEL (IIT Madras) before release describing the use and offering a faculty opt-out; (b) never publish synthetic videos of NPTEL faculty in figures or demos; use consented speakers for every visual example; (c) download through NPTEL's own course download links where available, and record the source URL and timestamp for every clip.

### 2.2 Size targets per language

Test set first, because the benchmark is the main contribution. Training data exists to show that fine-tuning closes the gap.

| Split | Hindi | Hinglish | Tamil | Telugu | Indian English (control) |
|---|---|---|---|---|---|
| **Test clips (5 to 10 s)** | 300 | 300 | 300 | 300 | 300 |
| Test speakers (disjoint from train) | ≥ 60 | ≥ 60 | ≥ 40 | ≥ 40 | ≥ 60 |
| Long-form test (60 s, for streaming/drift) | 50 | 50 | 50 | 50 | 50 |
| Human-rated subset | 40 | 40 | 40 | 40 | 40 |
| **Train hours, minimum** | 60 h | 30 h | 15 h | 15 h | 60 h |
| **Train hours, target** | 120 h | 60 h | 40 h | 40 h | 100 h |
| Main source | NPTEL Hindi + MultiTalk Hindi + consented | NPTEL Hindi (code-mixed portions) + consented | Consented + CC BY YouTube | Consented + CC BY YouTube | NPTEL English |

Reasoning:
- **300 test clips per language**: TalkVid-Bench used 500 clips in total; 300 per language gives per-language FVD estimates and lets a paired test detect a 0.3 Sync-C difference **[estimate: Sync-C per-clip standard deviation is typically ~1.5 to 2 on real data; with paired differences sd ≈ 1.5 and n = 300, the standard error is ~0.09, so 0.3 is above 3 standard errors]**.
- **Train target ≈ 360 h total** puts us above TalkVid-Core (160 h), which was enough to move V-Express measurably.
- **Hinglish is defined by measurement**, using the Code-Mixing Index (CMI, Das and Gambäck 2014) computed from word-level language ID on the transcript. Proposed thresholds: Hindi if CMI < 10; Hinglish if CMI ≥ 20; drop 10 to 20 from the test set to keep categories clean.
- **Consented recording yield [estimate]:** 25 minutes per speaker yields ~15 usable minutes after filtering. 40 test speakers plus 40 train speakers per Dravidian language gives 80 × 15 min = 20 h per language. Reaching the 40 h target needs CC BY YouTube data on top.

### 2.3 Consented recording protocol

Per speaker, one 30-minute session (seated, tripod phone at 1080p, 25 or 30 fps, lavalier mic, plain background, face 30 to 40% of frame height):
1. **Read script (8 min):** phonetically balanced sentences in their L1, written to over-sample bilabials (/p b m pʰ bʰ/), labiodentals (/f ʋ/), rounded vowels (/u o/), retroflexes, and for Tamil the retroflex approximant /ɻ/ (ழ).
2. **Teach (12 min):** explain any topic they know (a school or college concept) to camera, in their L1, as they would to a junior student. This is the "teaching speech" core.
3. **Code-mixed teach (5 min):** same topic, mixing English terms naturally.
4. **English (5 min):** short English explanation. Gives same-speaker pairs for the scorer-bias test (Section 3.3).

### 2.4 Filtering pipeline

Order matters: run cheap filters first so expensive GPU filters see fewer hours.

| Stage | Tool | Rule | Notes |
|---|---|---|---|
| 0. Source triage | NPTEL metadata, manual | Keep natively taught courses; tag dubbed tracks separately | Dubbed audio goes only to the dubbing track |
| 1. Re-encode, resample | ffmpeg | H.264, 25 fps, audio 16 kHz mono | 25 fps matches MuseTalk, SyncNet and TalkVid |
| 2. Shot detection | PySceneDetect (content detector) | Split at cuts; drop shots < 5 s | TalkVid rule |
| 3. Face presence and size | InsightFace RetinaFace or S3FD (used by syncnet_python) | Exactly one face in ≥ 95% of frames; face box short side ≥ 192 px for train, ≥ 256 px for test | NPTEL attrition is expected to be high here **[estimate: 70 to 90% of raw hours removed, because of slide-only and board segments]** |
| 4. Face track continuity | IoU tracking | IoU > 0.5 frame to frame; no track breaks | Removes camera switches PySceneDetect misses |
| 5. Pose | MediaPipe Face Mesh head pose | |yaw| < 30°, |pitch| < 25° on ≥ 90% of frames | Teachers turn to the board often |
| 6. Mouth visibility | MediaPipe 478 landmarks + occlusion check | All lip landmarks in frame; no hand/microphone over mouth | Use TalkVid's completeness rule |
| 7. Audio quality | Silero VAD, DNSMOS, pyannote diarisation | Speech ≥ 60% of clip; DNSMOS overall ≥ 3.0; single speaker; no music | Lecture halls echo; DNSMOS catches it |
| 8. **AV sync filter** | syncnet_python offset and confidence per 1 s window | Offset stable (same value ±1 frame across ≥ 80% of windows); shift audio to the detected offset; **confidence threshold set per language** (see note) | See the circularity note below |
| 9. Visual quality | DOVER | ≥ 7.0 (TalkVid) | Run only on survivors |
| 10. Motion | CoTracker ratio | [0.85, 0.999] (TalkVid) | Run only on survivors |
| 11. Transcript and language tags | Whisper large-v3 or AI4Bharat IndicConformer; word-level LID | Compute CMI; assign Hindi / Hinglish | Keep transcripts; needed for metrics |
| 12. Forced alignment | torchaudio MMS_FA (uroman romanisation, 1,100+ languages) | Character/phone timestamps | Needed for the bilabial metric and N3 |
| 13. Speaker-disjoint split | Course ID + ArcFace face-embedding clustering + speaker ID | No test speaker or course appears in train | Prevents identity leakage |
| 14. Human spot check | 2 annotators | 100 borderline clips per filter, blind, Cohen's kappa | Mirrors TalkVid's validation, gives a citable reliability number |

**Circularity note on the sync filter (important).** If SyncNet scores real Hindi lower than real English, a single global confidence threshold removes more Hindi clips, and the benchmark itself becomes biased by the scorer we want to audit. Mitigation: (1) filter mainly on *offset stability*, which measures whether audio and video are aligned, rather than on absolute confidence; (2) if a confidence floor is used, set it at the same percentile within each language (for example the 10th percentile of that language's consented-recording distribution, where sync is known to be correct); (3) report filter pass rates per language as a table in the paper.

### 2.5 Storage and release format
- **[estimate]** 2,000 raw hours of 1080p lecture video at ~1.5 GB/h ≈ 3 TB; filtered clips at 512 px ≈ 300 GB.
- Release: consented clips as files (only for speakers who opted in to tier B below); NPTEL clips as source URL + timestamps + a reproduction script, plus files under CC BY-NC-SA; CC BY YouTube clips as IDs + timestamps; evaluation code under MIT/Apache-2.0; gated download with a research-use agreement (TalkVid uses the same model).

### 2.6 Consent form text (English master; translate to Hindi, Tamil, Telugu and back-translate before IRB submission)

> **Consent to participate in the IndicTalk research recording study**
>
> **Who is running this study.** [Student name], B.Tech CSAI, Plaksha University, supervised by [Faculty name(s)], [email], [phone]. Ethics approval: Plaksha University Institutional Review Board, approval number [__].
>
> **Purpose.** We are building a research benchmark to measure how well computer systems generate videos of a person speaking with lip movements that match their speech, in Hindi, Tamil, Telugu, English and mixed Hindi-English. Today these systems work best for English. We want to measure and reduce that gap.
>
> **What you will do.** You will be video and audio recorded for about 30 minutes while you (1) read short sentences aloud, (2) explain a topic of your choice as if teaching a student, in your own language, (3) explain it again mixing English words, and (4) speak briefly in English. You may skip any part, pause, or stop at any time.
>
> **What we will record.** Your face, upper body and voice; the words you speak; and, only if you choose to share them, your age range, gender, first language, and home state. We will not record your name in the data files. Your recording is stored under a code number.
>
> **How your recording will be used.** Please tick each item you agree to. Item A is required to take part; the others are optional and saying no to them will not affect your payment.
>
> - [ ] **A. Research use (required).** My recording may be used by the research team to train and test computer models for research, and to compute statistics reported in research papers.
> - [ ] **B. Public research release.** My recording may be included in a dataset released to other researchers under a non-commercial research licence (Creative Commons BY-NC-SA 4.0), downloadable after they agree to research-only terms.
> - [ ] **C. Synthetic videos of me for research.** My photo or video may be used as the starting image for computer-generated videos that show my face saying words I did not say, for research testing only.
> - [ ] **D. Synthetic videos of me in publications.** Computer-generated videos or images of me may appear in research papers, presentations, or demonstration videos.
> - [ ] **E. Future contact.** You may contact me about future studies.
>
> **Risks.** Videos of your face and voice could, if misused by others, be used to make fake videos of you. To reduce this risk we store data on encrypted university servers, release data only to researchers who accept research-only terms that forbid creating misleading content, and never release your name. No method can remove this risk entirely, especially for item B, so please consider it before ticking B, C or D.
>
> **Benefits.** No direct benefit to you. The study aims to make educational technology work better in Indian languages.
>
> **Payment.** ₹[amount] for the session, paid even if you stop early.
>
> **Withdrawal.** You may withdraw at any time by emailing [email] with your code number. Before public release, we will delete your recording. After public release, we will remove it from all future versions and our download servers within 30 days, but we cannot recall copies that other researchers have already downloaded.
>
> **Data protection.** Your data is processed under India's Digital Personal Data Protection Act, 2023 and its Rules. Raw recordings will be kept for [5] years after the study ends, then deleted, unless you agreed to item B. You may ask to see, correct, or delete your data. Grievances: [IRB contact / data protection contact].
>
> **Eligibility.** You must be 18 or older.
>
> I have read (or had read to me) this form in a language I understand, had my questions answered, and agree to take part.
>
> Name: ________ Signature: ________ Date: ________ Code number: ________
> Researcher signature: ________

### 2.7 Benchmark tracks
1. **Reconstruction (video-to-video):** given a clip and its own audio, regenerate the mouth. Has ground truth, so all metrics apply.
2. **Reconstruction (image-to-video):** given the first frame and the clip's audio, generate the video. Has ground truth for landmark and FVD metrics.
3. **Cross-speaker dubbing:** drive a consented speaker's video with another speaker's audio in the same language. No ground truth; sync metrics and human ratings only.
4. **NPTEL cross-lingual dubbing:** English lecture video + NPTEL's own dubbed Indic audio. No ground truth; sync and human ratings. Directly matches a real deployment (NPTEL's translation programme).
5. **Long-form (60 s):** identity drift and sync stability over time, for streaming models.

---

## 3. Metrics

### 3.1 Metric set

| Family | Metric | Definition (enough to reimplement) | Tracks | Implementation |
|---|---|---|---|---|
| Sync | **LSE-C / Sync-C** ↑ | SyncNet confidence: for each 5-frame window, compute audio-video embedding distance at offsets −15..+15; confidence = median distance − minimum distance; average over windows | all | joonson/syncnet_python (MIT), exactly the Wav2Lip evaluation script so numbers are comparable |
| Sync | **LSE-D / Sync-D** ↓ | Minimum distance in the above, averaged | all | same |
| Sync | **Offset error** ↓ | |detected offset| in frames; real data should give 0 to 1 | all | same |
| Sync | **ΔSync (relative)** | Sync-C(generated) / Sync-C(real) on the same clip | 1, 2 | Removes per-clip and per-language scorer offsets |
| Sync | **StableSyncNet score** | LatentSync's SyncNet as a second scorer | all | bytedance/LatentSync (Apache-2.0) |
| Sync | **IndicSync score** | SyncNet retrained on IndicTalk train speakers only, evaluated on test speakers | all | LatentSync SyncNet training script; never used as a training loss for evaluated models |
| Geometry | **LMD** ↓ | Mean L2 distance between generated and real mouth landmarks (MediaPipe lip points), after aligning faces and normalising by inter-ocular distance | 1, 2 | MediaPipe Face Mesh |
| Geometry | **TMDC** ↑ | Mean Pearson correlation over time of 5 mouth features (width, height, area, width/height, height/width) between generated and real | 1, 2 | as in MuEx |
| Articulation | **Bilabial closure accuracy (BCA)** ↑ | For every forced-aligned /p b m pʰ bʰ/ segment, check that normalised lip aperture reaches below a threshold calibrated on real videos (threshold = 95th percentile of real minimum aperture during bilabials); BCA = fraction of segments that close | all | MMS_FA + MediaPipe. New, language-agnostic, readable by reviewers ("the lips never closed for /p/") |
| Visual | **FID** ↓, **FVD** ↓ | Fréchet distances on per-frame Inception features and on 16-frame I3D clip features; also FVD with VideoMAE-v2 features (content-debiased) | all | StyleGAN-V FVD implementation; report bootstrap 95% CI because 300 clips is small |
| Visual | **CSIM** ↑ | ArcFace cosine similarity between generated frames and reference identity | all | insightface |
| Long-form | Sync-C and CSIM per 10 s bin, slope over 60 s | drift measure | 5 | |
| Speed | FPS, time-to-first-frame, peak VRAM | measured on one A100-80GB, batch 1 | all | |
| Human | MOS lip-sync, MOS naturalness, pairwise preference | Section 3.2 | all | |

### 3.2 Blind native-speaker rating protocol

**Raters.** Per language, 25 native speakers (Hinglish raters: Hindi L1 speakers fluent in English). MuEx used 20 per language; 25 leaves room for exclusions. Screen with a 2-minute language check (read and answer 3 questions in that language). Recruit via university networks in Punjab/Delhi (Hindi), Tamil Nadu (Tamil), AP/Telangana (Telugu). Pay ₹400 to ₹500 for a 40-minute session **[estimate of a fair local rate]**.

**Stimuli.** Per language: 40 test clips × (6 systems + real video) = 280 videos, plus 20 catch trials (real video with audio shifted by 8 frames, which humans reliably notice). Each rater sees ~90 videos (balanced incomplete block design so each video gets ≥ 7 ratings).

**Questions (shown in the rater's language, with English alongside).**
1. Lip-sync: "How well do the lip movements match the speech?" 1 (not at all) to 5 (perfectly).
2. Naturalness: "How natural does this person look while speaking?" 1 to 5.
3. Pairwise (separate block, for the headline claim only): our fine-tuned model vs the best baseline, side by side, randomised left/right: "In which video do the lips match the speech better?" (forced choice).

**Blinding and controls.** No system names; random order per rater; real videos included as an upper anchor; catch trials; raters who rate ≥ 3 of 5 sampled catch trials at 4 or 5 are excluded (decide this rule before data collection and pre-register it on OSF).

**Analysis.** Linear mixed model: rating ~ system × language + (1 | rater) + (1 | clip). Report MOS with 95% CI (bootstrap over raters and clips), pairwise preference with a binomial test and Bradley-Terry scores, and inter-rater reliability with Krippendorff's alpha (ordinal). Holm correction across languages.

**Metric validation (feeds the bias test).** For each language, compute Spearman correlation between each automatic metric and mean human lip-sync rating, at system level and clip level. This is the direct comparison to PVSync's 0.34 for English.

### 3.3 Test: is the standard sync scorer biased on Hindi?

**Question.** Does SyncNet give systematically lower or noisier scores to correctly synchronised Hindi (and Tamil, Telugu, Hinglish) speech than to correctly synchronised English, after removing non-language causes?

**Why it could be biased (mechanism).** SyncNet learned which mouth shapes go with which sounds from English television. Sounds frequent in Hindi but rare or absent in English (aspirated stops, retroflex stops, dental vs alveolar contrast, nasalised vowels) may map to embeddings it never learned to match, giving lower confidence even when sync is perfect. Speaking rate and prosody also differ by language.

**Design.**
1. **Data:** real, verified-in-sync clips only. Primary set: consented speakers who recorded both English and their L1 (within-speaker pairs remove face, camera, lighting and microphone differences). Secondary set: NPTEL professors who teach in both English and Hindi.
2. **Covariates:** face size (px), DOVER score, speaking rate (syllables/s from forced alignment), mouth-opening variance, head-pose variance, DNSMOS.
3. **Test A, score gap:** mixed model Sync-C ~ language + covariates + (1 | speaker). The language coefficient (Hindi minus English) with 95% CI is the bias estimate. Repeat for Sync-D, StableSyncNet, IndicSync.
4. **Test B, offset recovery:** shift audio by k ∈ {−10..+10} frames; accuracy of recovering k within ±1 frame, per language. A biased scorer recovers offsets less reliably.
5. **Test C, discrimination:** AUC for separating in-sync clips from (i) 5-frame-shifted and (ii) same-speaker different-sentence audio, per language.
6. **Test D, human alignment:** from Section 3.2, per-language Spearman between Sync-C and human lip-sync ratings on generated videos.
7. **Test E, phone-level:** average SyncNet window confidence grouped by the dominant phone class in the window (bilabial, retroflex, aspirated, vowel). Shows *which* sounds drive any gap.

**Decision rule (pre-register).** Call the scorer biased for a language if Test A's gap is significant (CI excludes 0) **and** at least one of Tests B, C, D is worse for that language than for English by a margin larger than its bootstrap CI. If biased: the benchmark reports ΔSync and IndicSync as primary sync metrics, and raw LSE-C as secondary. If unbiased: report that as a validated result (still useful: it licenses LSE-C for Indian languages).

**Cost:** about 3 GPU-days (scoring is cheap; IndicSync training dominates). This is the core of the Interspeech paper.

---

## 4. Baselines and fine-tunes

### 4.1 Baselines (evaluate pretrained, no training)

| Model | Repo | Code licence | Weights licence | Type, speed | Inference VRAM | Audio encoder | Trainable by us |
|---|---|---|---|---|---|---|---|
| Wav2Lip | Rudrabha/Wav2Lip | Research/academic/personal only (README: "any form of commercial use is strictly prohibited"; trained on LRS2) | same | GAN, V2V, fast, 96 px mouth | few GB | mel-spectrogram CNN | Yes (training code) |
| MuseTalk 1.5 | TMElyralab/MuseTalk | MIT | "any purpose, even commercially" | single-step latent inpainting, V2V, **30 fps+ on V100** | 4 GB fp16 minimum | whisper-tiny | **Yes** |
| LatentSync 1.6 | bytedance/LatentSync | Apache-2.0 | Apache-2.0 (HF) | latent diffusion, V2V, 20 to 50 steps, offline, 512 px | 18 GB (1.6), 8 GB (1.5) | Whisper | **Yes** |
| V-Express (TalkVid recipe) | tencent-ailab/V-Express; FreedomIntelligence/TalkVid | code academic and commercial; checkpoints "non-commercial research purposes" | research only | diffusion, I2V, slow (README: 31 s of audio takes 2,617 s on a V100) | ~8 GB (V100 test) | wav2vec2-base-960h | Yes (TalkVid released training code) |
| Ditto | antgroup/ditto-talkinghead | Apache-2.0 | Apache-2.0 (HF `digital-avatar/ditto-talkinghead`) | motion-space diffusion, I2V, real-time with TensorRT, online streaming config | runs on A100 (README tested) | HuBERT | Yes (`train` branch since Nov 2025) |
| SoulX-FlashHead 1.3B | Soul-AILab/SoulX-FlashHead | Apache-2.0 | HF card says "other" (read the terms before use) | streaming I2V; Lite 96 FPS / Pro 10.8 FPS on one 4090 | fits a 24 GB 4090 | **wav2vec2-base-960h (English)** | No (inference only) |
| Live Avatar 14B | Alibaba-Quark/LiveAvatar | Apache-2.0 | Apache-2.0 | streaming I2V; 45 FPS on 5×H800; offline on 1×80 GB | 80 GB (48 GB with FP8) | Wan2.2-S2V audio path | No (training code not released) |

Optional extra if time allows: SoulX-FlashTalk 14B (Apache-2.0, > 64 GB VRAM, 40 GB with CPU offload).

### 4.2 Compute anchor and estimation method

Anchor (TalkVid): one V-Express fine-tune = 165k steps at 512², 160 h of data, **3 days × 4 A100 = 12 A100-days**.

Method for every run: **GPU-days = steps × seconds per step × GPUs ÷ 86,400.** Seconds per step is unknown until measured, so Week 3 runs a 2-hour throughput probe per model (job `probe_*` in PLAN.md) and replaces the planning numbers below. The planning numbers are set by comparing each model's per-step cost to V-Express:
- MuseTalk: 256² faces (one quarter of the latent area of 512²), one UNet without a ReferenceNet, single-step, so stage 1 is far cheaper per step than V-Express; stage 2 decodes several frames through the VAE for sync and GAN losses and fills an 80 GB card at batch 1. **[estimate: ~2/3 of the V-Express anchor]**
- LatentSync 1.6 at 512²: diffusion UNet plus pixel-space SyncNet, LPIPS and TREPA losses, 55 GB at stage 2. **[estimate: same order as the anchor]**
- Wav2Lip: README says the generator trains in "< 1 day" without the visual discriminator and "~2 days" with it (single GPU, LRS2). **[estimate: 3 GPU-days including our SyncNet expert]**

### 4.3 Run list with GPU memory and GPU-days (A100-80GB)

| ID | Run | Data | GPUs × days | A100-days | Peak VRAM / GPU | Priority |
|---|---|---|---|---|---|---|
| P0 | Preprocessing (detection, SyncNet, DOVER, CoTracker, ASR, alignment) on ~2,000 raw h | raw | spread | **12 [estimate: TalkVid RTFs scaled to our hours, with cheap-first cascade]** | < 24 GB (any GPU) | must |
| E0 | Evaluate 7 pretrained baselines on full test (1,500 clips + 250 long-form) | test | spread | **8** (V-Express ~1.6 on a 500-clip subset; Live Avatar ~1.5; others < 1 each) **[estimate]** | up to 80 GB (Live Avatar) | must |
| S1 | IndicSync: train SyncNet on IndicTalk-train speakers (scorer only) | train | 2 × 1.5 | **3** | ~20 GB | must |
| S2 | StableSyncNet fine-tune on Indic data (supervision for L1) | train | 2 × 1.5 | **3** | ~20 GB | must |
| M1 | **MuseTalk 1.5 full fine-tune** (stage 1 then stage 2, bs 1 × grad-accum 16 in stage 2) | train (all langs) | 4 × 2 | **8** | ~74 GB stage 1 (bs 32), ~54 GB stage 2 | must |
| M1b | M1, second seed | train | 4 × 2 | **8** | as M1 | must (for error bars) |
| M2 | MuseTalk stage 2 only (cheap ablation: is adversarial sync fine-tuning enough?) | train | 4 × 1 | **4** | ~54 GB | should |
| M3 | MuseTalk with whisper-small encoder (N2) | train | 4 × 2 | **8** | ~60 to 80 GB | should |
| M4 | MuseTalk with an Indic speech encoder (IndicWav2Vec or MMS-300m) (N2) | train | 4 × 2 | **8** | ~60 to 80 GB | should |
| M5 | Per-language data ablation: M1 trained without Tamil/Telugu (does Dravidian data matter?) | train | 4 × 2 | **8** | as M1 | could |
| L1 | LatentSync 1.6 stage2_512 fine-tune with S2 SyncNet | train | 4 × 3 | **12** | 55 GB | should |
| W1 | Wav2Lip: expert SyncNet + HQ generator on Indic data | train | 1 × 3 | **3** | < 16 GB | could |
| D1 | Ditto motion DiT fine-tune | train | 2 × 1.5 | **3** | < 40 GB **[estimate]** | could |
| V1 | V-Express with the TalkVid recipe on IndicTalk-train (direct comparison to TalkVid) | train | 4 × 3 | **12** (anchor) | < 80 GB | could |
| E1 | Evaluate all fine-tuned models | test | spread | **3** | | must |

| Bundle | A100-days |
|---|---|
| Must (P0, E0, S1, S2, M1, M1b, E1) | **45** |
| Must + should (adds M2, M3, M4, L1) | **77** |
| Everything | **103** |
| Everything + 20% contingency | **~124** |
| Interspeech-only path (P0 on Hindi/English subset ~6, E0 on 4 baselines ~3, S1 3) | **~12** |

If the cluster has H100s, divide by ~2 to 2.5 for bf16 training **[estimate]**. If it only has 40 GB A100s or L40S (48 GB): MuseTalk stage 1 drops to batch 8 to 12 (≈ 32 to 45 GB per README), stage 2 at batch 1 (54 GB) will not fit on 40 GB, so M1 needs 48 GB+ cards or 8-bit Adam plus gradient checkpointing; Live Avatar needs FP8 on 48 GB.

### 4.4 Why MuseTalk is the fine-tune to lead the benchmark

- It meets "open" (MIT, weights for any purpose) and "real-time" (30 fps+ on a V100, so comfortably real-time on an A100 or 4090) at once; no other model in the table does both with training code.
- Its audio encoder is already multilingual, so fine-tuning tests the generator and the sync expert rather than an encoder that never heard Indic phonemes.
- Its two-stage recipe lets us separate "learn Indic faces and mouth shapes" (stage 1) from "learn sharp sync" (stage 2) in ablations M1 vs M2.
- Fallback if MuseTalk fine-tuning fails to beat LatentSync: report LatentSync-Indic (L1) as the quality leader and MuseTalk-Indic as the real-time leader. That is still a clean "leads the real-time category" claim.

---

## 5. Novelty options beyond the benchmark

Ranked by expected value = chance of a clear result ÷ effort. Effort counts person-weeks for one student plus GPU-days.

| Rank | Option | What exactly | Effort | Chance of a clear result | Why |
|---|---|---|---|---|---|
| **1** | **N1. Scorer-bias audit + language-calibrated sync metric** | Section 3.3 tests A to E; release ΔSync and IndicSync | 2 to 3 weeks, ~3 GPU-days | **High** | Either outcome is publishable. Within-speaker design is clean. This alone is the Interspeech paper. |
| **2** | **N3. Indic articulation benchmark and BCA metric** | Port PVSync's label-free viseme-pair benchmark to Hindi/Tamil/Telugu using MMS forced alignment; add bilabial closure accuracy | 2 weeks, ~1 GPU-day | **High** | Uses data we already have; produces readable failure examples ("lips never close for /pʰ/") that reviewers like. |
| **3** | **N2. Audio front-end ablation** | Same MuseTalk recipe with whisper-tiny vs whisper-small vs an Indic encoder; plus pretrained-model analysis: models with English-only wav2vec2 (V-Express, FlashHead) vs Whisper-based (MuseTalk, LatentSync) | 3 weeks, ~16 GPU-days (M3, M4) | **Medium-high** | A controlled ablation with a mechanistic story. Risk: differences may be small after fine-tuning. |
| 4 | N5. Code-switching analysis | Measure sync and BCA in ±0.5 s windows around Hindi↔English switch points (word-level LID) vs elsewhere | 1 week, ~0 GPU-days | Medium | Cheap and novel; may find no effect, which is a short paragraph rather than a contribution. |
| 5 | N7. NPTEL dubbing track | Evaluate all models on English lecture video + NPTEL's dubbed Indic audio; human ratings | 1 to 2 weeks, ~2 GPU-days | High (as a benchmark component), low (as a standalone contribution) | Ties the paper to a real deployment of 20,000+ translated hours. |
| 6 | N4. Phoneme-aware sync loss | Add a bilabial-closure loss (from forced alignment) or IndicSync loss to MuseTalk stage 2 | 3 to 4 weeks, ~10 GPU-days | Medium | Needs N3 first; risk of overfitting to our own metric, so evaluate with human ratings. |
| 7 | N8. Long-form drift in streaming models | 60 s generation; sync and identity slope over time, by language | 1 to 2 weeks, ~3 GPU-days | Medium | Interesting for streaming models; three of the streaming baselines are inference-only, so analysis only. |
| 8 | N6. Distil an Indic-fine-tuned teacher into a streaming student | Apply self-forcing / DMD to LatentSync-Indic | 8+ weeks, 40+ GPU-days | Low by March | 2026 papers use 14B teachers and multi-node clusters; out of scope. List as future work. |

**Recommended package.** ICCV paper = benchmark (tracks 1 to 5) + N1 + N3 + MuseTalk-Indic (M1) + N2. Interspeech paper = N1 + human protocol + N5, on Hindi/Hinglish/English (Tamil/Telugu if the recordings are ready). Keep the two papers' contributions distinct (see dual-submission note in PLAN.md).

---

## 6. Risks

| Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|
| Too few usable NPTEL Hindi hours after face-size filtering | High | Training data short | MultiTalk Hindi (train only), consented recordings, CC BY YouTube; lower train minimum to 60 h |
| Tamil/Telugu recruitment slow | High | Benchmark incomplete for 2 of 4 languages | Start IRB and partner outreach in Week 1; remote recording kit (phone + clip mic + instructions); Interspeech paper can run without them |
| IRB approval delay | Medium | Blocks consented recordings | Submit in Week 2; start NPTEL work in parallel |
| Name collision (IndicTalk) | Certain | Confusion, weaker discoverability | Rename before arXiv |
| A competing Indic benchmark appears | Medium | Novelty reduced | Monthly search; differentiate on teaching speech, Dravidian languages, scorer audit |
| MuseTalk fine-tune does not beat LatentSync | Medium | "Leads the benchmark" claim weaker | Claim real-time category lead; report both |
| GPU budget smaller than ~45 A100-days | Unknown | Drop should/could runs | Must bundle fits ~45; Interspeech path ~12 |
| SyncNet circularity in filtering | Medium | Biased benchmark | Offset-stability filter, per-language thresholds, report pass rates |
| Synthetic faces of real people misused | Low | Ethical harm | Consent tiers, gated release, no NPTEL faculty in demos |

---

## 7. References (primary sources used)

Requested papers
- TalkVid: arXiv [2508.13618](https://arxiv.org/abs/2508.13618); code/data [FreedomIntelligence/TalkVid](https://github.com/FreedomIntelligence/TalkVid)
- MuEx: arXiv [2510.06612](https://arxiv.org/abs/2510.06612)
- MuseTalk: arXiv [2410.10122](https://arxiv.org/abs/2410.10122); [TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk)
- LatentSync: arXiv [2412.09262](https://arxiv.org/abs/2412.09262); [bytedance/LatentSync](https://github.com/bytedance/LatentSync)
- Live Avatar: arXiv [2512.04677](https://arxiv.org/abs/2512.04677); [Alibaba-Quark/LiveAvatar](https://github.com/Alibaba-Quark/LiveAvatar)

Streaming distillation (2025 to 2026)
- Lip Forcing [2606.11180](https://arxiv.org/abs/2606.11180); DynaForcing [2608.17707](https://arxiv.org/abs/2608.17707); Routed Forcing [2609.30963](https://arxiv.org/abs/2609.30963); Decoupled Self-Forcing [2609.10317](https://arxiv.org/abs/2609.10317); SoulX-FlashHead [2602.07449](https://arxiv.org/abs/2602.07449) ([repo](https://github.com/Soul-AILab/SoulX-FlashHead)); SoulX-FlashTalk [2512.23379](https://arxiv.org/abs/2512.23379); AvatarForcing [2603.14331](https://arxiv.org/abs/2603.14331); AVTR-1 [2609.22913](https://arxiv.org/abs/2609.22913); No Distillation Needed [2610.11070](https://arxiv.org/abs/2610.11070); TurboTalk [2604.14580](https://arxiv.org/abs/2604.14580); LeapTalk [2608.00079](https://arxiv.org/abs/2608.00079); REST [2512.11229](https://arxiv.org/abs/2512.11229); StreamAvatar [2512.22065](https://arxiv.org/abs/2512.22065)

Evaluation
- SyncNet "Out of time" (Chung and Zisserman, ACCV-W 2016); [joonson/syncnet_python](https://github.com/joonson/syncnet_python)
- Wav2Lip [2008.10010](https://arxiv.org/abs/2008.10010); [Rudrabha/Wav2Lip](https://github.com/Rudrabha/Wav2Lip)
- PVSync [2610.09223](https://arxiv.org/abs/2610.09223); THEval [2511.04520](https://arxiv.org/abs/2511.04520); Temporally-aligned evaluation [2606.01031](https://arxiv.org/abs/2606.01031)
- Ge et al., "On the Content Bias in Fréchet Video Distance", CVPR 2024
- PSP Indic TTS accent benchmark [2604.25476](https://arxiv.org/abs/2604.25476)

Related datasets and Indic work
- MultiTalk [2406.14272](https://arxiv.org/abs/2406.14272); dataset statistics in [postech-ami/MultiTalk](https://github.com/postech-ami/MultiTalk/tree/main/MultiTalk_dataset)
- IIT Madras lecture dubbing pipeline [2211.01338](https://arxiv.org/abs/2211.01338); [smtiitm/generate_lipsync_videos](https://github.com/smtiitm/generate_lipsync_videos)
- IndicTalk text corpus (name clash) [2607.23242](https://arxiv.org/abs/2607.23242)
- HAV-DF [2411.15457](https://arxiv.org/abs/2411.15457); Vaani [2603.28714](https://arxiv.org/abs/2603.28714); IndicVoices [2403.01926](https://arxiv.org/abs/2403.01926); BabelFake [2610.06339](https://arxiv.org/abs/2610.06339)
- V-Express [2406.02511](https://arxiv.org/abs/2406.02511); [tencent-ailab/V-Express](https://github.com/tencent-ailab/V-Express)
- Ditto [antgroup/ditto-talkinghead](https://github.com/antgroup/ditto-talkinghead)

Data sources
- NPTEL licence footer and translation programme: [nptel.ac.in](https://nptel.ac.in/), [nptel.ac.in/translation](https://nptel.ac.in/translation); [NPTEL Stories: courses in local languages](https://stories.nptel.ac.in/index.php/2024/02/12/nptel-courses-now-available-in-local-languages/); [PIB release on NPTEL translation](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2017582)
