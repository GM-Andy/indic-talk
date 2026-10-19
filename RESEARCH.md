# Research: Language bias in lip-sync judges and talking-head audio encoders

Version 2, 19 Oct 2026 (zero-budget direction). The funded benchmark research (v1) is in `archive/RESEARCH_funded_v1.md`; its literature review (Sections 1.1 to 1.3) is still valid and is summarised in Section 6 here.

Every number below comes from a primary paper, an official repository, or a file I downloaded and counted. My own estimates are marked **[estimate]**.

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
