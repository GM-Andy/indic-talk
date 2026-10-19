# Zero-Budget Pivot: what to publish with only the Plaksha HPC

Written 18 Oct 2026. Replaces the funded plan in `PLAN.md` (₹2.8 lakh for recordings and raters is not available).

**Constraints:** no money; no paid participants or raters; no outside collaborators. Compute is the shared Plaksha HPC: 2 × RTX 6000 (48 GB) and 2 × H200 (141 GB).

---

## 1. The idea in one paragraph

Every talking-head system has three parts that touch language: the **ear** (the audio encoder that turns speech into features), the **mouth** (the generator that draws lips), and the **judge** (the lip-sync scorer, usually SyncNet, that grades the result and filters training data). All three were built mostly on English and Chinese. Nobody has checked whether the judge is fair to other languages, or which ears carry lip information that transfers to Hindi and Dravidian speech. Both questions can be answered with **existing, freely downloadable, licensed video** and a few GPU-days, because they need *real* videos and controlled corruptions of them, not new recordings or human raters.

**Recommended paper (Interspeech 2027, 10 Feb):** *"Does the lip-sync judge speak Hindi? Auditing language bias in lip-sync metrics and talking-head audio encoders."*
**Optional second paper (later venue):** the generator audit and a cheap fine-tune that closes the gap.

---

## 2. Whitespace check (what exists, what does not)

| Question | Closest prior work | Gap left open |
|---|---|---|
| Is the lip-sync scorer equally reliable across languages? | *What Do Audio-Visual Sync Metrics Actually Measure?* (arXiv 2608.25157) audits general AV-sync metrics (AV-Align, ImageBind, Synchformer) with controlled distortions. PVSync (2610.09223) shows LSE-C agrees with humans at Spearman 0.34, English only. | Neither audits **lip-sync** scorers (SyncNet, StableSyncNet) **along the language axis**. No one has measured offset recovery or discrimination per language. |
| Do the audio encoders inside talking-head models carry lip information across languages? | *How Bilingual Are SSL Speech Models?* (2606.31527): sensor (EMA) data, Finnish + Russian only. *From Tokens to Faces* (2606.13630): 4 encoders, English 3D blendshapes. | No probe of the **specific encoders talking-head models use** (whisper-tiny, wav2vec2-base-960h, HuBERT) against **video lip motion** in **many languages including Indian ones**. |
| Do open 2D generators have a language gap? | TalkVid-Bench (one model, V-Express). MuEx human study (Hindi zero-shot). MAVOS-DD authors note in passing that "EchoMimic struggles with languages other than English and Mandarin". | No multi-model audit with ground-truth lip metrics that do not depend on SyncNet, and no link from the gap to the encoder. |
| Lip-sync deepfake detection across languages | MAVOS-DD (8 languages incl. Hindi), HAV-DF (Hindi), BioLip, BabelFake, ArEnAV. | **Crowded. Skip.** |
| Tamil / Telugu audio-visual dataset | None public (searched papers, Hugging Face, GitHub). | Real gap, but filling it needs recordings, so it is out of scope until there is funding. |

---

## 3. Free data (all downloadable, licensed for research)

| Source | What | Languages relevant to us | Licence | Notes |
|---|---|---|---|---|
| **VividHead** (`Soul-AILab/VividHead`, Hugging Face) | 336,577 clips, 782 h, 512×512 face crops, 25 fps, language labels in `metadata.jsonl` | Hindi ≈ 2,300 clips (≈ 5.3 h), Malayalam 173, Urdu 167, Telugu 143, Tamil 58; plus English, Chinese, Russian, Spanish, Portuguese, German, French, Korean, Arabic, Japanese and more | CC BY 4.0 | ~262 GB in 10 tar files. **Pre-filtered with SyncNet** (its card says so), so use it for probing and to show filter truncation, and avoid it for the main scorer-bias test. Language labels look automatic (e.g. 2,136 "Welsh" clips is suspicious), so re-check with a second language-ID model. |
| **MAVOS-DD real videos** (`unibuc-cs/MAVOS-DD`) | 25,195 real clips from news and street interviews (incl. "Easy Languages"-style channels) | **Hindi 3,632 real clips**, English, Arabic, German, Mandarin, Romanian, Russian, Spanish | CC BY-NC-SA 4.0, gated (accept terms on HF) | Segmented by TalkNet active-speaker detection, **not thresholded on SyncNet**. Same collection protocol across languages, which controls for source style. Its fake videos (EchoMimic, Memo, Sonic, LivePortrait) give free generated clips in 8 languages. |
| **TalkVid-Bench** (`FreedomIntelligence/TalkVid`) | 500 clips, hosted as mp4 | 15 languages incl. Hindi (~a dozen clips) | CC BY-NC 4.0 | Filtered by quality and motion, not SyncNet. Small cross-check set. |
| **NPTEL** (optional) | Lectures; some professors teach in both English and Hindi | Hindi, Indian English | CC BY-NC-SA | Gives within-speaker pairs. Videos sit on YouTube, so only use it if downloading is allowed on the HPC. |

**Ethics:** no new human subjects, so this likely needs no IRB (confirm with your faculty in one email). Release code, clip IDs and derived statistics, never re-hosted faces.

---

## 4. The paper: three research questions

### RQ1. The judge: is lip-sync scoring fair across languages?

**Scorers audited:** SyncNet (joonson/syncnet_python, LSE-C / LSE-D), LatentSync StableSyncNet, and two landmark metrics that need no learned scorer (mouth-aperture correlation with audio energy; bilabial-closure check, defined below).

**Core trick:** every test compares a clip with a corrupted copy of **itself**, so face size, lighting and camera quality cancel out. The ground truth is the corruption we applied, so no human raters are needed.

| Test | What we do | What it measures | Bias looks like |
|---|---|---|---|
| T1 Offset recovery | Shift audio by k ∈ {−10…+10} frames; ask the scorer for the offset | Timing accuracy | Lower % recovered within ±1 frame for Hindi/Dravidian |
| T2 Discrimination | Score the clip in sync vs shifted by 5 frames vs audio from another sentence by the same speaker | Can it tell right from wrong? | Lower AUC for non-English |
| T3 Raw score gap | Mixed model: LSE-C ~ language + face size + video quality + speaking rate + (1 \| source channel) | Does a correct Hindi clip simply score lower? | Significant negative language coefficient |
| T4 Phone-level | Forced-align audio with torchaudio MMS_FA (works for Hindi, Tamil, Telugu); average window confidence by dominant sound class (bilabial, retroflex, aspirated, vowel) | *Which* sounds the scorer misreads | Low confidence concentrated on Indic-specific classes |
| T5 Filter consequence | Apply thresholds used in practice (e.g. "drop if confidence < 4", as in PVSync's data filter) to unfiltered MAVOS-DD clips | How much each language loses if a dataset is built this way | Hindi loses a larger share than English |
| T6 Truncation evidence | Plot VividHead's LSE-C distribution per language | Survivorship from SyncNet filtering | Non-English piles up at the threshold |

**Calibration fix (the constructive part):** report each scorer's output relative to the real-video distribution of that language (a per-language z-score, or generated ÷ real on the same clip). Show it removes the gap in T3 and T5.

**Either outcome is publishable:** if bias exists, it is a warning plus a fix; if not, it is the first evidence that LSE-C is safe for Indian languages.

### RQ2. The ear: which audio encoders carry lip information across languages?

**Setup:** for each clip, extract per-frame lip geometry from the *real* video with MediaPipe (mouth opening, width, a protrusion proxy, and the first 5 principal components of normalised lip landmarks). Extract frozen features from each audio encoder, every layer. Fit a ridge regression (and a 2-layer MLP) from audio features to lip geometry.

**Encoders, chosen because real talking-head models ship with them:**

| Encoder | Used by |
|---|---|
| whisper-tiny | MuseTalk, LatentSync |
| wav2vec2-base-960h (English LibriSpeech only) | SoulX-FlashHead, V-Express |
| chinese-wav2vec2-base | SoulX-FlashTalk |
| HuBERT (Ditto's streaming HuBERT) | Ditto |
| mel-spectrogram / MFCC | Wav2Lip, SyncNet |
| Multilingual controls: whisper-small / large-v3, wav2vec2-XLS-R-300m, MMS-300m, an Indic SSL model (e.g. AI4Bharat IndicWav2Vec) | none (candidate replacements) |

**Measurements:**
- **Transfer gap** = (probe trained and tested in Hindi) minus (probe trained in English, tested in Hindi), in R². A large gap means the encoder's lip information is language-specific.
- **Bilabial detection AUC:** can the features tell, from audio alone, the frames where lips must close (/p b m pʰ bʰ/)?
- **Layer curve:** which layer holds lip information (useful advice for builders).

**Expected finding (hypothesis to test):** English-only encoders (wav2vec2-base-960h) show the biggest transfer gap on Hindi and Dravidian speech; Whisper-family encoders show less. If confirmed, it says FlashHead and V-Express are handicapped for Indian languages *before* their generator does anything.

### RQ3 (second paper, or a short section if time allows). The mouth: do generators inherit the gap?

Run 5 to 6 open generators in **reconstruction mode** (real clip + its own audio, so ground truth exists) on ~100 clips per language: Wav2Lip, MuseTalk 1.5, LatentSync 1.6, Ditto, SoulX-FlashHead, and Live Avatar (fits one H200 offline). Score with ground-truth lip metrics (landmark distance, temporal mouth correlation, bilabial-closure accuracy) that do not depend on SyncNet. Then test whether each generator's language gap tracks its encoder's RQ2 transfer gap.

**Optional fix (RQ4):** fine-tune MuseTalk stage 2 on non-English CC-licensed clips (VividHead + MAVOS-DD real). An H200 fits MuseTalk's recommended stage-2 setting (≈ 85 GB per GPU per its README), which the A100 plan could not.

---

## 5. Two new metrics you can define in a paragraph each

1. **Bilabial-closure accuracy (BCA).** Forced-align the transcript (MMS_FA). For every /p b m pʰ bʰ/ segment, check that the normalised lip opening drops below a threshold calibrated on real videos. BCA = fraction of segments where the lips close. Language-independent, readable ("the lips never closed for /pʰ/").
2. **Language-calibrated sync (cSync).** A scorer's output on a clip, expressed relative to the distribution of that scorer on real, in-sync clips of the same language. Removes the scorer's language offset.

---

## 6. Compute budget (fits a shared 4-GPU cluster)

| Job | GPU | Estimate |
|---|---|---|
| Download + face/landmark extraction (MediaPipe is CPU-friendly) on ~40 h selected subset | RTX 6000 / CPU | 1 to 2 GPU-days |
| SyncNet + StableSyncNet scoring incl. 21 offsets × corruptions | RTX 6000 | 1 GPU-day |
| MMS forced alignment + Whisper transcripts | RTX 6000 | 0.5 GPU-day |
| Audio features: ~10 encoders × all layers on ~40 h | H200 or RTX 6000 | 1 GPU-day |
| Probes (ridge / small MLP) | CPU | 0 |
| **Paper 1 total** | | **~4 to 5 GPU-days** |
| RQ3 generation, 6 models × ~1,000 clips | H200 for Live Avatar, RTX 6000 for others | 6 to 10 GPU-days **[estimate]** |
| RQ4 MuseTalk fine-tune | 2 × H200 | 6 to 8 GPU-days **[estimate]** |

All estimates are mine: scoring and feature extraction are single forward passes, so they run at many times real-time. Measure the real throughput in Week 1 and update.

---

## 7. Timeline to Interspeech (10 Feb 2027)

| Weeks | Dates | Work |
|---|---|---|
| W1 | 19 to 25 Oct | Email faculty (one paragraph: zero-cost audit paper, ~5 GPU-days). HPC setup; check internet/HF access from compute nodes. Accept MAVOS-DD terms. Download VividHead metadata (done) and the needed tars. |
| W2 to W3 | 26 Oct to 8 Nov | Build a balanced test pool: per language ≥ 300 MAVOS-DD clips where available; Dravidian from VividHead (all ~370 clips). Re-run language ID. Extract landmarks, transcripts, forced alignments. |
| W4 to W6 | 9 to 29 Nov | RQ1 tests T1 to T6; calibration fix. **Checkpoint: is there any language effect?** If T1/T2 show nothing and T3 is null, the paper's framing becomes "validated: LSE-C is fair", still publishable, and RQ2 carries the novelty. |
| W7 to W8 | 30 Nov to 13 Dec | Light (exams). Feature extraction jobs run in the background. |
| W9 to W11 | 14 Dec to 3 Jan | RQ2 probes, layer curves, bilabial AUC. |
| W12 to W13 | 4 to 17 Jan | Optional mini-RQ3 on 2 generators (MuseTalk vs FlashHead: whisper-tiny vs English wav2vec2) as a single validation figure. |
| W14 to W16 | 18 Jan to 7 Feb | Write (4 pages + references). Faculty review by 27 Jan. Release code and clip-ID lists. |
| W17 | 10 Feb | **Submit Interspeech.** Then extend RQ3 + RQ4 for a vision venue (check deadlines for ACM MM, WACV, BMVC, NeurIPS Datasets & Benchmarks). |

---

## 8. Ranked list of all niches considered

| Rank | Niche | Cost | Chance of a clear result | Verdict |
|---|---|---|---|---|
| 1 | RQ1 judge audit + calibration | ~2 GPU-days | High (either outcome) | **Do** |
| 2 | RQ2 encoder probing across languages | ~1 GPU-day | High | **Do** (same paper) |
| 3 | RQ3 generator audit with ground-truth metrics | 6 to 10 GPU-days | Medium-high | Second paper |
| 4 | RQ4 cheap fine-tune to close the gap | 6 to 8 GPU-days | Medium | Second paper |
| 5 | Hinglish code-switch boundary analysis | ~0 | Medium (may be null) | Add-on if MAVOS Hindi has enough code-mixing |
| 6 | Cross-lingual lip-sync deepfake detection | moderate | Low novelty | Skip (crowded) |
| 7 | Tamil / Telugu AV dataset | needs recordings | High value | Later, with funding |
| 8 | Streaming distillation for Indic | 40+ GPU-days, 14B teachers | Low | Skip |
