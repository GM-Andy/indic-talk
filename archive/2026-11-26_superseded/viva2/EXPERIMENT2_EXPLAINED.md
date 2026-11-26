# Experiment 2, slide by slide (slides 13 to 18)

**One line:** Japanese lips move slowest. The judge needs movement to score a clip. So good Japanese clips score low. This explains about half the gap.

---

## Slide 13: How the judge decides
**Say:**
- The judge watches 5 frames of mouth (one fifth of a second) and listens to the matching sound.
- It slides the sound earlier and later, and checks which timing fits best.
- Moving lips: one timing clearly wins. High score.
- Still lips: every timing fits about the same. No clear winner. Low score.
- So what should matter is **how fast lips move**, not how big the mouth is.

**Technical:**
- **SyncNet** = two CNNs. Video stream: 5 grayscale mouth crops. Audio stream: 0.2 s of sound as 13 MFCCs (a compact summary of its frequencies) per time step. Each outputs an embedding (a vector of numbers).
- **Trained with a contrastive loss:** pull matching audio-video pairs close, push mismatched pairs at least a margin apart. Formula: `E = 1/2N Σ [ y·d² + (1−y)·max(m − d, 0)² ]` (d = distance, y = 1 if pair matches, m = margin).
- **Scoring a clip:** compute the average distance d(δ) at every audio shift δ from −15 to +15 frames.
  - **Offset** = the δ with the smallest distance.
  - **Confidence (LSE-C)** = median of d(δ) minus its minimum, i.e. the depth of the dip.
- **LatentSync keep rule:** LSE-C ≥ 3 and |offset| ≤ 6 frames.
- **Why still lips hurt:** if consecutive frames look alike, d(δ) is nearly flat across δ, so median minus minimum is small.

**Note:** the chart is a drawing of the idea, not data.

---

## Slide 14: How we measured it
**Say:**
1. Downloaded the same 8-second clips again.
2. Kept only clips where the person is really talking.
3. Google's MediaPipe tool put 468 dots on the face, every frame.
4. Lip opening = gap between lips ÷ mouth width. (Dividing makes face size and zoom not matter.)
5. Two numbers per clip: **lip speed** (how fast the opening changes) and **opening size** (widest minus narrowest).

**Numbers:** 236 clips, 192 people, 5 languages. Rule set before looking: passes only if Japanese lips move less **and** that explains their low scores.

**Technical:**
- **Model: MediaPipe Face Mesh** (Kartynnik et al., CVPR Workshops 2019). A lightweight CNN that regresses 468 3D face landmarks per frame. Pretrained by Google; we use it for inference only, on CPU.
- **Landmarks used:** inner lip top/bottom (13, 14), lip corners (61, 291).
- **Per frame:** `a(t) = |p13 − p14| / |p61 − p291|`.
- **Per clip:**
  - Lip speed = mean |a(t+1) − a(t)| × fps (units: opening ratio per second).
  - Opening size = 95th minus 5th percentile of a(t) (robust to odd frames).
- **Data:** 242 clips selected from the 2,555 audited (every rejected-but-talking clip in ja/en/ko/hi/zh, plus a random sample of kept ones). 237 downloaded (yt-dlp, 8 s segments, 24 to 30 fps). 236 had a face on over 60% of frames (on average 100%).
- **Selection:** only clips labelled "talking" by the blinded annotation, or kept and not annotated.

---

## Slide 15: Japanese lips move slowest
| | English | Hindi | Korean | Chinese | Japanese |
|---|---|---|---|---|---|
| Lip speed | 0.62 | 0.64 | 0.52 | 0.53 | **0.44** |
| Opening size | 0.21 | 0.20 | **0.15** | 0.16 | 0.16 |

**Say:**
- Japanese has the slowest lips.
- Korean opens the mouth **least**, yet Korean clips are fine. So size is not the cause. Speed is.

**Technical:**
- Error bars are 95% intervals from a **speaker-clustered bootstrap**: resample whole speakers with replacement, 2,000 times, and take the 2.5th and 97.5th percentiles of the mean.
- Japanese lip speed 0.44 (0.37 to 0.52) does not overlap English 0.62 (0.56 to 0.69) or Hindi 0.64 (0.58 to 0.72).

---

## Slide 16: Slower lips, lower scores
| Lip speed group | Slowest | 2 | 3 | 4 | Fastest |
|---|---|---|---|---|---|
| Avg judge score | 3.5 | 4.5 | 4.4 | 4.8 | 5.0 |

**Say:**
- Score rises as lips move faster. Cut-off is 3, so the slowest group is close to being thrown out.
- Japanese is 35% of the slowest group, but only 19% of all clips.
- Same pattern inside every language. So it is about lips, not the language label.

**Technical:**
- Groups = quintiles of lip speed (about 47 clips each).
- **Spearman rank correlation** (does one go up when the other goes up), lip speed vs LSE-C: ρ = 0.21, p = 0.001. Opening size vs LSE-C: ρ = 0.05, p = 0.46.
- Within each language, ρ = +0.11 (en), +0.12 (ko), +0.26 (zh), +0.27 (ja), +0.29 (hi). All the same direction.

---

## Slide 17: Half the gap explained
**Say:**
- Japanese scores **0.77** below English.
- Account for lip speed: gap drops to **0.36**, no longer meaningful.
- So lip speed explains about **half**. The rest is still open.
- This is why our earlier fix (retraining the judge's last layers) failed: the problem is what the judge **sees**, only 5 frames with little movement.
- **Fix direction:** judges that watch longer stretches (newer ones use 16 frames).

**Verdict:** partly supported.

**Technical:**
- **Model 1:** linear regression `LSE-C ~ language` (English = reference), standard errors clustered by speaker. Japanese coefficient −0.77, p = 0.08.
- **Model 2:** `LSE-C ~ language + lip speed + opening size + mouth-width change` (each standardised: 1 unit = 1 standard deviation). Japanese −0.36, p = 0.39. Lip speed +0.95 per SD, p < 0.001.
- We did not use this sample to model rejection rates: it over-samples rejected clips by design, so rates would be biased. Population rates come from Experiment 1 (GEE logistic, Japanese odds ratio 2.8).

---

## Slide 18: Our toolkit so far
**Say, one line each:**
- **Face detector (S3FD):** found faces in 2,555 clips.
- **SyncNet:** ran the official judge on every clip, matching the original code within 0.3%.
- **Judge repairs:** trained small add-ons. They lowered Japanese rejections but made the judge less accurate.
- **MediaPipe Face Mesh:** tracked lips in 236 clips (this experiment).
- **Speech models (Whisper and others):** pilot showed they miss Hindi lip-closing sounds (0.83 vs 0.97 for Tamil).

**Technical, per model:**

| Model | Type | Trained by us? | Data | Key setting |
|---|---|---|---|---|
| S3FD | CNN face detector | No | 2,555 clips | Official syncnet_python pipeline: detect, IoU tracking, 224 px crop |
| SyncNet v2 | Two-stream CNN | No (audited) | 2,555 clips + swapped-audio negatives | Offsets ±15, keep rule LSE-C ≥ 3 |
| SyncNet repairs | Adapters (264k params), LoRA (41k), head fine-tune (1.58M), AdaBN (0) | **Yes**, trunks frozen | Speaker-disjoint splits, 3 seeds | Offset-InfoNCE loss (below) |
| MediaPipe Face Mesh | CNN landmark regressor | No | 236 clips | 468 landmarks per frame |
| Whisper-tiny, wav2vec2, HuBERT, MMS-300m | Speech encoders | No (probed) | FLEURS, 150 sentences each in en/hi/ta | Linear probe on 5 layers |

**Repair loss (offset-InfoNCE):** for each video window, the true-aligned audio must score higher than 31 time-shifted versions of the same audio, plus audio from other speakers in the batch. Loss = −log( e^(s⁺/T) / Σ e^(s/T) ), where s is similarity and T a temperature. It teaches the judge to pick the right timing, the same decision the filter makes.
- **Result:** Japanese rejection 27% → 19% (LoRA) at equal English retention. But Japanese 5-frame timing accuracy fell from 45% to 36%, and swapped-audio separation did not improve. So it raised scores without judging better.

**Encoder probe:** sounds timed with MMS forced alignment. Each 20 ms frame labelled "lip closure" (p, b, m) or "other speech". A logistic-regression probe is trained on frozen encoder features. Metric: frame-level AUC, grouped 3-fold cross-validation by sentence. Trained on English: English 0.98 to 1.00, Hindi 0.83 to 0.87, Tamil 0.97 to 0.98. Trained on Hindi: Hindi 0.97.

---

## If asked
- **"Only 236 clips?"** Enough to clearly separate Japanese from English and Hindi. Not used to re-count the 24% rate.
- **"Why partly?"** Half the gap explained, half not. We say so.
- **"Frame rate?"** Lip speed is per second, so frame rate doesn't matter.
- **"Did you train anything?"** Yes: four repair variants of SyncNet (slide 12 and 18), plus linear probes on four speech encoders. The face models are used as pretrained tools.
- **"Why a contrastive loss?"** The filter's decision is "which timing fits best", so the loss directly rewards picking the right timing over shifted ones.
