# IndicSync Causal Study: Plain-English Slide Guide (21 Nov 2026 Update)

This guide matches the 16 visual slides in [CAUSAL_STUDY_DECK_21NOV.html](CAUSAL_STUDY_DECK_21NOV.html). It explains what happened since our 17 November check-in, from first principles, in plain and direct English.

---

## The Big Picture in 30 Seconds

1. **What we scaled up since 17 November:** We moved from the 48-clip Kaggle run to **577 usable clips (419 speakers, 20,766 judge rows)** on the Plaksha HPC.
2. **What the 577-clip speed run proved:**
   * **SyncNet v2 rejects 66% of Japanese clips** at a cutoff where 10% of English fails. The newer **StableSyncNet rejects only 19% of Japanese**, close to Hindi (20%).
   * **Speeding Japanese clips up by 1.32x removes 45% of SyncNet's extra Japanese rejections** (95% CI: 19% to 79%, p < 0.0005). On 48 clips this was too noisy to call (0% to 138%). The 12x larger run settles it.
   * **Speed is only part of the cause:** 55% of the Japanese penalty remains after speeding up, and slowing English down to 0.76x barely changes English rejections (3%, CI -6% to +6%).
   * **The Japanese videos are not out of sync:** SyncNet and StableSyncNet find the true sync point within 1 frame in Japanese (59% at 1.0x; 84% at 1.32x) at least as often as in English (57% at 1.0x; 77% at 1.32x). Their timing works; their confidence is just calibrated too low for Japanese.
3. **What we fixed and what is running now (finishing 21 to 23 November):**
   * We fixed the mouth-warp triangle bug, re-rendered all 2,416 mouth-edit videos (`Job 15387`), and queued their judge scoring (`Job 15388`).
   * We fixed the speech-rate measure (`Job 14255`), proving Japanese speakers do not speak slower than English speakers (8.7 vs 8.8 vowel letters per second).
   * We found that all three judges were trained on mostly English speech (100% English for SyncNet and Synchformer, about 53% for StableSyncNet) and found zero public Japanese-trained judges. So we set up a clean test: fine-tuning StableSyncNet on **2,795 Japanese clips vs 2,795 English clips** from MultiTalk (`16_chain.sh`).

---

## Slide-by-Slide Walkthrough (Slides 1 to 16)

### Slide 1: Title and Headline Numbers
* **Visual on slide:** Four-step progress bar from 14 Nov (48-clip Kaggle run) to 17 Nov (Validity Audit) to 21 Nov (577-clip HPC speed results) to 21-23 Nov (Mouth edits, MultiTalk replication, and Fine-tune test).
* **Key numbers:** 577 clips, 419 speakers, 20,766 rows; 66% vs 10% SyncNet rejection; 45% penalty removed at 1.32x speed; 59% vs 57% offset accuracy.

### Slide 2: First Principles (How a Judge Works and the Feedback Loop)
* **Visual on slide:** Distance curve across audio shifts (-15 to +15 frames) comparing a deep valley (English / fast lips) against a shallow valley with the exact same minimum at 0 frames (Japanese / gentler lips), plus the 3-step self-feeding filter loop.
* **Plain explanation:**
  * A lip-sync judge slides audio past video and looks for the shift where mouth and voice match best.
  * **Timing** is where the bottom of the valley sits. **Confidence** (`LSE-C`) is how deep the valley is (`median distance minus minimum distance`).
  * When lips move gently from frame to frame, nearby frames look similar. The bottom of the valley still sits at the right frame (0 shift), so timing is right, but the valley is shallower, so confidence drops below the cutoff.
  * Because pipelines like LatentSync delete training clips with SyncNet score below 3, this bias deletes Japanese from training data and makes future models worse at Japanese.

### Slide 3: Causal Design and Pipeline
* **Visual on slide:** Complete 8-box pipeline flowchart (`01/11 download` -> `06 face track` -> `10 talking check` -> `07 edits` -> `08 three judges` -> `05 analysis`, plus `09 speech rate` and `13 manipulation check`).
* **Plain explanation:**
  * Comparing different speakers mixes up camera quality, lighting, microphone, and face size.
  * Instead, each clip is compared only against edited copies of itself: slowed down (`0.76x`), normal RIFE control (`1.0x null`), sped up (`1.32x`), and mouth-only scaled (`0.7x, 1.0x, 1.4x` with audio untouched).

### Slide 4: Finding 1 - Rejection Rates Across 577 Clips (Figure 1)
* **Visual on slide:** Four-panel bar chart comparing clip rejection shares across English, Hindi, Japanese, Korean, and Chinese.
* **Exact numbers:**
  * **Clip table (LatentSync rule, `LSE-C < 3` or `|offset| > 6`):** English 13%, Hindi 7%, **Japanese 21%**, Korean 6%, Chinese 8%.
  * **SyncNet v2 (`0.2 s` window, 10% English fail cutoff at `LSE-C = 4.57`):** English 10%, Hindi 15%, **Japanese 66%**, Korean 20%, Chinese 19%.
  * **StableSyncNet (`0.64 s` window, 10% English fail cutoff):** English 10%, Hindi 20%, **Japanese 19%**, Korean 8%, Chinese 13%.
  * **Synchformer (`4.8 s`, raw before `+0.2 s` offset fix):** English 10%, Hindi 10%, Japanese 3%, Korean 3%, Chinese 3% (not interpretable until zero-point fix is applied).

### Slide 5: Finding 2 - Speed Raises Scores in Every Language (H1, Figure 2)
* **Visual on slide:** Three-panel line chart (`SyncNet v2`, `StableSyncNet`, `Synchformer`) plotting mean standardized score (`z`) at `0.76x slowed`, `1.0x null`, and `1.32x sped up`.
* **Plain explanation:**
  * **H1 is supported across all judges:** Every judge scores the `1.32x` sped-up clip higher than the `1.0x` null in every language. On SyncNet, the mixed-model slope is **1.23 SD per unit log lip speed** (95% CI: 1.16 to 1.30, $p < 10^{-200}$).
  * Why does `0.76x` not drop below the `1.0x` null? Because the `1.0x` null passes every frame through RIFE interpolation (losing about 5% of mouth amplitude to smoothing), whereas `0.76x` keeps the original sharp frames among the interpolated ones.
  * Also notice that the Japanese curve sits far below the other languages at every speed.

### Slide 6: Finding 3 - How Much of the Penalty Is Speed? (H2, Figure 3)
* **Visual on slide:** Forest plot of Attributable Fraction (AF) and 95% speaker-cluster bootstrap confidence intervals.
* **Exact numbers:**
  * **SyncNet v2 (Japanese sped up 1.32x, 577 clips):** **+0.45 (95% CI: +0.19 to +0.79, p < 0.0005)**. H2 is supported! Speeding Japanese up removes 45% of its extra rejections.
  * **Compare with the first 48-clip Kaggle run:** +0.59 (95% CI: +0.00 to +1.38), which was consistent but too wide to call. Scaling up 12x cut the uncertainty width by more than half.
  * **Mirror test (English slowed 0.76x):** **+0.03 (95% CI: -0.06 to +0.06)**. Slowing English down barely changes its rejection rate (3%). This proves slow lips are only a partial cause (45%), and something else about Japanese clips accounts for the remaining 55%.

### Slide 7: Finding 4 - The Judges Still Find the True Sync Point (Figure 4)
* **Visual on slide:** Three-panel dot chart showing the share of audio-shift probes (`-2, 0, +2` frames) where the judge predicts the true offset within 1 frame.
* **Exact numbers:**
  * At `1.0x null`, SyncNet v2 finds the true offset within 1 frame on **59% of Japanese clips vs 57% of English clips** (and at `1.32x` sped up: **84% on Japanese vs 77% on English**). StableSyncNet matches this pattern closely.
  * **Takeaway:** If the Japanese videos were actually out of sync, this accuracy would be low. The judges find the timing in Japanese just fine; their confidence score is simply calibrated too low.

### Slide 8: Finding 5 - Gap by Judge (H5) and Observational Model (H4, Figure 5)
* **Visual on slide:** Horizontal bar chart of the English-minus-Japanese score gap on unedited clips (`1.47 SD` -> `0.70 SD` -> `0.19 SD`).
* **Exact numbers:**
  * **H5 (Gap order):** Falls from **1.47 SD** (SyncNet, `0.2 s`) to **0.70 SD** (StableSyncNet, `0.64 s`) to **0.19 SD** (Synchformer, `4.8 s`, uncorrected), ordering bootstrap $p < 0.001$.
  * **H4 and Observational Mediation (Section 3.6):** At `1.0x`, controlling for lip speed, voice coupling, DOVER quality, face size, bitrate, fps, fixed speech rate, viseme mix, and gender still leaves a large Japanese gap (`-1.34 SD` with MediaPipe, `-1.57 SD` with FAN). Lip speed mediates **21%** (MediaPipe) or **4%** (FAN), and the edited vs across-clip slopes match ($p = 0.71$, H4 supported). Marked provisional because frame-to-frame landmark speed contains tracker jitter.

### Slide 9: Tool Audit 1 - Mouth-Warp Fix and Manipulation Check (Figures 6 & 7)
* **Visual on slide:** Schematic of the border-anchor mesh fix (Figure 6) alongside the 3-panel manipulation check from `13_manip_check.py` (Figure 7).
* **Plain explanation:**
  * **Triangle fix (`07_interventions.py`):** Previously, the warp mesh only had 4 anchor points on the face (nose, chin, cheeks), so pixels outside those triangles mapped to `-1` (dark triangle, mean error 4.2 at $k=1$). We added fixed anchors around the frame border plus an identity fallback. At $k=1$ the output now equals the input with zero pixel change. All 2,416 old videos were deleted and re-rendered (`Job 15387`).
  * **Manipulation check (`13_manip_check.py`):** Video and audio speed edits hit `0.76x`, `1.00x`, and `1.32x` dead-on. However, nominal `k = 1.4x` mouth warp achieves **`1.11x` actual lip-opening amplitude** (range `1.10 to 1.16x`).

### Slide 10: Tool Audit 2 - Speech-Rate Fix and Synchformer +0.2 s Bias (Figures 8 & 9)
* **Visual on slide:** Before-and-after speech-rate boxplots (Figure 9) alongside Synchformer full-frame vs 224px crop offset predictions (Figure 8).
* **Exact numbers:**
  * **Speech rate fixed (`Job 14255`):** Using full word extents instead of summing 1-2 frame letter spikes brings median vowel letters per second from `23.5/s` down to normal speech: **English 8.8, Hindi 11.2, Japanese 8.7, Korean 11.4, Chinese 8.4**. Japanese (`8.7`) is not slower than English (`8.8`) in syllable rate!
  * **Synchformer `+0.2 s` (+5 frame) bias (`Job 14051`):** Confirmed on both full frames and 224px crops across 12 clips. Correcting the zero point raises offset accuracy from **3% to 67% on crops** and from **20% to 53% on full frames**.

### Slide 11: Training-Data Bias Across Judges (Figure 10)
* **Visual on slide:** Stacked horizontal bars showing the share of English speech in each judge's training set.
* **Plain explanation:**
  * **SyncNet v2:** 100% English (LRS2, BBC television).
  * **Synchformer checkpoint:** 100% English (LRS3, TED talks).
  * **StableSyncNet:** ~53% English (VoxCeleb2 automatic VoxLingua estimate, plus HDTF).
  * We searched for a public lip-sync judge trained on Japanese and found **none** (`ROHAN4600` and `GAMVA` are tiny lip-reading sets; `MuseTalk` is a generator).

### Slide 12: The Key New Experiment - Fine-Tuning on Japanese vs English (Section 5.3)
* **Visual on slide:** Two-branch experimental diagram starting from disjoint MultiTalk videos -> `2,795 Japanese clips` (`ja-FT`) vs `2,795 English clips` (`en-FT`) -> scoring both `TalkVid (577)` and `MultiTalk (127/lang)` test sets.
* **Plain explanation:**
  * Both runs start from the public `StableSyncNet` checkpoint, use the exact same step count (`3,000`), batch size (`64`), learning rate ($10^{-5}$), seed, and `S3FD` `224px` crops, with **no SyncNet filter** on the training pool.
  * **How to read the outcome:**
    * If **only `ja-FT` shrinks the Japanese gap** -> the cause is the judge's training language.
    * If **both `ja-FT` and `en-FT` shrink it** -> the cause is domain adaptation to YouTube 224px crops.
    * If **neither shrinks it** -> the cause is in the architecture or the clips themselves.

### Slide 13: External Replication on MultiTalk (Section 5.4)
* **Visual on slide:** Breakdown of MultiTalk clips, hours, equal test split (`127 clips/lang`), and fine-tune pools across English, Japanese, Mandarin, and Hindi.
* **Exact numbers:** Test set has exactly **127 clips per language** (`>= 5.2 s` so Synchformer fits), split by source video so train and test never overlap. Fine-tune pool uses **2,795 clips** (`>= 1.0 s`) for Japanese (`103` videos) and **2,795 clips** for English (`194` videos).

### Slide 14: HPC Operations and Why the Run Took 5 Days (Section 6, Figure 11)
* **Visual on slide:** Three-phase timeline of Plaksha HPC Slurm jobs from 16 Nov to 21 Nov.
* **Four operational lessons:**
  1. Silent SyncNet import error in `14329/14330` wrote `15,993` error rows while printing "done" (fixed; smoke tests now verify valid row counts per judge).
  2. Slurm `--export=VERSIONS=a,b,c` split on commas in `15345` (fixed via `--export=ALL`).
  3. Course QoS allows 1 GPU at a time (`RTX PRO 6000 Blackwell` MIG slice, peak `6.9 GiB` VRAM, `5h 41m` for 3 judges x 4 versions).
  4. An `OCI-BOM` VPN route blocked `10.1.45.201` from 18 to 21 Nov; reconnected on 21 Nov and finished `T1` scoring.

### Slide 15: Live Queue and Expected Timing (21 to 23 Nov, Section 7.1)
* **Visual on slide:** Six-stage pipeline schedule from 21 Nov 16:20 (`Job 15387` mouth re-render) through 23 Nov (scoring `ja-FT` and `en-FT` on both test sets, ~40 GPU-hours total).

### Slide 16: Summary and Two Owner Decisions (Section 7.3)
* **Decision 1:** Accept the achieved `1.11x` mouth-warp dose for H3, or recalibrate nominal `k` higher and re-render (~2.5h CPU + ~6h GPU).
* **Decision 2:** Commit the 12 updated/new HPC scripts and derived `results_hpc/` CSVs to `causal-study` (nothing committed since `8bc5401`; `.gitignore` already excludes videos, credentials, and face QC frames).
