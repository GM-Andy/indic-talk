# IndicSync in plain words (Viva 2)

## 1. The basic idea, from the ground up

**What is a lip-sync model?** You give it a face video and some speech. It changes the mouth so the person looks like they are saying those words. Examples: Wav2Lip, LatentSync, MuseTalk.

**How do you train one?** You show it thousands of real videos of people talking on camera. It learns which mouth shape goes with which sound.

**Where does the training data come from?** YouTube. But many YouTube clips are bad for training: the person is not talking (voice-over), the hand covers the mouth, the sound is out of sync. Nobody can check a million clips by hand.

**So people use a "judge".** A judge is a small network (SyncNet, from 2016) that watches the mouth, listens to the audio, and gives a score: "how well do these match?" Clips with a low score get thrown away. LatentSync keeps a clip only if the score is at least 3. We checked this in their released code.

**Our worry (Viva 1).** SyncNet was trained on English TV. Maybe it gives lower scores to Hindi speakers even when the clip is fine. If so, good Hindi clips get thrown away, Hindi training data shrinks, and Hindi lip-sync gets worse. Hindi is already rare: TalkVid has 9.5 hours of Hindi against 869 hours of English.

**Was that a real gap?** Yes, at the time. Many recent papers filter with SyncNet (LatentSync 2024, PVSync Oct 2026, VividHead Feb 2026). None of them reports how many *good* clips their filter throws away, per language. Our proposal's literature search (cutoff 6 Nov 2026) found no one who measured this.

## 2. What we did, and why each step

1. **Took clips that were never filtered by a judge.** TalkVid (CVPR 2026 Findings) cleans for quality but not for sync. So the clips a judge *would* reject are still there for us to look at.
2. **Matched Hindi and English clips** on video quality, head size, pose and motion: 442 Hindi, 452 English. Why: otherwise any gap could just mean "Hindi videos are blurrier".
3. **Added Japanese, Korean, Chinese, Spanish and more** as controls. Why: if Hindi looks bad, we need to know whether it is Hindi, or just "not English".
4. **Ran the real judge with the real rule** (score at least 3, as in LatentSync). In total, 2,555 clips.
5. **Checked by eye whether each rejected clip actually showed a person talking.** Why: a judge that rejects a voice-over clip is doing its job. Only rejecting a clip where the person *is* talking is a mistake. We call that rate the **false rejection rate**.

## 3. What the results showed

**First look: Hindi seemed worse.** Hindi got slightly lower scores, and the judge was worse at telling real Hindi audio from swapped audio.

**After checking the clips: the Hindi problem disappeared.** The worst-scoring Hindi clips were mostly makeup tutorials with voice-over. The person on screen is not speaking, so the judge was right to throw them out. Hindi creator videos have more of this (7.5% against 4.2% in English).

| Of the clips where the person really is talking, share wrongly thrown out | |
|---|---|
| Hindi | **4.6%** |
| Korean | 7.0% |
| Chinese | 8.7% |
| English | 10.0% |
| Spanish | 13.2% |
| **Japanese** | **24.0%** |

So:
- **Our original thesis is wrong.** The filter does not hurt Hindi. If anything it is kinder to Hindi than to English.
- **A naive audit would have published a false result.** If we had not checked the clips by hand, we would have reported a "Hindi bias" that does not exist. This is a useful lesson for anyone auditing AI tools by language.
- **The real problem is Japanese.** About 1 in 4 good Japanese clips is thrown out. That is 2.8 times the odds for English, after controlling for gender, age and video quality. Korean and Chinese speakers look similar on camera and are fine, so it is not about faces.
- **The threshold of 3 is too strict for everyone.** At 2, it still removes 93% of the bad clips but saves 85% of the good ones it was wrongly throwing out.
- **Retraining the last layers of SyncNet on Japanese did not fix it.** It only made the judge more confident, not more accurate.

## 4. Why Japanese? The articulation idea

**Articulation** means how much the mouth visibly moves when you talk. Japanese is often described as spoken with smaller lip and jaw movement. If the mouth barely moves, the judge has less to "see", so it is less sure the sound matches. While labelling, "small lip movement" came up again and again on Japanese clips.

Our first rough test (pixel change in the mouth box) did **not** support it. Korean had even less pixel change than Japanese, yet Korean is fine. But pixel change also picks up lighting, beards and compression. The proper test is to measure the actual lip shape with face landmarks. That is the test we are running now (section 6).

## 5. Where we go next (the pivot)

The old question is closed: the judge is not unfair to Hindi. Our own plan (PLAN.md, 19 Oct) said that if this happened, we move to the next stage of the pipeline. So the pivot was decided in advance.

**New question: does the part of the model that "hears" the audio understand Indian speech?**

Every lip-sync model has an **audio encoder**: a network that turns sound into numbers the mouth generator can use. LatentSync and MuseTalk use Whisper. These encoders were trained mostly on English. If the encoder does not clearly "hear" when a Hindi speaker closes their lips (p, b, m), the generated mouth will be wrong, however good the training data is.

**First pilot (run today, Colab, about 8 minutes, FLEURS speech).** We trained a simple detector on English to spot lip-closing sounds from each encoder's output, then tested it on Hindi and Tamil.

| Encoder | English | Hindi (English-trained) | Tamil (English-trained) |
|---|---|---|---|
| Whisper-tiny (inside LatentSync, MuseTalk) | 0.98 | **0.83** | 0.97 |
| wav2vec2 | 1.00 | **0.86** | 0.97 |
| HuBERT | 0.99 | **0.87** | 0.98 |
| MMS (1,400 languages) | 0.99 | **0.84** | 0.98 |

(1.0 = perfect, 0.5 = guessing.)

- Hindi drops a lot. Tamil barely drops. This holds even for the multilingual encoder.
- When we train the detector on Hindi itself, it scores 0.97. So the information is there; what fails is the "English way" of reading it.
- **Caution:** the tool that turns Hindi script into sounds keeps a silent "a" that Hindi speakers drop. That could shift the Hindi labels in time. We must redo this with a proper Hindi pronunciation tool, and check against real lip video, before trusting it.

**Is this a real gap?** As far as our search shows, yes:
- PVSync (Oct 2026) measures articulation, but only with English sound classes, and has no Hindi.
- MuEx (2025, v2 2026) improves multilingual generation, but treats Hindi only as an unseen test language, rated by humans.
- THEval (CVPR 2026 Findings) covers six languages, none Indian.
- No paper we found probes lip-sync audio encoders on Indian languages.

**Proposed paper:** "Where does Indic lip-sync break? Auditing the data filter, the audio encoder and the judge." Three parts:
1. The filter audit (done): verified checking flips a fake Hindi bias, and finds a real Japanese one.
2. The encoder probe (piloted): English-learned audio features miss Hindi lip closures.
3. A fix: adapt the audio encoder on Indian speech, and show the generated mouths close properly on प, ब, म.

Target: Interspeech 2027 (deadline 10 Feb) or an ICASSP/ACM MM track.

## 6. Limitations to say out loud

- The "talking or not" labels came from an AI looking at 8 still frames, without sound. Two of us must re-label a sample with sound and report agreement (Cohen's kappa).
- TalkVid is already cleaned for quality, so we only see clips that passed those filters.
- The encoder pilot used audio only, and Hindi labels may be shifted by the silent "a".

## 7. Articulation test: result (run 7 Nov 2026)

We re-downloaded 237 of 242 verified talking clips and tracked the lips on every frame with face landmarks (MediaPipe). 236 clips had a clear face. For each clip we measured how wide the lips open and how fast the opening changes.

| | English | Hindi | Korean | Chinese | Japanese |
|---|---|---|---|---|---|
| Lip speed (how fast the opening changes) | 0.62 | 0.64 | 0.52 | 0.53 | **0.44** |
| Lip opening size | 0.21 | 0.20 | 0.15 | 0.16 | 0.16 |

- **Japanese lips move the slowest** of all five languages.
- **Slow lips mean low judge scores** in every language (strong link, p < 0.001).
- Japanese clips score 0.77 below English. Once lip speed is taken into account, the gap drops to 0.36 and is no longer significant. So lip speed explains **about half** of the Japanese problem.
- **Opening size does not explain it.** Korean opens even less than Japanese, and Korean is fine. That is why our earlier pixel test missed it.

**Verdict: partly supported.** The judge struggles with speakers whose lips move slowly, and Japanese speakers do that most. Caveat: this sample over-weights rejected clips by design, so we use it to explain scores, not to re-estimate rejection rates.
