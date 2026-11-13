# IndicSync: the Japanese angle (13 Nov 2026)

Read time: 5 minutes. Numbers come from files in this folder. Links are next to claims.

---

## 1. Where the Japanese idea came from

It was not a hunch. It came out of the data in four steps.

1. **Japanese was in the data as a control.** We added Korean, Chinese, Spanish, Japanese and others so we could tell "face looks East Asian" apart from "language". Hindi was the target. (`REPORT.md`, section 1, "Cross-lingual" row.)
2. **The numbers flagged Japanese.** Once clips were checked for "is this person really talking", Japanese lost 24% of good clips. English lost 10%. Korean and Chinese were fine. So face appearance was ruled out. (`REPORT.md`, R3.)
3. **The clip notes pointed at the lips.** In the blind check of clips, the note "small lip movement" came up 6 times for Japanese, 2 for Korean, 1 or fewer for every other language (`annotation/labels_blind_B.tsv`). A first pixel-based test of mouth motion failed to explain it (`REPORT.md`, R3, last paragraph).
4. **7 Nov, ~16:00, the landmark test.** We tracked 468 face points with Google's MediaPipe on 236 clips. The key moment: Korean mouths open *less* than Japanese ones, yet Korean clips score fine. So opening size could not be the cause. Lip **speed** could. Japanese lips were the slowest of the five languages. (`articulation/articulation_results.md`; session "IndicSync results explained plainly".)

Honest note: "size vs speed" was spotted after looking at the data. We measured both, but we did not say in advance that speed would be the one.

---

## 2. Is it already published?

**Short answer: I found no paper that measures it. Close neighbours exist.** (Searched arXiv, Semantic Scholar-style paper search, and the web on 13 Nov. Absence in a search is not proof, so we re-check before submission.)

| What exists | What it does | What it leaves open |
|---|---|---|
| [Seeing the Sound (MDPI Computers, 2024)](https://www.mdpi.com/2073-431x/14/1/7) | Says SyncNet "may be biased" toward English | Only a guess. No measurement |
| [MultiTalk (Interspeech 2024, KAIST)](https://arxiv.org/abs/2406.14272) | Lip-sync **generators** get worse on non-English | Does not test the **judge**, no lip-speed analysis |
| [Phoneme-viseme alignment (arXiv 2510.06612)](https://arxiv.org/abs/2510.06612) | Better multilingual generator, reports Japanese scores | No claim about judge bias |
| [PVSync (arXiv 2610.09223, Oct 2026)](https://arxiv.org/abs/2610.09223) | Better sync judge than SyncNet | No per-language analysis on the abstract page. Code not out yet |
| [AV-SyncBench (arXiv 2607.00726, Jul 2026)](https://arxiv.org/abs/2607.00726) | New sync benchmark (Synchformer etc.) | No language or lip-motion analysis |
| [Synchformer (ICASSP 2024, Oxford VGG)](https://www.robots.ox.ac.uk/~vgg/research/synchformer/) | The SyncNet group's newer sync model and benchmark | Not tested across languages |

**Strong support from human science (good for the paper's intro):**
- Japanese listeners use lip information less than English listeners ([Sekiyama & Tohkura 1991, JASA](https://pubmed.ncbi.nlm.nih.gov/1960275/); brain-imaging follow-up [Shinozaki et al. 2016](https://doi.org/10.1038/srep31388)).
- People tolerate more sound-lip delay when mouth movements carry less detail ([Shahin et al. 2017](https://doi.org/10.1080/23273798.2017.1283428)).

So the new part is: **a machine judge used to clean training data shows the same language effect, we measured it, and we can partly explain it with lip kinematics.**

---

## 3. What our data says now (including one correction)

Today I re-ran the lip analysis with extra checks (`articulation/deeper_analysis.py`, output `articulation/deeper_results.md`).

**Still true**
- Japanese lips move slowest: 0.47 vs English 0.62 (population-weighted).
- Slower lips mean lower judge scores. This holds after controlling for video quality, face size, speech share, frame rate and gender (+1.1 score per standard deviation of lip speed, p < 0.0001).
- The rule is the same in every language. Slopes do not differ by language (all interaction p > 0.2).

**Correction: "lip speed explains half" was too strong.**
- The 236-clip sample over-picks rejected clips on purpose. That shrank the Japanese gap to 0.77.
- Re-weighted to the real population, Japanese clips score **2.5 lower** than English (6.39 vs 4.03 average score).
- Lip speed explains about **15%** of that gap (95% range 2% to 33%). Not half.

**What this means:** slow lips are a real, measurable part of the story. Most of the Japanese penalty is still unexplained. That is good news for a paper: there is a real open question, and we have a method to chase it.

Experiment 3 (lip-voice coupling, running now): see section 7 at the bottom.

---

## 4. How the judge works, from first principles

- SyncNet looks at **5 frames of mouth (0.2 s)** and 0.2 s of sound.
- It slides the sound earlier and later and asks: which timing fits best?
- Score = how much better the best timing is than a typical timing.
- If the lips barely change across those 5 frames, every timing fits about the same. Score drops.
- Data pipelines (LatentSync) throw away clips scoring under 3.
- So any speaker or language with calmer lips loses training data. That feeds back into worse generators for those languages.

Three places it can break:
1. **Eyes:** too little visible motion in a 0.2 s window (what we measured).
2. **Ears:** the sound encoder was trained on English TV (BBC). Japanese sounds may map poorly.
3. **Link:** lips may follow the loudness of the voice less tightly in Japanese (Experiment 3).

---

## 5. The paper, and what to run

**Working title:** *Slow lips, low scores: language-dependent failure of lip-sync judges.*

**Claim to test:** the judge penalty for a language = (how little the lips move) + (how loosely lips follow the voice) + (judge-specific blind spots). We estimate each part.

| # | Experiment | Where | Cost | What it decides |
|---|---|---|---|---|
| E3 | Lip-voice coupling on the 236 clips | Laptop, running now | free | Is "link" a cause? |
| E4 | Same audit with **two stronger judges**: StableSyncNet (LatentSync) and Synchformer | HPC, RTX 6000 | free | If all judges penalise Japanese, the data itself carries less signal. If only SyncNet does, it is a SyncNet flaw we can fix. This is the key fork |
| E5 | Lip speed + coupling on **all** ~1,500 talking clips, not 236 | HPC, CPU | free | Tight error bars; real population numbers |
| E6 | Fix: **motion-aware threshold** (expected score given lip speed, learned on English, applied to all) | Laptop | free | Does it cut Japanese false rejections without letting bad clips in? |
| E7 | Re-check the blind "talking / not talking" labels with two humans, with audio | Team, 2 hours | free | Required. The current labels came from the AI using still frames. Report agreement (Cohen's kappa) |
| E8 | Add languages: Turkish, Vietnamese, more Indic | HPC | free | Is it Japanese, or "any low-motion language"? |

**Architecture changes we can recommend (the supervisor's question):**
1. **Longer window.** 5 frames is too short for slow lips. StableSyncNet uses 16. Test 5 vs 16 vs longer on Japanese.
2. **Motion-aware score.** Divide the score by what lip speed predicts. Same keep-rule, fair across languages. Cheapest fix, testable this week (E6).
3. **Multilingual sound encoder.** Swap the MFCC input for a multilingual self-supervised encoder (for example wav2vec2 / mHuBERT features).
4. **Report per-language rejection** at a fixed false-accept rate as a standard benchmark number.

Our earlier result already says where *not* to fix it: retraining only SyncNet's last layers raised Japanese scores without judging better (`REPORT.md`, R6).

---

## 6. Other directions, ranked

1. **(Lead) Language-fair sync judges.** Above. We have data, a finding, and clear next runs. Venues: Interspeech, ICASSP, or a CVPR/ICCV workshop on generative video.
2. **Do humans notice lip-sync errors less on calm lips?** Show the same clips with small delays to Japanese, English and Hindi viewers. If humans also miss errors on slow lips, the judge mirrors people; if not, the judge is wrong. Prior work suggests a real effect (Sekiyama; Shahin). Needs an online panel, which costs money, so it needs your approval first.
3. **IndicViseme / audio encoders miss Hindi lip closures** (pilot: 0.83 Hindi vs 0.97 Tamil). Keep as paper two.
4. **AI avatar vs real talking head perception.** Crowded in 2026 (for example a [preregistered N = 2,000 study](https://arxiv.org/abs/2603.18868); [human detection of AI video](https://arxiv.org/abs/2611.01990)). Only worth it if narrowed to something nobody covers, such as Indian-language short-form creators. Lower priority.

**Bohni link:** Bohni's reels use lip-sync models trained on data cleaned by these judges. A motion-aware judge is also a better quality gate for Bohni renders, and calm, natural Indian speakers would stop getting flagged as "bad sync".

---

## 7. Experiment 3 result (lip-voice coupling)

Ran 13 Nov on the same 233 re-downloaded clips (`articulation/coupling_results.md`). Coupling = how tightly the lip opening rises and falls with the loudness of the voice (2 to 7 Hz, the syllable rhythm).

| | English | Hindi | Chinese | Korean | Japanese |
|---|---|---|---|---|---|
| Lip-voice coupling | 0.30 | 0.26 | 0.25 | 0.23 | **0.20** |
| Syllable rate of the sound (per s) | 3.7 | 3.8 | 3.8 | 3.6 | 3.6 |

- Japanese is lowest: 0.10 below English (95% range 0.04 to 0.16).
- The **sound** runs at the same syllable rate in every language. So Japanese speakers do not talk slower. Their lips do less per syllable.
- Lip speed and coupling each predict the judge's score on their own. Together they explain about **a third** of the Japanese gap (95% range 12% to 60%).
- Still correlational. The causal test is in `hpc_next/CAUSAL_STUDY_DESIGN.md`.

---

## 8. What to say in the viva today

1. "We tested the Hindi claim properly. It flipped. The real gap is Japanese, 24% of good clips lost."
2. "We traced part of it to lip speed. Japanese lips move slowest, and slower lips get lower scores in every language."
3. "We then re-weighted our sample to the real population. Lip speed alone explains about 15% of the gap, not half. Adding how tightly lips follow the voice, where Japanese is also lowest, brings it to about a third. The sound itself runs at the same syllable rate, so Japanese lips simply do less per syllable."
4. "Next: three judges on the same clips. If all fail on Japanese, the signal is weaker in the data. If only SyncNet fails, we have a fixable flaw. We have the cluster scripts ready."
5. "I found no paper that measures this. The human-perception literature predicts it."

Limitations to say out loud: AI-made talking labels (need human re-check), 236 clips for the lip test, one judge so far.
