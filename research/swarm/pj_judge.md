# Swarm worker: a new judge from first principles (predictive sync judge, PJ)

27 Nov 2026. Owner: JEPA thread. Prereg: `research/judge/PREREG_PJ.md`.

## 1. What a sync judge should compute
A judge is asked one question: is this audio the one these lips are saying, at this offset? Today every judge answers with one number, an agreement margin (SyncNet LSE-C, cosine, offset softmax). That number mixes three things:
- whether the clip is in sync;
- how much visible evidence the clip carries (a slow, small-mouthed speaker gives a small margin even when perfectly in sync);
- how familiar the speech is to the judge (AV-HuBERT trained on English rejects 92% of Japanese clips, trained on Japanese 12%, same swap AUC).
A fixed threshold on that number turns "little evidence" and "unfamiliar" into "reject". That is the bias.

From first principles, the right output is a test, not a margin: "how surprising is this agreement if the audio were not this clip's audio?" The answer must be computed against the clip itself, because only the clip knows how much evidence it carries.

## 2. The judge
Three parts, each a known idea applied for a stated reason.
1. **Remove what cannot carry sync.** Anything constant over a clip (voice, channel, language identity, how wide the mouth opens on average, overall motion size) says nothing about timing. Both streams are centred and scaled per clip before scoring. (Per-clip normalisation.)
2. **Score by prediction in latent space.** Head A predicts the audio latent at each frame from the lips around it, with a predicted variance (frames with no visible articulation get wide predictions and count for little). Head G asks how much of the lips' unpredictable motion the audio explains: 1 - err(past lips + audio) / err(past lips). G is scale free: a slow speaker has small lip innovations, but the share explained by the right audio is still high. (JEPA-style latent prediction with a frozen target; heteroscedastic regression; normalised Granger / transfer entropy.)
3. **Calibrate against the clip's own null.** The same statistic is computed with the audio of 300 other speakers. The clip's score becomes a rank p-value. Under a swap, the true audio is just another non-matching audio, so false accepts are held at the chosen rate for every clip, whatever its language or articulation. (Cohort normalisation / conformal rank test.)
The audio side is MMS, a multilingual model trained on 1,100+ languages, frozen, so the target space has no single training language. The trainable part is about 3 M parameters [checked on the synthetic test: 3.28 M].

## 3. Why this could beat existing judges
- Equal false accepts by construction (part 3), so a single threshold no longer favours English.
- Scale-free scoring (parts 1 and 2), so low articulation lowers power, not the score's location.
- Language-neutral target (MMS) and English-only training: if Japanese is not penalised, the gain cannot be Japanese exposure.
What it cannot beat: a clip with almost no visible articulation genuinely carries less evidence. The honest output there is "not enough evidence", which the decision sibling's sequential judge turns into abstain instead of reject.

## 4. What is new and what is not
Not new: JEPA-style prediction (AV-JEPA, MJEPA 2026), cohort normalisation, Granger causality, conformal tests. New, as far as the lit sweep found (`lit_sweep.md`): a sync judge that (a) scores sync as normalised predictive information against the clip's own self-predictability, (b) gives an exact per-clip false-accept guarantee, and (c) is shown to remove a language and articulation penalty with English-only training. The paper claim is the judge plus the evidence that each part is needed (ablations synA, noScale, raw vs calibrated).

## 5. Plan and status
- Code written and tested on synthetic data (sync detection, offset recovery, conformal p-values): `research/judge/`.
- Queue tasks `bk-pj-*` (smoke, features for design dev and MultiTalk train tracks, MMS for TalkVid speed versions, 7 training arms, scoring with 300-clip cohort, analysis).
- If PJ on frozen SyncNet lip features passes outcome 1 to 3, next is the same objective with a lip encoder trained end to end on multilingual data (VoxBlink2 scrape), which removes the last English-trained component.
- Course talk (2 Dec): establish (SyncNet false rejects by language at 1% FA), diagnose (calibration vs evidence, the 2 x 2 judge x calibration split), fix (PJ).
