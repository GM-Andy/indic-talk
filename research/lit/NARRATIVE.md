# One narrative for the paper (proposal, 28 Nov 2026)

Status: proposal for Tanmay. Built on results as of 28 Nov 09:10 UTC (all exploratory, dev splits),
including the 09:10 correction in `swarm/pj_bias_taxonomy.md`: the "lag contrast is an articulation
meter" explanation and PJ's TalkVid gain were artefacts of English clips with real AV offsets, and are
withdrawn. Literature basis: `map.md`, `novelty.md`, `sweep/*.md`, 140+ cards. Process: `PROCESS.md`.

## 1. The one sentence

**Lip-sync judges are used as pass or fail tests of synchrony, but their scores also measure how
much familiar, visible lip evidence a clip carries. A fixed threshold therefore rejects in-sync
speech that is slow, degraded, or in a language the judge did not train on. The fix is to give the
judge the missing evidence (multilingual training) and to let it say "not enough evidence" instead
of "out of sync".**

Working title: *Sync judges measure evidence, not only synchrony.*

## 2. The idea from first principles

Treat any judge as a hypothesis test. H0: the audio belongs to these lips at this offset. The judge
returns a score s, and pipelines reject the clip when s < t for one fixed t.

How far in-sync scores sit from out-of-sync scores depends on how much usable evidence the clip
holds for that judge: how much the lips move per second, how clearly the mouth is seen (frame rate,
compression, occlusion), and how familiar the speech is to the judge's learned features (its
training language). Call this E. The false accept rate is fixed once, on English swapped audio, so
it does not move. The false reject rate rises as E falls. No pipeline asks whether a clip had
enough evidence to be judged.

What each piece of evidence says:

| Observation | Fits the evidence picture because | Kind of evidence | Source |
|---|---|---|---|
| Slowing speech lowers confidence in 11 of 11 judges, swap AUC flat; speeding up does not raise it | Fewer distinctive mouth events per window, same sync | Causal (paired, processing-matched ladder) | `swarm/redteam_verdict.md` |
| fps 8, crf 34 to 40 and mouth occlusion raise false rejects; a forehead patch of the same size does nothing | Removes mouth evidence only | Causal, 11 judges, replicated on VoxBlink2 | `swarm/redteam_verdict.md` |
| The same quality loss hits the languages a judge did not train on hardest, and the language flips when the training language flips (AV-HuBERT en vs ja) | Unfamiliar speech starts nearer the threshold | Causal (judge swap), TalkVid; direction holds on VB2 | `swarm/redteam_verdict.md` |
| Fine-tune language moves the Japanese gap (StableSyncNet T = 0.60 SD, 3 seeds); PJ en+ja vs en lowers the ja gap on two datasets | Familiarity lives in the learned features | Causal, size-confounded for PJ (matched arms requeued) | `d1_trainlang`, `pj_bias_taxonomy.md` s4 |
| On clips truly in sync, the Japanese deficit is present at the correct lag (distance at zero: gap 1.85 SD) | The deficit is in the features, not in a score formula | Observational | `pj_bias_taxonomy.md` s1 |
| Low lip speed raises false rejects for every judge (6 to 16 points) after adjusting for language and dataset; motion matching halves LSE-C's ja gap | Articulation is part of E | Observational | `benchmark/RESULTS.md` s4; `pj_bias_taxonomy.md` s4 |
| English-calibrated judges have worse Brier on Japanese with AUC flat | Miscalibration, not lost discrimination | Observational | `decision_models/CALIB_RESULTS.md` |
| Cohort z-scoring fixes only the false-accept tail and costs English accuracy | Rescaling moves errors; it adds no evidence | Measured | `benchmark/RESULTS.md` s5 |
| Adding Japanese to a SyncNet fine-tune narrows the gap and slightly improves overall accuracy | Training data raises E | Measured, 3 seeds | `benchmark/RESULTS.md` s5 |

Articulation and language are two sources of the same missing quantity, with the same harm
following from the same operating rule. That is the spine.

## 3. A second, methodological finding the field needs
Source clips are not as in sync as assumed, and not equally across languages. About a third of
"in-sync" clips sit 2 or more frames off (two independent judges agree), and in TalkVid the English
clips carry more real offsets than the Japanese ones. Our own first explanation was fooled by this.
Any comparison of judges across groups with a fixed-lag score is confounded unless offsets are
measured first. Confidence scores, in turn, accept 52% to 96% of clips shifted by 0.4 s, so they
do not catch these offsets either. Rule for practitioners: estimate and correct the offset, then
judge.

## 4. Contributions as refutable claims (one figure each)

1. **Cause (Fig. 1).** Removing mouth evidence with sync fixed (slower speech, low fps, compression,
   occlusion; forehead control) raises false rejects at fixed false accept in every judge, with
   discrimination nearly unchanged. Kill: AUC falls as much as confidence on held-out speakers.
2. **Familiarity is evidence (Fig. 2).** Changing only the training language changes which languages
   pay, and the deficit is in the features at the correct lag. Kill: the matched-size language arms
   show no effect, or the flip fails on VB2 split B.
3. **Harm (Fig. 3).** At the operating points in use (LSE-C >= 3, conf >= 4, 1% false accept),
   filters remove in-sync Japanese and low-articulation speakers at several times the English rate
   (D2: SyncNet ja +14, Synchformer ja +13 points at 1% FA, in all three datasets), and AUC hides it.
   Kill: the gap vanishes with per-dataset thresholds on offset-corrected clips.
4. **Benchmark (Fig. 4).** The first benchmark of sync judges as filters: false rejects at fixed false
   accept, per group, threshold transfer across datasets, offset blindness, and stability under
   nuisances. English AV-HuBERT is the best filter; LatentSync's StableSyncNet loses one in four good
   clips. Kill: rankings flip on held-out speakers.
5. **Fix (Fig. 5).** Two parts. (a) Add evidence: a language-mixed fine-tune closes the gap without
   hurting English (size-matched arms decide this). (b) A three-way decision (accept, reject,
   insufficient evidence) built on per-window evidence, so low-evidence clips are held back for
   more frames instead of discarded. The novel deep-learning piece is open: the predictive judge
   (PJ) is no better than SyncNet's own embeddings on VB2 once offsets are handled (ja gap 0.60 vs
   0.66). Kill rule: if neither PJ with an offset search nor a multilingual PJ beats the language-mixed
   SyncNet fine-tune on pooled FRR and gap, the paper's fix is "multilingual training plus
   abstention", and PJ moves to the appendix.

Held-out check: VoxBlink2 split B speakers, scored once, plus VividHead with predictions written in advance.

## 5. What goes where (stop the scatter)

| Main paper | Appendix | Drop from this paper |
|---|---|---|
| Evidence dose ladders (speed, fps, crf, occlusion, forehead); training-language swaps; FR at fixed FA by language and articulation; filter yield; offset confound and offset blindness; judge benchmark; multilingual fine-tune; abstention | Gender / F0 effect for StableSyncNet (unconfirmed); Synchformer probes; erasure (removes top-variance directions, not motion); Hindi (does not replicate); 11-judge tables; PJ unless it passes its kill rule | Lag-contrast explanation (withdrawn); cohort z as a fix (fixes the FA tail only, report as a baseline); decision-model LLMs; "judges prefer more lip speed" (fast side flat); mouth-amplitude warps (weak handle) |

## 6. Why people will cite it
- Every talking-head paper reports LSE-C, and most filter with SyncNet confidence (LatentSync < 3,
  PVSync < 4). This says when that number is wrong and for whom, and gives a protocol: correct
  offsets first, report FRR at fixed FAR per group, allow abstention.
- The practice is old and wide: DeepMind's 20-language dubbing corpus (2011.03530) kept about 5% of
  segments after an "aggressive" sync-confidence threshold, with no per-language retention reported.
- It turns folklore ("SyncNet deviates on non-English", DH-FaceVid-1K; Nayak 2022; Oskooei 2025,
  all without controls) into a measured, causal account that also covers slow speakers and
  degraded video.
- The benchmark is reusable: a ranking of judges as filters that nobody has published.

## 7. Applications beyond cleaning training data
1. **Evaluation metric for generators.** LSE-C ranks slow-speaking or non-English generations lower for
   reasons unrelated to sync, so cross-language comparisons of generators are biased. Human studies
   already find LSE-C/D agree with people below chance (Zhang 2024, arXiv 2403.06421).
2. **Training loss and reward.** Wav2Lip's expert, LatentSync's SyncNet loss, SyncNet-based rewards
   (SyncReward) and lip-sync losses in AV speech translation push models toward whatever raises
   confidence. The bias flows into the generator [inference; test before claiming].
3. **Deepfake detection.** Sync-based detectors already behave differently by language and group:
   MAVOS-DD flags 15.0% of real clips as fake for unseen languages vs 11.5% in-domain; BabelFake reports
   SpeechForensics AUC 81.1 for White vs 74.7 for non-White speakers. Flagging real people as fake is a
   direct harm, and abstention is the remedy.
4. **Active speaker detection, diarisation and corpus building.** Pipelines that pick the speaking face
   with SyncNet (VoxCeleb, LRS-style builds) under-collect low-evidence speakers, and the bias
   compounds into every model trained on those corpora.
5. **Dubbing, AV speech translation, broadcast and video-call sync monitoring.** These need the offset,
   not the confidence; our offset results say to use a calibrated offset test.
6. **Pronunciation assessment and accessibility.** An L2 study already finds lower AV sync stability
   for non-native speakers (arXiv 2609.06788, weak evidence). Reduced articulation is common in some
   clinical and older speakers [inference]; a judge that abstains matters for tools used by them.

## 8. Novelty check, including the judge benchmark
Full audit: `novelty.md`. Short version after 140 cards (about 32 read in full):
- No paper reports a lip-sync judge's error rates by language or articulation on real in-sync speech,
  or the language yield of a SyncNet filter. Closest: Nayak ICMI 2022 (German dubs, no controls),
  Oskooei 2025 (one identity, three languages, no statistics), DH-FaceVid-1K (one sentence).
- Align Then Reason (2610.00825) is the only judge paper with cross-language calibration (AUC 0.751
  zero-shot, 0.875 after refitting two constants on 300 in-language clips). It uses a text-conditioned
  judge and synthetic corruptions, so it supports, rather than pre-empts, our calibration findings.
- "What do AV sync metrics actually measure?" (2608.25157, ECCV 2026 workshop, non-archival) audits
  general AV metrics as instruments on 75 sound-event clips. No speech, no lip-sync judges, no
  groups. Closest in spirit; cite as concurrent.
- Benchmark novelty: prior work compares judges by offset accuracy (SyncNet, VocaLiST, Synchformer,
  PVSync), human correlation (THEval, Zhang 2024, PVSync) or AUC. We found none that evaluates sync
  judges as filters at fixed false accept with per-group false rejects, threshold transfer, or
  offset blindness. The operating-point idea is borrowed from speaker verification (DET curves, NIST
  SRE); say so.
- The general mechanism is known and must be cited: selective classification magnifies group
  disparities (Jones et al. ICLR 2021), one threshold on a shared score (NIST FRVT, IR 8280),
  duration- and language-aware calibration in speaker verification (Mandasari 2013, Thienpondt 2021),
  AS-norm and FairCal for normalisation, and learned-scorer filters dropping non-English data (Hong et
  al. 2405.08209, CLIP-score filtering in DataComp). Our contribution is the evidence for AV sync,
  causal doses, the harm, the benchmark, and the fix.

## 9. Risks (answer before freeze, 6 Dec)
1. "Less evidence should lower confidence." Answer: we show discrimination next to confidence at each
   dose; the claim is confidence falling more than discrimination, and the fix is a third output.
2. Offsets by language confound fixed-lag scores (we were caught once). Answer: measure and correct
   offsets per clip before every comparison; report results on offset-checked clips.
3. Size confound in language-mix training. Answer: matched-size arms (requeued).
4. Edit artefacts in speed ladders. Answer: processing-matched null; a natural-rate control within
   speaker is still needed.
5. Language confounded with dataset. Answer: the Japanese gap appears in all three datasets; Hindi does
   not, and we say so.
6. The fix may be "only" multilingual training. Answer: that is still useful if shown size-matched and
   paired with abstention; the novel judge is a bonus, not the spine.
