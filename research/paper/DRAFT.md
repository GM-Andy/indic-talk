# Paper draft: abstract, outline, introduction, limitations (28 Nov 2026)

Target: Interspeech 2027 (4 pages + 1 page references; check the 2027 call for the abstract limit, last years
allowed about 200 words [estimate]). Working title, kept from NARRATIVE.md:
**Lip-sync judges measure evidence, not only synchrony.**
Plainer alternative: *Lip-sync filters reject in-sync speech that is slow, degraded or unfamiliar.*

Placeholders `{key}` are filled from confirmatory runs only (claim ids from CLAIMS.md). The dev value next to a
placeholder is for orientation and must not be quoted. Citation keys are lit card ids; `[CITATION NEEDED]`
marks a source with no card yet.

## 1. Abstract (182 words)

Talking-head generators are trained on video that a lip-sync judge such as SyncNet has filtered, and are
scored with the same judges. A filter keeps a clip when the judge's confidence passes one fixed threshold,
which assumes that confidence measures synchrony alone. We test this assumption on {n_judges} judges and
three multilingual datasets. With synchrony held fixed, removing visible mouth evidence (slower speech, lower
frame rate, compression, mouth occlusion) lowers confidence in true clips, while at moderate doses the judges
still separate true from mismatched audio; covering the forehead instead has no effect. Changing only a judge's training
language changes which languages it rejects. At a threshold that accepts 1% of English mismatched clips,
judges reject {C2.ja_gap} more in-sync Japanese clips than English ones and {C2.artic_gap} more
low-articulation clips, and ordinary quality loss widens the language gap to {C2.degraded_gap}. AUC hides
these errors. A size-matched multilingual fine-tune with degradation augmentation cuts the gap by
{C3.eda_cut} without hurting English accuracy, and a three-way judge that can answer "not enough evidence"
holds back {C3.routed} of the remaining false rejects. We release a benchmark of judges as filters and a
protocol for using them.

Dev orientation only: C2.ja_gap SyncNet +14 points; C2.artic_gap +6 to +16; C2.degraded_gap +19 to +26 at fps 8
or crf 40. The fix sentence is conditional on EDA-H1 and SJ-H1; if either fails, rewrite it as the negative
result in CLAIMS.md claim 3.

## 2. Outline (4 pages)

| Section | Content | Main evidence | Space |
|---|---|---|---|
| 1 Introduction | Below | | 0.75 p |
| 2 Setup | Judges (SyncNet, StableSyncNet, Synchformer x2, AV-HuBERT x6, Wav2Lip expert in appendix); data (TalkVid, MultiTalk, VoxBlink2; split B held out); score = offset-invariant confidence (max over +-3 frames); negatives = 20 swap donors + hard shifts; operating point = 1% FAR on English swaps; speaker-clustered bootstrap | | 0.6 p |
| 3 Evidence moves confidence (claim 1) | Dose ladders with forehead control and AUC per dose; training-language swap and the flip | **Fig. 1**: FR change at fps 8 by language, English-trained vs Japanese-trained AV-HuBERT, same clips. **Fig. 2**: confidence and AUC vs dose (speed, fps, crf, occlusion, forehead) for the core judges | 0.9 p |
| 4 Harm as filters (claim 2) | Benchmark of judges as filters; FRR by language and articulation, clean vs degraded; threshold transfer; offsets | **Table 1**: FRR at 1% FAR, AUC, per group. **Fig. 3**: FRR by language x dose | 0.7 p |
| 5 Fix (claim 3) | EDA-FT 2x2 and XWC-M vs two-way score, cohort z, EASJ | **Table 2**: FRR, gap, FA, abstain rate per method | 0.6 p |
| 6 Related work, limitations, conclusion | Organised by idea: judge evaluation, group disparity in thresholded scores, multilingual AV models | | 0.45 p |

Fig. 1 must carry the paper alone: same architecture, same clips, same edit, and the language that pays flips
with the training language.

## 3. Introduction

Lip-sync judges are networks that score whether a face and a voice belong together at the right time.
SyncNet [syncnet_accv2016] and its successors [arxiv_2401.16423, arxiv_2412.09262, arxiv_2610.09223] serve
three roles in talking-head work: they filter training data, they report quality as LSE-C and LSE-D, and they
supply training losses [arxiv_2008.10010, arxiv_2412.09262]. As filters they are used with one threshold on
confidence. LatentSync keeps clips with SyncNet confidence of at least 3 [arxiv_2412.09262], and a
20-language dubbing corpus kept about 5% of its segments after a sync-confidence filter, with no per-language
retention reported [arxiv_2011.03530].

A fixed threshold is a hypothesis test with one cutoff for every clip. Its false reject rate depends on how
far true clips sit from mismatched ones, and that distance depends on how much usable evidence a clip gives
the judge: how much the lips move, how clearly the mouth is seen, and how familiar the speech is to features
learned mostly from English. If confidence tracks this evidence, a filter tuned on English will remove
in-sync speech that is slow, degraded or in another language, and nothing in the standard pipeline would
show it.

Practitioners have reported that SyncNet scores non-English speech lower [dh_facevid1k, nayak2022_syncnet_full,
oskooei_computers2025], but without controls for offsets, content or recording conditions, and without error
rates. Work that evaluates judges compares offset accuracy, AUC or agreement with human ratings
[arxiv_2401.16423, arxiv_2610.09223, arxiv_2403.06421]; none reports false rejects per group at a fixed false
accept rate, which is how a filter is used. The general mechanism, one threshold on a shared score producing
group disparities, is known from face recognition, speech recognition and selective classification
[nist_ir8280_2019, koenecke_pnas2020, CITATION NEEDED: Jones et al. ICLR 2021]. Align Then Reason
recalibrates a text-conditioned dubbing judge across languages [arxiv_2610.00825], and a concurrent audit
asks what general AV sync metrics measure on non-speech sounds [arxiv_2608.25157]. Neither tests speech judges
across languages or articulation.

We test the assumption with interventions that hold synchrony fixed. We degrade only the mouth (lower frame
rate, compression, occlusion), with a forehead patch of equal size as control, and slow speech with a
processing-matched null. We swap the training language of one architecture and score the same clips. We then
measure each judge as a filter: false rejects at 1% false accept on English mismatched audio, per language and
articulation band, after estimating each clip's audio-visual offset.

Contributions:
1. **Confidence follows evidence.** Removing mouth evidence lowers confidence in {n_judges_dose} of
   {n_judges} judges with swap AUC nearly constant at moderate doses, and swapping the training language of
   one architecture, at matched data size, changes which languages lose confidence (Fig. 1, Fig. 2; split B,
   {n_spk_B} speakers).
2. **The harm is selective and hidden by AUC.** At 1% FAR, Japanese and low-articulation speakers are
   rejected {C2.ja_gap} and {C2.artic_gap} more often, and the language gap grows to {C2.degraded_gap} under
   ordinary quality loss (Table 1, Fig. 3; 600 speakers per language).
3. **A benchmark of judges as filters** with a protocol: estimate offsets first (about a third of
   "in-sync" source clips are 2 or more frames off), report FRR at fixed FAR per group, and do not transfer
   thresholds across datasets (Table 1).
4. **A fix with two parts**, built from known methods: multilingual training with degradation augmentation,
   and a conformal three-way decision with a "not enough evidence" output (Table 2). [Conditional on
   EDA-H1 and SJ-H1.]

We test four languages (English, Japanese, Korean, Chinese) and three datasets; effects for other languages
and for downstream generator quality are not measured here (Section 6).

## 4. Limitations (for Section 6 and the reviewer response)

1. Four languages, all from web video. Hindi gave a dataset-specific result that did not replicate
   (LEDGER A); we report it rather than generalise to "all non-English speech".
2. No physically verified synchrony. "In-sync" rests on source metadata, offset estimates from two judges
   that agree within 1 frame for 96% of clips, and a blind hand-labelled gold set of {n_gold} clips.
3. Language is partly confounded with dataset, channel and recording conditions. The Japanese gap appears in
   all three datasets and the training swap holds clips fixed, but residual confounds remain for
   between-speaker gaps.
4. Training-language effects use {size-matched arms | off-the-shelf checkpoints}; off-the-shelf AV-HuBERT
   checkpoints differ in corpus and size as well as language.
5. The speed ladder uses frame interpolation and time stretching. A processing-matched null controls for
   re-encoding, not for every interpolation artefact.
6. Not every judge shows every effect. Synchformer-AudioSet and the Wav2Lip expert show no language-selective
   harm; StableSyncNet shows no clean Japanese gap. We report counts, not "all judges".
7. We measure which clips a filter removes, not how their removal changes a generator trained on the rest.
8. The fix uses known techniques. The three-way judge's false-accept guarantee holds for English calibration
   data only; for other languages it is measured, not guaranteed.
9. Dev data were reused across many exploratory analyses; VividHead was used in exploratory runs and is not
   a clean held-out set (LEDGER D). Claims rest on split B, scored once.
