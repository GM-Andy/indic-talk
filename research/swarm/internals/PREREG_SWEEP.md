# Prereg: wider internals sweep (swarm worker 2, written 27 Nov 2026 before any run)

Code: `hpc_next/probe_lib.py`, `40_probe_conv.py`, `40_probe_synch.py`, `40b_probe_analyse.py`, `41_avh_graft.py`, `42_avh_layer_probe.py`, driver `40_probe.sbatch`, tasks `hpcq/backlog/swarm_internals.json`. CPU test: `python hpc_next/test_probe_sweep.py` (random-weight SyncNet, synthetic clips; passes).

## Question
Where inside each judge does articulation evidence (mouth motion size, speaking rate) enter the score, where does language (training-language familiarity) enter, and are they the same thing? What must a judge avoid if it is not to carry the bias?

What we already have, and its gaps:
- Synchformer logit lens: ja margin gap 1.04 SD at block 2, 0.14 SD at the logits (descriptive).
- SyncNet v2 erasure of 4 "motion" directions cut the ja gap 32%, but the top 4 variance directions cut 40%. Specificity is not shown.
- AV-HuBERT base en vs base ja: same architecture, swapped training language, gap moves about +2.7 SD. Nobody has located it inside the network.

## Data
577-clip TalkVid set (`results_hpc/judge_sample.csv` with the headline exclusions), versions r076, r100, r132, plus pixel mouth-gain versions of r100 (alpha 0.5 and 1.5, made in memory by `internals_lib.motion_gain`; audio and timing untouched). Unit of analysis: speaker. Halves by md5 of the speaker id: half A fits every direction, half B reports every geometry number. Interventions are scored on en, ja, ko.

Note on the speed edits (corrected by the red team, 27 Nov 23:16 UTC): r076 and r132 are each single pass (one RIFE pass, one atempo); only r1null is double processed. The rate direction is fit from r132 minus r076. Residual risk: r076 interpolates more frames than r132. Refit on the matched ladder (r087, r099, r101, r115) when it lands.

## Judges and layers
SyncNet v2 (plus a random-init copy as the architecture control for probes), StableSyncNet, Wav2Lip expert: up to 6 tapped layers per tower (activations inside each conv stack and the final embedding), pooled per window. Synchformer (both checkpoints): the residual stream of the global transformer after the input and after each of the 3 blocks, visual and audio token positions separately. AV-HuBERT: hidden states already saved by `bk-int-avh`, and whole weight groups for grafting.

## Tests
S1 Probes (descriptive). Speaker-grouped 5-fold linear probes per layer: log lip speed (all clips, English only, Japanese only), language (en vs ja AUC, en vs all), judge score. Control task: speaker-permuted labels. A layer "encodes" a variable if its probe beats both the control task and the random-init SyncNet at that layer. Lip speed is probed within English as well, because across languages a lip-speed probe could just read language.

S2 Geometry (descriptive, half B). Cosines between the rate, amplitude and language directions. Japanese deficit along the judge's own rate and amplitude axes, also as an equivalent factor ("to this layer, Japanese looks like English slowed to x times"). Share of the en-ja mean difference that lies in span(rate, amp), against 2/C for a random plane.

S3 Erasure (causal for the rest of the network). At each layer, project out a direction at every position (rank-k orthogonal projection centred on the English mean; the textbook INLP or LEACE idea without whitening) and rescore. Real directions: rate, amp, lang, artic = span(rate, amp). Controls, rank matched: random directions (3 seeds), top English principal components.
Decision rule: a direction carries the gap at a layer if (a) it removes >= 30% of the ja gap with the bootstrap CI above 0, (b) it beats the best rank-matched control by >= 10 points with the paired CI of the difference above 0, and (c) same-language swap AUC drops by <= 0.02. Anything else is reported as "not specific".

S4 Steering (causal). Japanese clips only: add beta d, with beta the English minus Japanese mean projection on half A. Controls: random unit directions at the same beta (2 seeds). Prediction if articulation explains the gap: steering along rate or amp at the earliest layer where (S1) lip speed is encoded closes >= 30% of the gap, and random steering < 10%. Steering along lang is a ceiling: it should close most of the gap by construction, and the interesting number is the layer at which it first does so with swap AUC intact.

G1 to G3 AV-HuBERT grafting (causal, training language). Replace one weight group of the English model with the Japanese model's (front-ends, one encoder layer, a prefix of layers, a suffix) and rescore; also the reverse. Runs only if the two checkpoints share an initialisation (median layer weight cosine >= 0.3; checked and written out first). Sanity: grafting everything must reproduce the donor. G1: which single group moves the gap most. G2: the shortest prefix that carries >= 50% of the full swap. G3: if front-ends alone carry >= 50%, the familiarity effect is perceptual (early); if only late layers do, it is in the readout. CKA between the two models per layer (42) is the descriptive companion.

## Not claimed
Probe accuracy is not a mechanism. Only S3, S4 and G are interventions, and they are causal for the network downstream of the edit, not for the world. The erase is a known technique. Exploratory: this is a sweep to find where to look; any claim for the paper needs a confirmatory rerun on held-out data (VoxBlink2 split B).

## Budget [estimate]
SyncNet ~3 GPU-h, StableSyncNet ~8, Wav2Lip ~3, Synchformer ~3, grafting ~3 (24 GB slice or a shared H200 worker), probes on AV-HuBERT ~1 CPU-h. Smoke runs first (3 clips per language).

## Addendum S5 (27 Nov 2026, 23:10 UTC, after sw-int-graft and sw-int-avhprobe, before any stitching run)
Grafting was skipped by its own gate: the English and Japanese AV-HuBERT checkpoints do not share an initialisation (median encoder-layer weight cosine 0.001). Layer probes on the bk-int-avh hidden states (descriptive): the English model's ja gap is 1.51 SD already at the encoder input and 1.92 at the last layer; the Japanese model's is 0.73 at the input and falls steadily with depth to -1.04. Language is linearly decodable at every layer of both models (AUC 0.86 to 1.00), so decodability does not separate them.
S5 front-end stitching (`43_avh_stitch.py`, known technique: Lenc and Vedaldi 2015, Bansal et al. 2021). Map one model's front-end output into the other's with a ridge linear stitch fit only on English clips of speaker half A; score only clips outside the fit set. Conditions per recipient: self stitch (control, must reproduce raw), donor stitch (video, audio, both), random-init front-end stitch (floor).
Decision rule: the English penalty "lives in the front-ends" if recipient en with donor (Japanese) front-ends removes >= 50% of the raw ja gap (CI above 0.25) while self stitch keeps >= 80% of it and swap AUC stays within 0.02 of self stitch; it "lives in the transformer" if donor stitching removes < 25%. Otherwise mixed. The reverse recipient (ja with English front-ends) is the symmetric check.

## Addendum S6 (27 Nov 2026, 23:25 UTC, before any run): StableSyncNet en-FT vs ja-FT weight grafting
The fine-tune pair shares an initialisation (public stable_syncnet.pt) and differs only in fine-tuning language, so it is a language-only handle (the AV-HuBERT pair also differs in domain: LRS3 TED vs ReazonSpeech TV). `44_stable_graft.py` swaps weight groups (whole visual or audio tower, each down block, prefixes, suffixes) from the donor into the recipient and rescores. Seeds 42 and 43 run separately (replication). Weight cosines are written first.
Decision rules, recipient en-FT: the effect of the Japanese fine-tune is "in the visual tower" if the visual-tower graft moves >= 60% of the full graft's change in ja gap and the audio-tower graft <= 30% (and the reverse for "audio tower"). The smallest block set reaching >= 50% of the full change (prefix or suffix) is reported as where it lives. Only conclusions that hold in both seeds are reported as findings. If the full graft changes the ja gap by less than 0.2 SD (CI includes 0), there is nothing to localise and the arm is reported as null.

## Addendum S5b and S7 (28 Nov 2026, written after sw-int-stitch and sw-int-synch-pmax, before the runs below)
S5b matched-fidelity stitch control (`43_avh_stitch.py`, condition `stitch|self_v_lowfid`). The donor video stitch reaches only held-out English R^2 of about 0.35. A self stitch is passed through a rank-k PCA bottleneck, k picked so its held-out English R^2 is closest to the donor's. Rule: the donor video front end counts as carrying the gap only if donor_v removes at least 15 points more of the gap than self_v_lowfid, with the paired speaker-bootstrap CI above 0. If self_v_lowfid removes as much, the 41% is information loss, not a language-specific front end.

S7 Synchformer follow-up (pmax score, both checkpoints, langs en, ja, ko, zh, hi). (a) Held-out speakers: every share is also reported on speaker half B only, the half not used to fit directions. The visual-L0 lang erase result counts only if it passes the S1 rule on half B. (b) Static vs dynamic: at layers 0 and 1 the lang and rate erases are split into the clip-mean component along the direction (static) and the within-clip deviations (dynamic). If static removes at least 2/3 of what the full erase removes, the direction is read as a per-clip appearance or recording-domain offset, not a lip-motion feature. (c) Transfer: the ja minus en direction is applied unchanged to ko, zh and hi clips. A gap share above 30% with CI above 0 in a language not used to fit the direction counts as evidence for a shared "unfamiliar data" axis. Nothing here is confirmatory.

## Addendum S8 (28 Nov 2026, 03:40 UTC, after the red-team note on dose results, before any run)
Question: does an internal edit remove the language-selective false rejects that degraded video causes? This is the harm the red team measured, for example LRS3 Synchformer at crf 40 (false-reject change en +4.9, ja +25.7 points). The AudioSet clean-clip gap is small, so S8 matters more than S1 for Synchformer.
- Judges: Synchformer LRS3 and AudioSet (pmax), SyncNet v2, StableSyncNet. Versions: clean r100 and degraded v_crf34, v_crf40, v_fps8, v_occ75 (degraded video, clean audio). Languages en, ja, ko, zh, hi.
- Edits: the same erases as S1, with directions fit on clean half-A English clips (no refit on degraded data). Synchformer: every tapped layer, both towers, plus the static and dynamic split. Conv judges: visual tower only.
- Metric (`40c_dose_summary.py`): for each edited judge, the threshold is re-set to its 10th percentile on clean English. Then compute dFRR = FRR(degraded) - FRR(clean) per language, and excess = dFRR(l) - dFRR(en). Cut = 1 - excess(edit) / excess(raw). Speaker-clustered bootstrap, 1000 draws. Secondary view (red-team convention): the same numbers with the threshold at 5% false accepts on each edited judge's clean English swaps (`thr=fa05`).
- Rule: an edit counts if all of these hold, for ja on two degradations where the raw judge keeps swap AUC within 0.02 of clean (red-team note 03:19 UTC, set before any result: for SyncNet and StableSyncNet that means v_fps8, v_crf34 or v_occ75, since crf 40 costs them real discrimination; for Synchformer v_crf40 is one of the two):
  - raw excess has CI > 0;
  - cut >= 50% with CI > 0;
  - margin over the best rank-matched random or PC control >= 20 points with CI > 0;
  - swap AUC drops by <= 0.02 at that version.
- Transfer to ko, zh and hi is reported, not required.
- If no edit passes on LRS3 Synchformer or SyncNet, we report that the degradation penalty is not carried by a single linear direction at the tapped layers.

## Addendum S5c (28 Nov 2026, 05:30 UTC, after the S5b result, exploratory only)
S5b showed that a rank-8 PCA self stitch of the English AV-HuBERT visual front end removes more of the ja gap (64%) than the Japanese front end does (41%). S5c is a rank sweep, k = 4, 8, 16, 32 and 64, both checkpoints. It has three arms: self stitch through the top-k English PCs; a random rank-k subspace (a compression control); and the top-k PCs removed (does the gap live in high- or low-variance directions?). It is exploratory, and it is used only to decide whether a low-rank visual bottleneck is worth a preregistered fix test on held-out data and other judges.

## Addendum S8b (28 Nov 2026, 08:50 UTC, before any S8 run): slow-speech ladder
- The red team's ladder (versions_ladder2) shows SyncNet at 0.5x speed raises false rejects by en +5.7 vs ja +24.8 points, with AUC 0.986 to 0.982. Our geometry puts Japanese at about 0.74x English speed on SyncNet's own axis.
- S8 therefore also scores r062 and r050 as "degradations". For these versions video and audio are both stretched, so the positive pair uses the version's own audio. Swap negatives use the partner's audio at the same speed (matched), so AUC is not inflated by tempo mismatch; thresholds are fit on clean clips only.
- Same metric and rule as S8. One more line: if an articulation erase (rate, amp or artic) passes on r050 for ja, that counts as causal evidence that the slow-speech penalty runs through the judge's articulation axis.
