# Preregistration: do lip-sync generator rankings change with the language?

Written 9 Dec 2026, before any generated clip was scored. Part C (harm) of the measurement paper
(`PLAN.md`, work item 4). Code: `genrank/` here; runs go through the HPC queue from the scratch repo
(`research/genrank/`, `hpc_next/50_genrank.sbatch`).

## Question

Papers rank lip-sync generators by sync judges, mostly SyncNet's LSE-C. The audit shows that judges
score real Japanese and Korean clips lower than English ones, and the training-language pilot shows
that the training language of a judge causes part of that gap. If the bias lives in the judge's
confidence, a generator comparison made in one language may not hold in another. We test whether the
order of four open generators, and the distance between them, changes when the faces and speech are
Japanese, Korean or Chinese instead of English, and whether a judge's training language moves it.

## Design

Faces. One VoxBlink2 Split-A clip (5.2 s) per speaker for the 75 dev speakers per language
(en, ja, ko, zh): 300 faces. No judge in the study was trained on these speakers (SyncNet,
StableSyncNet and Synchformer never saw VoxBlink2; ArticSync and the pilot judges excluded the dev
speakers). Split B and wave 2 are not touched. Selection: `genrank/make_design.py`, seed 20261209,
table `data/genrank/design.csv`.

Audio. Each face is driven by the audio of another dev speaker of the same language (a seeded cyclic
shift within the language, so each clip is a face once and a donor once). Dubbing with another
speaker's audio is the standard use and avoids the leak in self-reconstruction, where the generator
sees the true mouth in its reference frames.

Arms. Four generators with public weights, each at its released inference defaults:

| Arm | Generator | Audio features | Sync supervision in training |
|---|---|---|---|
| `w2l` | Wav2Lip (Prajwal et al., 2020) | mel | Wav2Lip's SyncNet expert (LRS2, English) |
| `w2lgan` | Wav2Lip-GAN, same paper | mel | same expert plus a visual-quality GAN loss |
| `muse` | MuseTalk 1.5 (2025) | Whisper tiny | sync loss (MuseTalk 1.5 report) |
| `ls` | LatentSync 1.6 (2025) | Whisper tiny | StableSyncNet |

Two anchors need no generator: `real` (the face clip with its own audio) and `none` (the untouched
face clip with the donor audio). Every clip of every arm, anchors included, passes through the same
ffmpeg settings (25 fps, H.264 crf 18, first 5.2 s, 16 kHz mono AAC).

Judges. Main: SyncNet v2 (LSE-C), StableSyncNet, Synchformer (LRS3 checkpoint, p(offset 0)) and
ArticSync (BiEncoder-1D, mean of seeds 0 to 2). Training-language contrast pairs, which differ only in
the language they were trained on: the pilot SyncNets trained from scratch on English (EN) or Japanese
(JA) with equal hours (seeds 0 to 2 each), and AV-HuBERT Base trained on LRS3 (English) or ReazonSpeech
(Japanese). All judges read the same S3FD face track as the audit (`audit/audit_judges.py`), except
ArticSync, which uses its own lip and speech features.

## Measures

For judge J, a clip's score is standardised against the English `real` clips:
z = (score - mean of English real) / SD of English real. For generator g, language L and face f,
d(g, h, f) = z(g, f) - z(h, f) is the paired difference between two arms on the same face.

- Pair difference Δ_L(g, h) = mean over faces of language L of d(g, h, f).
- Language interaction I_L(g, h) = Δ_L(g, h) - Δ_en(g, h), for L in ja, ko, zh.
- Rank: generators ordered by their mean z within L. Kendall's tau between the English order and the
  order in L, and the bootstrap share of draws in which the two orders differ.
- Gap closed: G_L(g) = (mean z(g) - mean z(none)) / (mean z(real) - mean z(none)) within L, the share
  of the distance from an undubbed mismatched clip to a real clip that the generator covers.
- Filter pass rate: the share of each generator's clips with LSE-C >= 3.0, the cutoff LatentSync and
  VoxDub use to filter training data.

Confidence intervals: 95% percentile bootstrap, 10,000 draws, resampling faces (one face per speaker)
within each language, paired across arms and judges.

## Hypotheses and decision rules

H1 (main, SyncNet LSE-C). For at least one generator pair and one of ja, ko, zh, the interaction
I_L(g, h) excludes 0 after Holm correction over the 18 tests (6 pairs, 3 languages). Two-sided: we
make no prediction about which generator gains.

H2 (compression, SyncNet LSE-C). The spread between the best generator and `none` is smaller in
Japanese than in English: Δ_ja(best, none) < Δ_en(best, none), one-sided, CI of the difference below 0.
"Best" is the generator with the highest English mean.

H3 (training language). On ja faces, the EN-trained pilot judges give a smaller Δ_ja(best, none)
relative to English than the JA-trained judges: the difference
[Δ_ja - Δ_en](EN) - [Δ_ja - Δ_en](JA) is below 0 (one-sided), averaged over the three seed pairs, with
all three seed pairs of the same sign. The AV-HuBERT en/ja pair is reported as a second, uncontrolled
instance (its two models differ in data size and preprocessing too).

Each hypothesis is read once. H1 and H2 are repeated for the other three main judges and reported
with Holm correction within each judge; those repeats are secondary.

## Validity checks (applied before reading H1 to H3)

1. A judge-language cell counts only if the judge separates `real` from its other-speaker condition
   (audio of another face of the same language) with AUC >= 0.75 in that language. Failed cells are
   reported and left out.
2. Generation: each generator must yield at least 90% of its 75 clips in every language. Faces
   missing from any arm are dropped from every arm (complete cases), and the count is reported.
3. A generator whose English mean is not above `none` (CI excludes 0) for at least two of the four
   main judges is treated as a broken setup: we check its pipeline on the smoke clips and rerun it
   before any analysis. If it still fails, it is reported and left out of H1 to H3.

## Known confounds, stated now

- A ranking change can be real: a generator trained mostly on English may lip-sync Japanese worse.
  H1 alone cannot separate that from judge bias. H3 can, because both judges score the same videos.
- Judge and generator are coupled: LatentSync trained against StableSyncNet, and Wav2Lip against a
  SyncNet-style expert. StableSyncNet's ranking of LatentSync is reported but not used as evidence.
- Donor speech differs by language in rate and lip-motion demand. Every arm shares the same donor
  for a face, so the comparisons within a language are paired; across languages this stays a
  caveat.
- 75 faces per language. With an assumed SD of 0.5 English-SD units for a paired difference, the
  standard error of an interaction is about 0.08, so this design detects interactions of about 0.25
  at 80% power before correction [estimate, not from data].

## Budget

About 10 GPU-hours: LatentSync 300 clips at about 40 s each on an H200, MuseTalk and the two Wav2Lip
arms about 1 h together, scoring 1,800 clips with 12 judges about 4 h. Smoke test first on 2 faces
per language; smoke scores are checked for errors only, not by language.
