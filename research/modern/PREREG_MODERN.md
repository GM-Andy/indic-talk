# Prereg (dev, exploratory): modern backbones and audio-side evidence for sync judges

Status: written 28 Nov 2026 before any number from these methods was computed. Owner approved the three
proposals in `lit/modern_tech/SCAN.md` (project files) on 28 Nov 2026, 19:50 UTC. Dev data only: design dev
(TalkVid v2, MultiTalk v2, VoxBlink2 split A dev). VoxBlink2 split B and the design test split are not read.
Results are discovery. Claims need PREREG_CONFIRMATORY.md. Changes after the first result go to
`research/LEDGER.md` table C. Code: `research/modern/`, job script `hpc_next/80_modern.sbatch`.

## Question
The paper spine says a judge's score also measures how much familiar, visible lip evidence a clip carries.
Three questions follow, one per proposal:
1. Does a lip encoder trained on many languages shrink the non-English false-reject gap when everything
   else (head, audio input, English-only training) is held fixed? (M1)
2. Does a 2025 audio-visual foundation encoder (PE-AV, about 100M pairs) still show the evidence pattern? (M2)
3. Does a language-neutral, audio-only count of visible articulations explain part of the gap, and can
   lip-closure timing give a judge-free offset? (M3, M4)

## Data and pairs
- Dev clips: `hpc_next/results_hpc/design_manifest_dev.csv` with r100 crops present (1,103 listed), at most 10 s.
- English training: MultiTalk fine-tune tracks (`$WORK/course/mt/mt_en.csv`) minus MultiTalk dev speakers,
  one track per speaker, up to 1,500, clean only. 8% of training speakers held out for early stopping.
  Amended 29 Nov, before any dev score existed (LEDGER C): up to 10 tracks per speaker, because one per
  speaker gave only about 150 tracks. The held-out 8% is still split by speaker.
- Pairs per dev clip, as in `research/fix/xwc_judge.py`: own audio (pos), 20 same-language donors from other
  speakers (swap, seeded by uid), own audio shifted by -12, -8, +8, +12 frames (shift).
- Doses (video only, timing kept, boxes as `hpc_next/stream_edits.py`): clean, null18 (crf 18 re-encode, the
  matched null), fps8, crf40, occ75 (mouth box, 75%), occfh75 (forehead, same pixel count).

## Judges
- `sn`: stock SyncNet v2, minus mean distance. `pe0`: zero-shot PE-AV-small frame cosine.
- Head arms `h_<feat>`: the same head (two Conv1d stacks to 128 dims, InfoNCE over 31 lags plus cross-clip
  negatives, 4,000 steps) on frozen visual features `sn_v` (SyncNet, English), `vtp` (VTP lip reader, English),
  `mvsr` (MultiVSR encoder, 13 languages), `pe_v` (PE-AV). Audio input is always MMS layer 15. Seeds 0, 1, 2
  for every arm; arm metrics are seed means.
- Score for every judge: best lag value within +-3 frames minus the median over +-15 (offset-invariant rule).

## Metrics (speaker is the unit)
Threshold = score accepting 1% of English swaps, clean dose. FRR per language = speaker-weighted share of pos
below it. AUC per language = pos vs same-language swaps under the same dose. gap_L = FRR_L - FRR_en;
gap_nonen = mean over ja, ko, zh (hi reported separately, it did not replicate before). 95% intervals from 500
speaker bootstrap draws within language, the same draws for every arm, threshold re-estimated per draw.

## Hypotheses, predictions and kill rules
**Validity floor (all):** a judge with English clean AUC below 0.80 is not a usable sync judge; its M1/M2
results are reported as uninformative.

**M1 (proposal 1, multilingual lip encoder).** Prediction: gap_nonen(h_mvsr) < gap_nonen(h_sn_v) and
< gap_nonen(h_vtp) at clean, with the paired 95% interval of each difference below 0. Secondary: pooled FRR of
h_mvsr no more than 2 points above h_sn_v. Kill: both intervals include 0, so visual-encoder language exposure
does not explain the gap at this scale. Context reported, not tested: MultiVSR's language-ID prediction on
dev clips (whether it recognises ja, ko, zh), since its 13 training languages are not confirmed.

**M2 (proposal 2, 2025 foundation encoder).** For h_pe_v (and pe0 if it passes the floor): (a) FRR(occ75) -
FRR(null18) >= 0.05 with interval above 0, while FRR(occfh75) - FRR(null18) has an interval that includes 0
or lies below 0.02; (b) gap_nonen at clean > 0 with interval above 0. Both hold: the evidence bias persists in
a 2025 encoder. (a) holds and (b) fails: broad pretraining removes the language part but not the articulation
part. (a) fails: report as is. The FATE LoRA weights are not public, so the fine-tuned FATE recipe is not run.

**M3 (proposal 3, audio-side evidence).** ZIPA-Cr-small phones from audio alone. (a) Descriptive: vis_rate and
vis_share by language. (b) Prediction: within each language, Spearman(vis_rate, stock SyncNet pos score) > 0
in at least 3 of 5 languages. (c) Ablation: SyncNet FRR by language before and after reweighting each
language to the English vis_rate tertile mix; report how much of gap_nonen remains. This does not change
PREREG_SELECTIVE; any use in the selective judge is a logged addendum.

**M4 (judge-free timing, descriptive).** Closure lag = lag maximising the correlation of the ZIPA bilabial
posterior with lip closure (minus MediaPipe aperture), reliable when r >= 0.2 (fixed now). Report per
language: reliable share, agreement with SyncNet's best lag within 1 frame, share with |lag| >= 2.

## Budget
Features: about 8 GPU-hours on 24 GB slices [estimate]; heads: 12 runs, about 2 GPU-hours [estimate];
scoring: about 2 GPU-hours [estimate]; ZIPA and analysis: CPU. Smoke test first (`MODE=smoke`, under 30 min).
